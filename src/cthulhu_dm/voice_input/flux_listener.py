"""
Listen to microphone and return transcript when the user finishes speaking (Deepgram Flux).

Uses Deepgram SDK 5.x: AsyncDeepgramClient + listen.v2.connect, model flux-general-en.
Audio: linear16, 16 kHz, mono. Waits up to 120s for EndOfTurn.
"""

import asyncio
import os
import queue
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_MS = 80
CHUNK_BYTES = (SAMPLE_RATE * CHUNK_MS // 1000) * 2  # 2560


def _get_deepgram_api_key() -> str:
    config_path = Path(__file__).resolve().parent.parent.parent.parent / "config.yaml"
    config = {}
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
    key = str(config.get("DEEPGRAM_API_KEY") or config.get("deepgram_api_key") or "").strip()
    if not key:
        raise ValueError(
            "DEEPGRAM_API_KEY is not set in config.yaml. Add DEEPGRAM_API_KEY: your_secret"
        )
    return key


def _mic_reader(audio_queue: queue.Queue, stop_event: threading.Event) -> None:
    try:
        import sounddevice as sd

        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
            blocksize=CHUNK_BYTES // 2,
        ) as stream:
            while not stop_event.is_set():
                chunk, _ = stream.read(stream.blocksize)
                try:
                    data = chunk.tobytes()
                except AttributeError:
                    data = bytes(chunk)
                if len(data) == 0:
                    break
                audio_queue.put(data)
    except Exception as e:
        print(f"[flux_listener] mic: {e}", file=sys.stderr)
    finally:
        audio_queue.put(None)


def _silence() -> bytes:
    return b"\x00" * CHUNK_BYTES


async def listen_until_end_of_turn(
    *,
    encoding: str = "linear16",
    sample_rate: int = SAMPLE_RATE,
    eot_threshold: Optional[str] = None,
    eot_timeout_ms: Optional[int] = None,
) -> str:
    """
    Stream mic to Deepgram Flux; return transcript on EndOfTurn. Waits up to 120s.
    Requires Deepgram SDK 5.x with listen.v2 (Flux).
    """
    from deepgram import AsyncDeepgramClient
    from deepgram.core.events import EventType

    api_key = _get_deepgram_api_key()
    client = AsyncDeepgramClient(api_key=api_key)

    connect_kwargs = {
        "model": "flux-general-en",
        "encoding": encoding,
        "sample_rate": str(sample_rate),
    }
    if eot_threshold is not None:
        connect_kwargs["eot_threshold"] = str(eot_threshold)
    if eot_timeout_ms is not None:
        connect_kwargs["eot_timeout_ms"] = str(eot_timeout_ms)

    loop = asyncio.get_running_loop()
    msg_queue: asyncio.Queue = asyncio.Queue()
    audio_queue: queue.Queue = queue.Queue()
    stop_mic = threading.Event()

    log_dir = os.path.join("logs", datetime.now().strftime("%Y-%m-%dT%H%M%S"))
    os.makedirs(log_dir, exist_ok=True)
    transcript_log_path = os.path.join(log_dir, "transcript.log")
    transcript_log_lock = threading.Lock()

    def on_message(message) -> None:
        event = getattr(message, "event", None) or getattr(message, "type", "")
        transcript = (getattr(message, "transcript", None) or "").strip()
        if event or transcript:
            line = f"{datetime.now().isoformat()}  event={event!r} transcript={transcript!r}\n"
            with transcript_log_lock:
                with open(transcript_log_path, "a", encoding="utf-8") as f:
                    f.write(line)
        loop.call_soon_threadsafe(msg_queue.put_nowait, (event, transcript))

    try:
        async with client.listen.v2.connect(**connect_kwargs) as connection:
            connection.on(EventType.OPEN, lambda _: None)
            connection.on(EventType.MESSAGE, on_message)
            connection.on(EventType.CLOSE, lambda _: None)
            connection.on(EventType.ERROR, lambda e: None)

            listen_task = asyncio.create_task(connection.start_listening())
            mic_thread = threading.Thread(target=_mic_reader, args=(audio_queue, stop_mic))
            mic_thread.start()

            send_fn = getattr(connection, "_send", None) or getattr(connection, "send", None)
            if not send_fn:
                return ""

            async def send_audio():
                sent = 0
                while True:
                    try:
                        chunk = await loop.run_in_executor(
                            None, lambda: audio_queue.get(timeout=0.25)
                        )
                    except Exception:
                        chunk = _silence()
                    if chunk is None:
                        break
                    await send_fn(chunk)
                    sent += len(chunk)

            sender_task = asyncio.create_task(send_audio())
            final = ""
            try:
                while True:
                    try:
                        event, transcript = await asyncio.wait_for(
                            msg_queue.get(), timeout=120.0
                        )
                    except asyncio.TimeoutError:
                        break
                    if event == "EndOfTurn" and transcript:
                        final = transcript
                        break
                    if event == "Update" and transcript:
                        final = transcript
            finally:
                stop_mic.set()
                audio_queue.put(None)
                sender_task.cancel()
                try:
                    await sender_task
                except asyncio.CancelledError:
                    pass
                mic_thread.join(timeout=2.0)
                listen_task.cancel()
                try:
                    await listen_task
                except asyncio.CancelledError:
                    pass
            return final
    except Exception as e:
        print(f"[flux_listener] SDK: {e}", file=sys.stderr)
        return ""
