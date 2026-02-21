"""Speak dungeon master output using TTS.

Expected input format: see tmp/dm_out.json (scenarios[].player_name, narrative, etc.).
"""

import asyncio
import queue
import threading
from pathlib import Path
from typing import Any

from cthulhu_dm.narration.backends import (
    DEFAULT_TTS,
    DEEPGRAM_DEFAULT_MODEL,
    TTS_ENGINE,
    _play_audio,
    _speak_async,
    speak,
)


def _texts_from_dm_output(dm_output: dict[str, Any], include_player_names: bool = True) -> list[str]:
    """
    Extract ordered narrative text from DM output for TTS.
    Returns a list of strings: one per scenario narrative, optionally prefixed by player name.
    """
    result: list[str] = []
    scenarios = dm_output.get("scenarios") or []
    for s in scenarios:
        narrative = (s.get("narrative") or "").strip()
        if not narrative:
            continue
        if include_player_names:
            name = (s.get("player_name") or "A player").strip()
            if name:
                result.append(f"For {name}. {narrative}")
            else:
                result.append(narrative)
        else:
            result.append(narrative)
    return result


def speak_dm_output(
    dm_output: dict[str, Any],
    *,
    include_player_names: bool = True,
    tts: TTS_ENGINE = DEFAULT_TTS,
    voice: str = "en-US-GuyNeural",
    rate: str = "-5%",
    pitch: str = "-2Hz",
    volume: str = "+0%",
    block: bool = True,
    deepgram_model: str = DEEPGRAM_DEFAULT_MODEL,
) -> None:
    """
    Speak the narrative portions of dungeon master output using the chosen TTS.

    All TTS generation requests are fired concurrently, while a single worker
    thread plays the resulting audio files back in order. This overlaps network
    I/O (TTS API calls) with playback so later segments are ready by the time
    earlier ones finish playing.

    Args:
        dm_output: Dict with "scenarios" (list of {player_name, narrative, ...}). See tmp/dm_out.json.
        include_player_names: If True, say "For <player_name>. <narrative>".
        tts: "edge_tts" (default) or "deepgram". For deepgram, set DEEPGRAM_API_KEY in .env.
        voice, rate, pitch, volume: Edge TTS params (ignored for deepgram).
        block: If True, block until all segments finish playing.
        deepgram_model: Deepgram model name when tts="deepgram" (e.g. aura-2-thalia-en).
    """
    texts = _texts_from_dm_output(dm_output, include_player_names=include_player_names)
    if not texts:
        return

    # Sentinel signals the player thread to exit.
    _SENTINEL: None = None
    audio_q: queue.Queue[Path | None] = queue.Queue()

    def _player_worker() -> None:
        while True:
            path = audio_q.get()
            if path is _SENTINEL:
                break
            try:
                _play_audio(path, block=True)
            finally:
                path.unlink(missing_ok=True)

    player = threading.Thread(target=_player_worker, daemon=True)
    player.start()

    async def _generate_all() -> None:
        tasks = [
            asyncio.create_task(
                _speak_async(
                    t,
                    tts=tts,
                    voice=voice,
                    rate=rate,
                    pitch=pitch,
                    volume=volume,
                    deepgram_model=deepgram_model,
                )
            )
            for t in texts
        ]
        # Await in submission order so playback starts as soon as the first
        # segment is ready, while later segments continue generating.
        for task in tasks:
            path = await task
            print("task done", path)
            audio_q.put(path)
        audio_q.put(_SENTINEL)

    asyncio.run(_generate_all())
    player.join()
