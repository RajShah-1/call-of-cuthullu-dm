"""TTS backends: Edge TTS (free) and Deepgram (API key from config.yaml)."""

import asyncio
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal, Optional

import edge_tts
import yaml

# Default: slightly slower, lower pitch for a narrator/DM tone
DEFAULT_RATE = "-5%"
DEFAULT_PITCH = "-2Hz"
DEFAULT_VOICE = "en-US-GuyNeural"  # Clear, expressive male narrator

# Deepgram: model and API key from config.yaml (DEEPGRAM_API_KEY)
DEEPGRAM_DEFAULT_MODEL = "aura-2-hyperion-en"

TTS_ENGINE = Literal["edge_tts", "deepgram"]
DEFAULT_TTS: TTS_ENGINE = "deepgram"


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


async def _speak_edge_tts_async(
    text: str,
    voice: str = DEFAULT_VOICE,
    rate: str = DEFAULT_RATE,
    pitch: str = DEFAULT_PITCH,
    volume: str = "+0%",
    output_path: Optional[Path] = None,
) -> Path:
    """Generate speech with Edge TTS; returns path to MP3."""
    if not text or not text.strip():
        raise ValueError("text must be non-empty")
    path = output_path or Path(tempfile.mktemp(suffix=".mp3"))
    communicate = edge_tts.Communicate(
        text.strip(),
        voice,
        rate=rate,
        pitch=pitch,
        volume=volume,
    )
    await communicate.save(str(path))
    return path


async def _speak_deepgram_async(
    text: str,
    model: str = DEEPGRAM_DEFAULT_MODEL,
    output_path: Optional[Path] = None,
) -> Path:
    """Generate speech with Deepgram TTS (async); returns path to MP3. Uses DEEPGRAM_API_KEY from config.yaml."""
    if not text or not text.strip():
        raise ValueError("text must be non-empty")
    from deepgram import AsyncDeepgramClient

    path = output_path or Path(tempfile.mktemp(suffix=".mp3"))
    api_key = _get_deepgram_api_key()
    client = AsyncDeepgramClient(api_key=api_key)
    chunks: list[bytes] = []
    async for chunk in client.speak.v1.audio.generate(
        text=text.strip(),
        model=model,
        encoding="mp3",
    ):
        chunks.append(chunk)
    path.write_bytes(b"".join(chunks))
    return path


async def _speak_async(
    text: str,
    tts: TTS_ENGINE = DEFAULT_TTS,
    voice: str = DEFAULT_VOICE,
    rate: str = DEFAULT_RATE,
    pitch: str = DEFAULT_PITCH,
    volume: str = "+0%",
    output_path: Optional[Path] = None,
    *,
    deepgram_model: str = DEEPGRAM_DEFAULT_MODEL,
) -> Path:
    if not text or not text.strip():
        raise ValueError("text must be non-empty")
    if tts == "edge_tts":
        return await _speak_edge_tts_async(
            text, voice=voice, rate=rate, pitch=pitch, volume=volume, output_path=output_path
        )
    if tts == "deepgram":
        return await _speak_deepgram_async(text, model=deepgram_model, output_path=output_path)
    raise ValueError(f"Unknown TTS engine: {tts!r}")


def speak(
    text: str,
    tts: TTS_ENGINE = DEFAULT_TTS,
    voice: str = DEFAULT_VOICE,
    rate: str = DEFAULT_RATE,
    pitch: str = DEFAULT_PITCH,
    volume: str = "+0%",
    block: bool = True,
    *,
    deepgram_model: str = DEEPGRAM_DEFAULT_MODEL,
) -> None:
    """
    Speak text using the selected TTS engine and play the resulting audio.
    For deepgram, set DEEPGRAM_API_KEY in config.yaml.
    """
    if not text or not text.strip():
        return
    path = asyncio.run(
        _speak_async(
            text,
            tts=tts,
            voice=voice,
            rate=rate,
            pitch=pitch,
            volume=volume,
            deepgram_model=deepgram_model,
        )
    )
    try:
        _play_audio(path, block=block)
    finally:
        path.unlink(missing_ok=True)


def _play_audio(path: Path, block: bool = True) -> None:
    """Play an audio file (MP3) using a platform-native player (no extra deps)."""
    path_str = str(path.resolve())
    system = platform.system()
    if system == "Darwin":
        subprocess.run(["afplay", path_str], check=True, capture_output=True)
    elif system == "Windows":
        subprocess.run(
            ["cmd", "/c", "start", "/wait", "", path_str],
            check=True,
            capture_output=True,
        )
    else:
        played = False
        for cmd in (
            ["mpv", "--no-video", path_str],
            ["ffplay", "-nodisp", "-autoexit", path_str],
            ["xdg-open", path_str],
        ):
            try:
                subprocess.run(
                    cmd,
                    check=block,
                    capture_output=True,
                    timeout=3600 if block else None,
                )
                played = True
                break
            except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
                continue
        if not played:
            print("Install mpv or ffplay to play narration on this system.", file=sys.stderr)


async def list_voices_async() -> list[dict]:
    """Return list of available Edge TTS voices (only for edge_tts)."""
    voices = await edge_tts.list_voices()
    return [
        {
            "name": v.get("Name"),
            "short_name": v.get("ShortName"),
            "gender": v.get("Gender"),
            "locale": v.get("Locale"),
        }
        for v in voices
    ]


def list_voices() -> list[dict]:
    """Synchronous wrapper for list_voices_async."""
    return asyncio.run(list_voices_async())
