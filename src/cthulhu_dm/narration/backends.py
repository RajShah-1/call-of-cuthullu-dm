"""TTS using Microsoft Edge TTS (free, neural voices with tone)."""

import asyncio
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import edge_tts

# Default: slightly slower, lower pitch for a narrator/DM tone
DEFAULT_RATE = "-5%"
DEFAULT_PITCH = "-2Hz"
DEFAULT_VOICE = "en-US-GuyNeural"  # Clear, expressive male narrator


async def _speak_async(
    text: str,
    voice: str = DEFAULT_VOICE,
    rate: str = DEFAULT_RATE,
    pitch: str = DEFAULT_PITCH,
    volume: str = "+0%",
    output_path: Optional[Path] = None,
) -> Path:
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


def speak(
    text: str,
    voice: str = DEFAULT_VOICE,
    rate: str = DEFAULT_RATE,
    pitch: str = DEFAULT_PITCH,
    volume: str = "+0%",
    block: bool = True,
) -> None:
    """
    Speak text using Edge TTS and play the resulting audio.
    Uses neural voice with configurable rate, pitch, and volume for tone.
    """
    if not text or not text.strip():
        return
    path = asyncio.run(
        _speak_async(text, voice=voice, rate=rate, pitch=pitch, volume=volume)
    )
    try:
        _play_mp3(path, block=block)
    finally:
        path.unlink(missing_ok=True)


def _play_mp3(path: Path, block: bool = True) -> None:
    """Play an MP3 file using a platform-native player (no extra deps)."""
    path_str = str(path.resolve())
    system = platform.system()
    if system == "Darwin":
        subprocess.run(["afplay", path_str], check=True, capture_output=True)
    elif system == "Windows":
        # start /wait opens with default app; wait keeps process until done
        subprocess.run(
            ["cmd", "/c", "start", "/wait", "", path_str],
            check=True,
            capture_output=True,
        )
    else:
        # Linux: try mpv, then ffplay, then xdg-open (may not block)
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
    """Return list of available Edge TTS voices (name, short_name, gender, locale)."""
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
