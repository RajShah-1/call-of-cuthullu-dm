"""Narration module: speak dungeon master output (Edge TTS or Deepgram)."""

from cthulhu_dm.narration.backends import (
    DEFAULT_TTS,
    DEFAULT_VOICE,
    DEEPGRAM_DEFAULT_MODEL,
    TTS_ENGINE,
    list_voices,
    speak,
)
from cthulhu_dm.narration.speaker import speak_dm_output

__all__ = [
    "DEFAULT_TTS",
    "DEFAULT_VOICE",
    "DEEPGRAM_DEFAULT_MODEL",
    "TTS_ENGINE",
    "list_voices",
    "speak",
    "speak_dm_output",
]
