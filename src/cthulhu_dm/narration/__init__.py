"""Narration module: speak dungeon master output with Edge TTS (free, tonal)."""

from cthulhu_dm.narration.backends import (
    DEFAULT_VOICE,
    list_voices,
    speak,
)
from cthulhu_dm.narration.speaker import speak_dm_output

__all__ = [
    "DEFAULT_VOICE",
    "list_voices",
    "speak",
    "speak_dm_output",
]
