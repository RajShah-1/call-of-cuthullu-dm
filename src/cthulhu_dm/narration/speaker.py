"""Speak dungeon master output using TTS.

Expected input format: see tmp/dm_out.json (scenarios[].player_name, narrative, etc.).
"""

from typing import Any

from cthulhu_dm.narration.backends import speak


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
    voice: str = "en-US-GuyNeural",
    rate: str = "-5%",
    pitch: str = "-2Hz",
    volume: str = "+0%",
    block: bool = True,
) -> None:
    """
    Speak the narrative portions of dungeon master output using Edge TTS.

    Each scenario's narrative is spoken in order. Optionally prefixes with
    "For <player_name>." for clarity. Uses a single neural voice with
    configurable rate/pitch/volume for a narrator tone.

    Args:
        dm_output: Dict with "scenarios" (list of {player_name, narrative, ...}). See tmp/dm_out.json.
        include_player_names: If True, say "For <player_name>. <narrative>".
        voice: Edge TTS voice short name (e.g. en-US-GuyNeural).
        rate: Speech rate, e.g. "-5%" for slightly slower.
        pitch: Pitch offset, e.g. "-2Hz" for slightly deeper.
        volume: Volume offset, e.g. "+0%".
        block: If True, block until each segment finishes playing.
    """
    texts = _texts_from_dm_output(dm_output, include_player_names=include_player_names)
    for t in texts:
        speak(t, voice=voice, rate=rate, pitch=pitch, volume=volume, block=block)
