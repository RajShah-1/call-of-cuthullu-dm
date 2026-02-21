"""Speak dungeon master output using TTS.

Expected input format: see tmp/dm_out.json (scenarios[].player_name, narrative, etc.).
"""

from typing import Any

from cthulhu_dm.narration.backends import DEFAULT_TTS, DEEPGRAM_DEFAULT_MODEL, TTS_ENGINE, speak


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

    Each scenario's narrative is spoken in order. Optionally prefixes with
    "For <player_name>." for clarity.

    Args:
        dm_output: Dict with "scenarios" (list of {player_name, narrative, ...}). See tmp/dm_out.json.
        include_player_names: If True, say "For <player_name>. <narrative>".
        tts: "edge_tts" (default) or "deepgram". For deepgram, set DEEPGRAM_API_KEY in .env.
        voice, rate, pitch, volume: Edge TTS params (ignored for deepgram).
        block: If True, block until each segment finishes playing.
        deepgram_model: Deepgram model name when tts="deepgram" (e.g. aura-2-thalia-en).
    """
    texts = _texts_from_dm_output(dm_output, include_player_names=include_player_names)
    for t in texts:
        speak(
            t,
            tts=tts,
            voice=voice,
            rate=rate,
            pitch=pitch,
            volume=volume,
            block=block,
            deepgram_model=deepgram_model,
        )
