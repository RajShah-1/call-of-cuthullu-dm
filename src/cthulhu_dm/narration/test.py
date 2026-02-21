"""Run narration on tmp/dm_out.json. From repo root: python -m cthulhu_dm.narration.test [path]"""

import json
import sys
from pathlib import Path

from cthulhu_dm.narration import speak_dm_output
from cthulhu_dm.voice_input import collect_player_actions

# Default: tmp/dm_out.json relative to repo root (src/cthulhu_dm/narration -> 3 levels up)
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_DEFAULT_DM_OUT = _REPO_ROOT / "tmp" / "dm_out.json"


def _load_dm_out(path: Path | None = None) -> dict:
    path = path or _DEFAULT_DM_OUT
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    """Previous test harness: load dm_out.json and speak all narratives."""
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else _DEFAULT_DM_OUT
    if not path.exists():
        print(f"File not found: {path}", file=sys.stderr)
        sys.exit(1)
    dm_output = _load_dm_out(path)
    speak_dm_output(dm_output)


def test_narration(path: Path | None = None) -> None:
    """Run narration TTS on DM output from path (default: tmp/dm_out.json)."""
    dm_output = _load_dm_out(path)
    speak_dm_output(dm_output)


def test_voice_input(path: Path | None = None) -> dict[str, str]:
    """Prompt each player from DM output for an action via mic; return {player: action}."""
    dm_output = _load_dm_out(path)
    players = [s["player_name"] for s in dm_output.get("scenarios", [])]
    if not players:
        return {}
    return collect_player_actions(players)


if __name__ == "__main__":
    # main()  # previous test harness: speak_dm_output on dm_out.json
    if len(sys.argv) > 1 and sys.argv[1] == "voice":
        actions = test_voice_input()
        for player, action in actions.items():
            print(f"  {player}: {action or '(silent)'}")
    elif len(sys.argv) > 1 and sys.argv[1] == "narration":
        test_narration()
    else:
        print("Usage: python -m cthulhu_dm.narration.test [narration|voice] [path]")
        print("  narration  - speak DM output from path (default tmp/dm_out.json)")
        print("  voice      - collect each player action via mic (Flux STT)")
