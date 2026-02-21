"""Run narration on tmp/dm_out.json. From repo root: python -m cthulhu_dm.narration.test [path]"""

import json
import sys
from pathlib import Path

from cthulhu_dm.narration import speak_dm_output

# Default: tmp/dm_out.json relative to repo root (src/cthulhu_dm/narration -> 3 levels up)
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_DEFAULT_DM_OUT = _REPO_ROOT / "tmp" / "dm_out.json"


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else _DEFAULT_DM_OUT
    if not path.exists():
        print(f"File not found: {path}", file=sys.stderr)
        sys.exit(1)
    with open(path, encoding="utf-8") as f:
        dm_output = json.load(f)
    speak_dm_output(dm_output)


if __name__ == "__main__":
    main()
