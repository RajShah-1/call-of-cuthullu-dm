# call-of-cthulhu-dm

Call of Cthulhu–style narrative DM with a **meta controller** (safety, tension, pacing) and repair-and-revise story handling.

## Setup (Hacklytics conda env + Poetry)

```bash
conda activate hacklytics
cd call-of-cuthullu-dm
poetry config virtualenvs.create false   # use conda env as interpreter (optional; poetry.toml already sets this)
poetry install
```

Then run tests:

```bash
poetry run pytest
# or with PYTHONPATH if you prefer not installing into the env:
PYTHONPATH=src poetry run pytest
```

## Meta controller

The **meta controller** sits above the narrative engine and coordinates:

- **Safety module** – validates player input before it reaches the story (see below).
- *(Planned)* Tension/pacing, dice decisions, difficulty.

### Safety module

Checks each player input for:

1. **Normal human abilities** – Rejects impossible actions (e.g. “I fly to the lighthouse”, “I teleport”, “I become invisible”) unless clearly by vehicle (e.g. “I fly to Boston by plane” is allowed).
2. **Hijacking** – Rejects attempts to skip the story or declare victory (e.g. “I win”, “I reach the final destination”, “game over”).

Usage:

```python
from cthulhu_dm.metacontroller import MetaController, SafetyModule, SafetyResult

controller = MetaController()
result = controller.check_player_input("I fly to the lighthouse")
assert not result.allowed
assert "cannot fly" in (result.reason or "").lower()

result = controller.check_player_input("I walk to the lighthouse")
assert result.allowed
```