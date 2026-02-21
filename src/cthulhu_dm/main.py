"""
Integrated game loop: voice input → per-player safety (with retry) → roll check (with retry)
→ stub DM (tmp/dm_out.json) → narration (TTS).

Uses player ids from initial_character_states.json and player_id_to_name.json for coherence.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from cthulhu_dm.metacontroller import (
    ControllerContext,
    SafetyModule,
    SafetyError,
    RollModule,
    RollDecision,
    perform_roll,
)
from cthulhu_dm.toolkit.character_state import (
    InvestigatorFactory,
    investigator_to_dict,
    load_player_id_to_name,
)
from cthulhu_dm.voice_input import collect_single_player_action
from cthulhu_dm.narration import speak_dm_output

# Paths
_PACKAGE_DIR = Path(__file__).resolve().parent
_DATA_DIR = _PACKAGE_DIR / "data"
_PROJECT_ROOT = _PACKAGE_DIR.parent.parent
_DEFAULT_GRAPH_PATH = _DATA_DIR / "state_action_graph.json"
_DM_STUB_PATH = _PROJECT_ROOT / "tmp" / "dm_out.json"
_DEFAULT_START_NODE = "adrift_in_lifeboat"


def _build_context(inv, node_id: str, graph: dict) -> ControllerContext:
    """Build ControllerContext for safety/roll from one investigator and current node."""
    character_state = dict(investigator_to_dict(inv))
    character_state["location"] = node_id
    return ControllerContext(
        character_state=character_state,
        state_action_graph=graph,
        tension_level=0.5,
    )


def _get_accepted_action_for_player(
    player_id: str,
    display_name: str,
    inv,
    current_node_id: str,
    graph: dict,
    safety_module: SafetyModule,
    roll_module: RollModule,
) -> str:
    """
    Loop: get voice input → safety check → roll check. On reject or deny, push back and re-prompt.
    Returns the accepted (safe, roll-allowed) action string.
    """
    retry = False
    while True:
        transcript = collect_single_player_action(
            player_id,
            display_name=display_name,
            retry_prompt=retry,
        ).strip()
        if not transcript:
            retry = True
            print(f"{display_name}, please say what you want to do.")
            continue

        context = _build_context(inv, current_node_id, graph)

        # Safety check
        try:
            safety_result = safety_module.check(transcript, context=context)
        except SafetyError as e:
            print(f"Safety check failed: {e}. Try again.")
            retry = True
            continue
        if not safety_result.allowed:
            reason = safety_result.reason or "That action is not allowed."
            print(f"{display_name}: {reason}")
            retry = True
            continue

        safe_action = safety_result.final_input or transcript

        # Roll check
        try:
            roll_decision = roll_module.decide(safe_action, context=context)
        except Exception as e:
            print(f"Roll check failed: {e}. Try again.")
            retry = True
            continue
        if roll_decision.action_denied:
            reason = roll_decision.deny_reason or "That action is denied."
            print(f"{display_name}: {reason}")
            retry = True
            continue

        return safe_action


def run_one_turn(
    *,
    graph_path: Path | str | None = None,
    dm_stub_path: Path | str | None = None,
    start_node_id: str | None = None,
) -> dict:
    """
    Run one full turn: load data, collect and validate each player's action (with retries),
    load stub DM output, then narrate.

    Returns the stub DM output dict (with "scenarios", etc.) for inspection.
    """
    graph_path = Path(graph_path) if graph_path else _DEFAULT_GRAPH_PATH
    dm_stub_path = Path(dm_stub_path) if dm_stub_path else _DM_STUB_PATH
    start_node_id = start_node_id or _DEFAULT_START_NODE

    if not graph_path.exists():
        raise FileNotFoundError(f"State-action graph not found: {graph_path}")
    with open(graph_path, "r", encoding="utf-8") as f:
        graph = json.load(f)

    investigators = InvestigatorFactory.get_all()
    player_ids = [inv.id for inv in investigators if inv.id]
    if not player_ids:
        raise ValueError("No investigators with ids found in initial_character_states.json.")

    player_id_to_name = load_player_id_to_name()
    if not player_id_to_name:
        raise FileNotFoundError(
            f"Player id→name mapping not found. Create {_DATA_DIR / 'player_id_to_name.json'}."
        )

    safety_module = SafetyModule(
        user_info=None,
        state_action_graph=graph,
    )
    roll_module = RollModule(
        user_info=None,
        state_action_graph=graph,
    )

    accepted_actions: dict[str, str] = {}
    for player_id in player_ids:
        inv = InvestigatorFactory.get_by_id(player_id)
        display_name = player_id_to_name.get(player_id, player_id)
        action = _get_accepted_action_for_player(
            player_id,
            display_name,
            inv,
            start_node_id,
            graph,
            safety_module,
            roll_module,
        )
        accepted_actions[player_id] = action
        print(f"  Accepted: {display_name} — {action!r}")

    if not dm_stub_path.exists():
        raise FileNotFoundError(f"DM stub not found: {dm_stub_path}")
    with open(dm_stub_path, "r", encoding="utf-8") as f:
        dm_output = json.load(f)

    if "scenarios" in dm_output:
        speak_dm_output(dm_output)
    else:
        print("(No 'scenarios' in DM output; skipping narration.)")

    return dm_output


def main() -> None:
    try:
        run_one_turn()
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
