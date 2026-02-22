"""
Game service: wraps GamePipeline methods into callable functions
that the Flask routes invoke. No terminal I/O — pure data in/out.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

from config import CTHULHU_SRC

if str(CTHULHU_SRC) not in sys.path:
    sys.path.insert(0, str(CTHULHU_SRC))

from cthulhu_dm.dungeon_master.game_pipeline import GamePipeline
from cthulhu_dm.toolkit.character_state import (
    InvestigatorFactory,
    investigator_to_dict,
)
from cthulhu_dm.metacontroller.roll import perform_roll, RollResult
from cthulhu_dm.metacontroller.roll_check import RollDecision
from services.session_manager import GameSession, SessionManager

session_mgr: Optional[SessionManager] = None


def get_session_manager() -> SessionManager:
    global session_mgr
    if session_mgr is None:
        from flask import current_app
        persist_dir = current_app.config.get("GAME_STATE_DIR")
        session_mgr = SessionManager(persist_dir=persist_dir)
    return session_mgr


def init_session_manager(app) -> SessionManager:
    """Called once at app startup so we don't rely on request context."""
    global session_mgr
    persist_dir = app.config.get("GAME_STATE_DIR")
    session_mgr = SessionManager(persist_dir=persist_dir)
    return session_mgr


# ── Session lifecycle ────────────────────────────────────────────────


def create_game_session(
    config_path: str,
    pdf_path: str,
    graph_path: str,
    character_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a new GamePipeline + session. Returns session summary."""
    pipeline = GamePipeline(
        config_path=config_path,
        pdf_path=pdf_path,
        graph_path=graph_path,
        character_path=character_path,
    )
    mgr = get_session_manager()
    session = mgr.create_session(pipeline)
    out = session.to_summary()
    logger.info("create_game_session session_id=%s", out.get("session_id"))
    return out


# ── Setup (replaces interactive_initial_setup) ───────────────────────


def get_available_roles(opening_scene_path: str) -> Dict[str, Any]:
    """Return available character roles and the opening scene text."""
    path = Path(opening_scene_path)
    if not path.exists():
        return {"error": f"opening_scene.json not found at {opening_scene_path}"}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "characters": data.get("characters", []),
        "scene": data.get("scene", ""),
    }


def get_available_occupations() -> List[str]:
    """Return all investigator occupations from character data."""
    return InvestigatorFactory.list_occupations()


def setup_players(
    session_id: str,
    players: List[Dict[str, str]],
    opening_scene_path: str,
) -> Dict[str, Any]:
    """
    Non-interactive player setup. Replaces GamePipeline.interactive_initial_setup().

    Args:
        session_id: Active session ID
        players: List of {"name": str, "role_id": str} dicts
        opening_scene_path: Path to opening_scene.json

    Returns:
        Setup result with player details and opening scene
    """
    mgr = get_session_manager()
    session = mgr.get_session(session_id)
    if not session:
        logger.warning("setup_players session not found session_id=%s", session_id)
        return {"error": "Session not found"}

    logger.info("setup_players session_id=%s players=%d", session_id, len(players))
    pipeline = session.pipeline

    # Load opening scene data
    scene_path = Path(opening_scene_path)
    if not scene_path.exists():
        return {"error": "opening_scene.json not found"}
    raw = json.loads(scene_path.read_text(encoding="utf-8"))
    chars = raw.get("characters", [])
    scene = raw.get("scene", "")

    role_to_occupation = {
        "antiques_dealer": "Antiques Dealer",
        "bureau_agent": "Bureau Agent",
        "marine_biologist": "Marine Biologist",
        "artist": "Artist",
    }

    char_by_id = {c["id"]: c for c in chars}
    assigned_roles = set()
    new_investigators = []
    player_details = []

    for p in players:
        name = p.get("name", "").strip()
        role_id = p.get("role_id", "").strip()

        if not name:
            return {"error": "All players must have a name"}
        if role_id in assigned_roles:
            return {"error": f"Role '{role_id}' is already taken"}
        if role_id not in char_by_id:
            return {"error": f"Unknown role_id: '{role_id}'"}

        assigned_roles.add(role_id)
        chosen_role = char_by_id[role_id]
        occupation = role_to_occupation.get(role_id)

        if not occupation:
            return {"error": f"No occupation mapping for role '{role_id}'"}

        try:
            template = InvestigatorFactory.get_by_occupation(occupation)
        except ValueError:
            return {"error": f"Investigator not found for occupation '{occupation}'"}

        decision = RollDecision(should_roll=True, dice="d100")
        rr: RollResult = perform_roll(decision)
        luck_roll = rr.value if rr and rr.performed else 0

        inv = copy.deepcopy(template)
        inv.name = name
        inv.luck = str(luck_roll)
        setattr(inv, "assigned_role", {
            "id": chosen_role.get("id"),
            "title": chosen_role.get("title"),
            "description": chosen_role.get("description"),
        })

        new_investigators.append(inv)
        player_details.append({
            "name": name,
            "occupation": inv.occupation,
            "role": chosen_role,
            "luck": luck_roll,
            "hit_points": inv.hit_points,
            "sanity": inv.sanity,
        })

    pipeline.investigators = new_investigators
    pipeline.custom_scene_text = scene

    session.player_names = [p["name"] for p in player_details]
    session.player_roles = [p["role"] for p in player_details]

    logger.info("setup_players done session_id=%s names=%s", session_id, [p["name"] for p in player_details])
    return {
        "session_id": session_id,
        "players": player_details,
        "scene": scene,
        "current_node": pipeline.current_node_id,
    }


# ── Game state queries ───────────────────────────────────────────────


def get_game_state(session_id: str) -> Dict[str, Any]:
    """Return full game state for a session."""
    mgr = get_session_manager()
    session = mgr.get_session(session_id)
    if not session:
        return {"error": "Session not found"}

    pipeline = session.pipeline
    players_info = []
    for inv in pipeline.investigators:
        info = {
            "name": inv.name,
            "occupation": inv.occupation,
            "hit_points": inv.hit_points,
            "sanity": inv.sanity,
            "luck": inv.luck,
        }
        if hasattr(inv, "assigned_role") and inv.assigned_role:
            info["assigned_role"] = inv.assigned_role
        players_info.append(info)

    return {
        "session_id": session_id,
        "turn_number": session.turn_number,
        "current_node": pipeline.current_node_id,
        "current_state": pipeline.get_current_state_dict(),
        "tension": pipeline.current_tension,
        "mood": pipeline.current_mood,
        "visited_nodes": pipeline.visited_nodes,
        "players": players_info,
        "next_states": pipeline.get_next_states(),
        "game_state_nodes": pipeline.get_game_state_json(),
    }


def get_graph(session_id: str) -> Dict[str, Any]:
    """Return the state-action graph for a session."""
    mgr = get_session_manager()
    session = mgr.get_session(session_id)
    if not session:
        return {"error": "Session not found"}
    return session.pipeline.graph


# ── Action validation (safety + roll check) ──────────────────────────


def validate_action(
    session_id: str,
    player_index: int,
    action: str,
) -> Dict[str, Any]:
    """
    Run safety check only. Returns allowed, modified, or rejected.
    The UI should then call check_roll with the effective action to see if dice are needed.
    """
    logger.info("validate_action session_id=%s player_index=%s action_len=%d", session_id, player_index, len(action or ""))
    mgr = get_session_manager()
    session = mgr.get_session(session_id)
    if not session:
        logger.warning("validate_action session not found session_id=%s", session_id)
        return {"error": "Session not found"}

    pipeline = session.pipeline

    if player_index < 0 or player_index >= len(pipeline.investigators):
        logger.warning("validate_action invalid player_index=%s session_id=%s", player_index, session_id)
        return {"error": f"Invalid player_index: {player_index}"}

    inv = pipeline.investigators[player_index]
    base_player = investigator_to_dict(inv, roll_information=None)
    previous_game_states = pipeline.game_state_nodes[-5:]

    # Safety check only
    allowed, final_action = pipeline._safety_check_action(
        action, base_player, previous_game_states=previous_game_states
    )

    if not allowed:
        logger.info("validate_action safety rejected session_id=%s player_index=%s", session_id, player_index)
        return {
            "status": "rejected",
            "message": "Action rejected",
            "rejectedReason": "That action is not allowed in the current game state. Please try a different approach.",
        }

    effective_action = final_action if final_action else action.strip()
    was_modified = final_action and final_action != action.strip()
    status = "modified" if was_modified else "allowed"
    logger.info("validate_action %s session_id=%s player_index=%s", status, session_id, player_index)
    return {
        "status": status,
        "message": "Action approved." if not was_modified else "Action modified and approved.",
        "action": effective_action,
        "modifiedContent": effective_action if was_modified else None,
    }


def check_roll(
    session_id: str,
    player_index: int,
    action: str,
    was_modified: bool = False,
) -> Dict[str, Any]:
    """
    Run roll check only (call after validate_action returns allowed/modified).
    Returns roll_required (and stores pending_roll), no_roll, or rejected.
    """
    logger.info("check_roll session_id=%s player_index=%s", session_id, player_index)
    mgr = get_session_manager()
    session = mgr.get_session(session_id)
    if not session:
        return {"error": "Session not found"}

    pipeline = session.pipeline
    if player_index < 0 or player_index >= len(pipeline.investigators):
        return {"error": f"Invalid player_index: {player_index}"}

    inv = pipeline.investigators[player_index]
    base_player = investigator_to_dict(inv, roll_information=None)
    context = pipeline._build_controller_context(base_player)
    effective_action = (action or "").strip()

    try:
        roll_decision = pipeline.roll_module.decide(effective_action, context=context)
    except Exception as exc:
        logger.exception("check_roll failed session_id=%s", session_id)
        return {
            "status": "rejected",
            "message": "Roll check failed",
            "rejectedReason": str(exc),
        }

    if roll_decision.action_denied:
        reason = roll_decision.deny_reason or "That action is denied."
        logger.info("check_roll denied session_id=%s reason=%s", session_id, reason[:80])
        return {
            "status": "rejected",
            "message": "Action denied by roll check",
            "rejectedReason": reason,
        }

    if not roll_decision.should_roll:
        logger.info("check_roll no_roll session_id=%s player_index=%s", session_id, player_index)
        return {
            "status": "no_roll",
            "message": "Action approved.",
            "action": effective_action,
        }

    session.pending_roll = {
        "player_index": player_index,
        "roll_decision": dataclasses.asdict(roll_decision),
        "effective_action": effective_action,
        "was_modified": was_modified,
    }
    logger.info("check_roll roll_required session_id=%s player_index=%s dice=%s", session_id, player_index, getattr(roll_decision, "dice", "?"))
    return {
        "status": "roll_required",
        "message": "Click Roll dice to resolve this action.",
        "action": effective_action,
    }


def perform_pending_roll(session_id: str, player_index: int) -> Dict[str, Any]:
    """
    Perform the stored pending roll (after user clicks Roll dice in the UI).
    Returns the same shape as validate_action when status is allowed/modified.
    """
    logger.info("perform_pending_roll session_id=%s player_index=%s", session_id, player_index)
    mgr = get_session_manager()
    session = mgr.get_session(session_id)
    if not session:
        logger.warning("perform_pending_roll session not found session_id=%s", session_id)
        return {"error": "Session not found"}

    pending = session.pending_roll
    if not pending or pending.get("player_index") != player_index:
        logger.warning("perform_pending_roll no pending roll session_id=%s player_index=%s", session_id, player_index)
        return {"error": "No pending roll for this player"}

    pipeline = session.pipeline
    inv = pipeline.investigators[player_index]
    base_player = investigator_to_dict(inv, roll_information=None)
    context = pipeline._build_controller_context(base_player)
    roll_decision = RollDecision(**pending["roll_decision"])
    roll_result = perform_roll(roll_decision, user_info=context.character_state)

    effective_action = pending["effective_action"]
    was_modified = pending.get("was_modified", False)
    session.pending_roll = None

    rj = roll_result.to_json()
    logger.info("perform_pending_roll done session_id=%s player_index=%s dice=%s value=%s success=%s",
                session_id, player_index, rj.get("dice"), rj.get("value"), rj.get("success_level"))

    result: Dict[str, Any] = {
        "message": "Action approved",
        "action": effective_action,
        "roll": rj,
    }
    if was_modified:
        result["status"] = "modified"
        result["modifiedContent"] = effective_action
    else:
        result["status"] = "allowed"
    return result


# ── Turn execution ───────────────────────────────────────────────────


def submit_turn(
    session_id: str,
    actions: List[str],
    roll_info: Optional[List[Optional[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """
    Submit all player actions for one turn and run the DM pipeline.
    Returns the DM output (scenarios, game_state_update, validation).
    """
    logger.info("submit_turn session_id=%s actions=%d", session_id, len(actions or []))
    mgr = get_session_manager()
    session = mgr.get_session(session_id)
    if not session:
        logger.warning("submit_turn session not found session_id=%s", session_id)
        return {"error": "Session not found"}

    pipeline = session.pipeline

    if len(actions) != len(pipeline.investigators):
        logger.warning("submit_turn action count mismatch session_id=%s expected=%d got=%d",
                       session_id, len(pipeline.investigators), len(actions))
        return {
            "error": (
                f"Expected {len(pipeline.investigators)} actions, got {len(actions)}"
            )
        }

    with session.lock:
        logger.info("submit_turn run_turn starting session_id=%s", session_id)
        dm_output = pipeline.run_turn(
            actions_per_player=actions,
            roll_information_per_player=roll_info,
        )
        session.turn_number += 1
        mgr.persist_session(session_id)

    logger.info("submit_turn done session_id=%s turn_number=%s node=%s",
                session_id, session.turn_number, pipeline.current_node_id)
    return {
        "session_id": session_id,
        "turn_number": session.turn_number,
        "dm_output": dm_output,
        "current_node": pipeline.current_node_id,
        "is_terminal_state": bool((dm_output or {}).get("game_over", False)),
        "end_state": (dm_output or {}).get("end_state"),
        "end_reason": (dm_output or {}).get("end_reason"),
    }


# ── State transitions ───────────────────────────────────────────────


def transition_state(session_id: str, target_node_id: str) -> Dict[str, Any]:
    """Manually transition the game to a new state node."""
    mgr = get_session_manager()
    session = mgr.get_session(session_id)
    if not session:
        return {"error": "Session not found"}

    try:
        session.pipeline.transition_to(target_node_id)
    except ValueError as exc:
        return {"error": str(exc)}

    return {
        "session_id": session_id,
        "current_node": session.pipeline.current_node_id,
        "next_states": session.pipeline.get_next_states(),
    }
