"""
Game routes: state queries, action validation, turn submission, state transitions.
"""

import logging

from flask import Blueprint, jsonify, request

from services import game_service

logger = logging.getLogger(__name__)

game_bp = Blueprint("game", __name__, url_prefix="/api/game")


@game_bp.route("/state/<session_id>", methods=["GET"])
def get_state(session_id: str):
    """Return the full current game state for a session."""
    result = game_service.get_game_state(session_id)
    if "error" in result:
        return jsonify(result), 404
    return jsonify(result), 200


@game_bp.route("/graph/<session_id>", methods=["GET"])
def get_graph(session_id: str):
    """Return the state-action graph for a session."""
    result = game_service.get_graph(session_id)
    if "error" in result:
        return jsonify(result), 404
    return jsonify(result), 200


@game_bp.route("/validate-action", methods=["POST"])
def validate_action():
    """
    Validate a single player's action (safety check + roll check).

    Request body:
    {
        "session_id": "abc123",
        "player_index": 0,
        "action": "I search the desk for hidden compartments"
    }

    Response matches the frontend's ValidationResult interface:
    {
        "status": "allowed" | "modified" | "rejected",
        "message": "...",
        "modifiedContent": "...",      // only if modified
        "rejectedReason": "...",       // only if rejected
        "action": "...",               // the effective action text
        "roll": { ... }               // RollResult JSON if a roll was performed
    }
    """
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id")
    player_index = data.get("player_index")
    action = data.get("action", "").strip()
    logger.debug("POST /validate-action session_id=%s player_index=%s", session_id, player_index)

    if not session_id:
        return jsonify({"error": "session_id is required"}), 400
    if player_index is None:
        return jsonify({"error": "player_index is required"}), 400
    if not action:
        return jsonify({"error": "action text is required"}), 400

    result = game_service.validate_action(
        session_id=session_id,
        player_index=int(player_index),
        action=action,
    )
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result), 200


@game_bp.route("/check-roll", methods=["POST"])
def check_roll():
    """
    After validate_action returns allowed/modified, call this with the effective action
    to see if a roll is required. Request: session_id, player_index, action, was_modified (optional).
    """
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id")
    player_index = data.get("player_index")
    action = data.get("action", "").strip()
    was_modified = data.get("was_modified", False)
    logger.debug("POST /check-roll session_id=%s player_index=%s", session_id, player_index)
    if not session_id:
        return jsonify({"error": "session_id is required"}), 400
    if player_index is None:
        return jsonify({"error": "player_index is required"}), 400
    result = game_service.check_roll(
        session_id=session_id,
        player_index=int(player_index),
        action=action,
        was_modified=bool(was_modified),
    )
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result), 200


@game_bp.route("/perform-roll", methods=["POST"])
def perform_roll():
    """
    Perform the pending roll for a player (after they click "Roll dice" in the UI).

    Request body:
    {
        "session_id": "abc123",
        "player_index": 0
    }

    Response: same as validate_action when status is allowed/modified (includes roll).
    """
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id")
    player_index = data.get("player_index")
    logger.debug("POST /perform-roll session_id=%s player_index=%s", session_id, player_index)

    if not session_id:
        return jsonify({"error": "session_id is required"}), 400
    if player_index is None:
        return jsonify({"error": "player_index is required"}), 400

    result = game_service.perform_pending_roll(
        session_id=session_id,
        player_index=int(player_index),
    )
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result), 200


@game_bp.route("/submit-turn", methods=["POST"])
def submit_turn():
    """
    Submit all player actions and run the DM turn.

    Request body:
    {
        "session_id": "abc123",
        "actions": ["search the desk", "watch the door", "read the note", "keep lookout"],
        "roll_info": [
            {"performed": true, "dice": "d100", "value": 42, ...},
            null,
            null,
            null
        ]
    }

    Response:
    {
        "session_id": "abc123",
        "turn_number": 1,
        "dm_output": {
            "scenarios": [...],
            "game_state_update": {...},
            "validation": {...}
        },
        "current_node": "node_id"
    }
    """
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id")
    actions = data.get("actions")
    roll_info = data.get("roll_info")
    logger.debug("POST /submit-turn session_id=%s actions_count=%s", session_id, len(actions) if isinstance(actions, list) else 0)

    if not session_id:
        return jsonify({"error": "session_id is required"}), 400
    if not actions or not isinstance(actions, list):
        return jsonify({"error": "actions array is required"}), 400

    result = game_service.submit_turn(
        session_id=session_id,
        actions=actions,
        roll_info=roll_info,
    )
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result), 200


@game_bp.route("/transition", methods=["POST"])
def transition():
    """
    Transition game state to a specific node.

    Request body:
    {
        "session_id": "abc123",
        "target_node_id": "some_node"
    }
    """
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id")
    target_node_id = data.get("target_node_id")

    if not session_id:
        return jsonify({"error": "session_id is required"}), 400
    if not target_node_id:
        return jsonify({"error": "target_node_id is required"}), 400

    result = game_service.transition_state(
        session_id=session_id,
        target_node_id=target_node_id,
    )
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result), 200


@game_bp.route("/sessions", methods=["GET"])
def list_sessions():
    """List all active game sessions."""
    mgr = game_service.get_session_manager()
    return jsonify({"sessions": mgr.list_sessions()}), 200
