"""
Game routes: state queries, action validation, turn submission, state transitions.
"""

from flask import Blueprint, jsonify, request

from services import game_service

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
