"""
Setup routes: game session creation, player setup, available roles/characters.
"""

from flask import Blueprint, current_app, jsonify, request

from services import game_service

setup_bp = Blueprint("setup", __name__, url_prefix="/api/setup")


@setup_bp.route("/roles", methods=["GET"])
def get_roles():
    """Return available character roles and the opening scene text."""
    path = current_app.config["CTHULHU_OPENING_SCENE_PATH"]
    result = game_service.get_available_roles(path)
    if "error" in result:
        return jsonify(result), 404
    return jsonify(result), 200


@setup_bp.route("/occupations", methods=["GET"])
def get_occupations():
    """Return available investigator occupations."""
    return jsonify({"occupations": game_service.get_available_occupations()}), 200


@setup_bp.route("/init", methods=["POST"])
def init_session():
    """
    Create a new game session (initializes GamePipeline).
    No request body needed — uses default config paths.
    """
    result = game_service.create_game_session(
        config_path=current_app.config["CTHULHU_CONFIG_PATH"],
        pdf_path=current_app.config["CTHULHU_PDF_PATH"],
        graph_path=current_app.config["CTHULHU_GRAPH_PATH"],
    )
    if "error" in result:
        return jsonify(result), 500
    return jsonify(result), 201


@setup_bp.route("/players", methods=["POST"])
def setup_players():
    """
    Assign player names and roles to a session.

    Request body:
    {
        "session_id": "abc123",
        "players": [
            {"name": "Alice", "role_id": "antiques_dealer"},
            {"name": "Bob", "role_id": "bureau_agent"},
            {"name": "Carol", "role_id": "marine_biologist"},
            {"name": "Dave", "role_id": "artist"}
        ]
    }
    """
    data = request.get_json(silent=True) or {}
    print("setup_players data: ", data)
    session_id = data.get("session_id")
    players = data.get("players")

    if not session_id:
        return jsonify({"error": "session_id is required"}), 400
    if not players or not isinstance(players, list):
        return jsonify({"error": "players array is required"}), 400

    result = game_service.setup_players(
        session_id=session_id,
        players=players,
        opening_scene_path=current_app.config["CTHULHU_OPENING_SCENE_PATH"],
    )
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result), 200
