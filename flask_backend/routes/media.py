"""Serve static media files (e.g. ambient music MP3s)."""

from pathlib import Path

from flask import Blueprint, current_app, send_from_directory

media_bp = Blueprint("media", __name__)


@media_bp.route("/media/<path:filename>", methods=["GET"])
def serve_media(filename: str):
    """Serve a file from the configured MEDIA_DIR. Filename must be a single path segment (e.g. 'ship_wreck_and_arrival.mp3')."""
    # Restrict to a single path component to avoid directory traversal
    if "/" in filename or filename in (".", ".."):
        return {"error": "Invalid filename"}, 400
    media_dir = current_app.config.get("MEDIA_DIR")
    if not media_dir or not Path(media_dir).is_dir():
        return {"error": "Media directory not configured"}, 404
    return send_from_directory(media_dir, filename, mimetype="audio/mpeg")
