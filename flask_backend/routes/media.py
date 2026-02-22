"""Serve static media files (ambient music MP3s, handout/clue images)."""

from pathlib import Path

from flask import Blueprint, current_app, send_from_directory

media_bp = Blueprint("media", __name__)


def _safe_filename(filename: str) -> bool:
    """Reject path traversal and empty names."""
    return filename and "/" not in filename and filename not in (".", "..")


@media_bp.route("/media/<path:filename>", methods=["GET"])
def serve_media(filename: str):
    """Serve a file from the configured MEDIA_DIR (e.g. ambient music)."""
    if not _safe_filename(filename):
        return {"error": "Invalid filename"}, 400
    media_dir = current_app.config.get("MEDIA_DIR")
    if not media_dir or not Path(media_dir).is_dir():
        return {"error": "Media directory not configured"}, 404
    return send_from_directory(media_dir, filename, mimetype="audio/mpeg")


@media_bp.route("/images/<path:filename>", methods=["GET"])
def serve_image(filename: str):
    """Serve a file from the configured IMAGES_DIR (handout/clue images)."""
    if not _safe_filename(filename):
        return {"error": "Invalid filename"}, 400
    images_dir = current_app.config.get("IMAGES_DIR")
    if not images_dir or not Path(images_dir).is_dir():
        return {"error": "Images directory not configured"}, 404
    return send_from_directory(images_dir, filename)
