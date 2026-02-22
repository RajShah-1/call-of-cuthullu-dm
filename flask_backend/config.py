"""Flask application configuration."""

import os
from pathlib import Path

# flask_backend lives inside call-of-cuthullu-dm; parent.parent is the DM repo root
CTHULHU_DM_ROOT = Path(__file__).resolve().parent.parent
CTHULHU_SRC = CTHULHU_DM_ROOT / "src"
CTHULHU_DATA = CTHULHU_SRC / "cthulhu_dm" / "data"


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-prod")
    DEBUG = False

    CTHULHU_CONFIG_PATH = str(CTHULHU_DM_ROOT / "config.yaml")
    CTHULHU_PDF_PATH = str(CTHULHU_DATA / "input.pdf")
    CTHULHU_GRAPH_PATH = str(CTHULHU_DATA / "state_action_graph.json")
    CTHULHU_CHARACTERS_PATH = str(CTHULHU_DATA / "initial_character_states.json")
    CTHULHU_OPENING_SCENE_PATH = str(CTHULHU_DATA / "opening_scene.json")

    GAME_STATE_DIR = str(Path(__file__).resolve().parent / "game_states")
    # Persist opening-scene (introduction) TTS to disk so it survives restarts
    TTS_CACHE_DIR = str(Path(__file__).resolve().parent / "tts_cache")
    # Serve ambient music from the DM project
    MEDIA_DIR = str(CTHULHU_DATA / "ambient_music")
    # Serve handout/clue images from the DM project
    IMAGES_DIR = str(CTHULHU_DATA / "images")

    CORS_ORIGINS = ["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:5173"]


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    DEBUG = False
