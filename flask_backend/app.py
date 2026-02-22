"""Flask application factory."""

import sys
from pathlib import Path

# Ensure flask_backend is on path when run from call-of-cuthullu-dm root
_flask_backend_dir = Path(__file__).resolve().parent
if str(_flask_backend_dir) not in sys.path:
    sys.path.insert(0, str(_flask_backend_dir))

from flask import Flask
from flask_cors import CORS

from config import DevelopmentConfig, CTHULHU_SRC

if str(CTHULHU_SRC) not in sys.path:
    sys.path.insert(0, str(CTHULHU_SRC))


def create_app(config_class=DevelopmentConfig) -> Flask:
    app = Flask(__name__)
    app.config.from_object(config_class)

    CORS(app, origins=app.config.get("CORS_ORIGINS", ["*"]))

    from routes.health import health_bp
    from routes.setup import setup_bp
    from routes.game import game_bp
    from routes.media import media_bp

    app.register_blueprint(health_bp)
    app.register_blueprint(setup_bp)
    app.register_blueprint(game_bp)
    app.register_blueprint(media_bp)

    from services.game_service import init_session_manager
    init_session_manager(app)

    return app
