"""Flask application factory."""

import logging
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


def _configure_logging(app: Flask) -> None:
    """Configure app and service loggers: console and optional file."""
    log_format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    date_fmt = "%Y-%m-%d %H:%M:%S"
    level = logging.DEBUG if app.config.get("DEBUG") else logging.INFO

    formatter = logging.Formatter(log_format, datefmt=date_fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(formatter)

    # Root logger so services.game_service and routes propagate here
    root = logging.getLogger()
    root.setLevel(level)
    for h in root.handlers[:]:
        root.removeHandler(h)
    root.addHandler(ch)

    # Optional file under flask_backend/logs (created if missing)
    log_dir = _flask_backend_dir / "logs"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / "backend.log", encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(formatter)
        root.addHandler(fh)
    except OSError:
        pass

    app.logger.setLevel(level)


def create_app(config_class=DevelopmentConfig) -> Flask:
    app = Flask(__name__)
    app.config.from_object(config_class)
    _configure_logging(app)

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
