from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_OPENROUTER_MODEL = "arcee-ai/trinity-large-preview:free"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_EMBEDDING_MODEL = "text-embedding-3-small"


@dataclass(frozen=True)
class OpenRouterSettings:
    api_key: str
    model: str
    base_url: str = DEFAULT_OPENROUTER_BASE_URL
    embedding_model: str = DEFAULT_OPENROUTER_EMBEDDING_MODEL


def _default_config_path() -> Path:
    return Path(__file__).resolve().parent.parent.parent.parent / "config.yaml"


def _load_config(config_path: str | Path | None = None) -> dict:
    path = Path(config_path) if config_path else _default_config_path()
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_openrouter_settings(config_path: str | Path | None = None) -> OpenRouterSettings:
    config = _load_config(config_path)

    api_key = (
        config.get("OPENROUTER_API_KEY")
        or config.get("openrouter_api_key")
        or os.environ.get("OPENROUTER_API_KEY")
    )
    if not api_key:
        raise ValueError(
            "No OpenRouter API key found. Set OPENROUTER_API_KEY (or openrouter_api_key) in config.yaml or OPENROUTER_API_KEY in env."
        )

    model = (
        config.get("OPENROUTER_MODEL")
        or config.get("openrouter_model")
        or DEFAULT_OPENROUTER_MODEL
    )

    embedding_model = (
        config.get("OPENROUTER_EMBEDDING_MODEL")
        or config.get("openrouter_embedding_model")
        or DEFAULT_OPENROUTER_EMBEDDING_MODEL
    )

    return OpenRouterSettings(
        api_key=str(api_key),
        model=str(model),
        embedding_model=str(embedding_model),
    )
