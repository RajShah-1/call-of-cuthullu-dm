"""LLM helpers and shared model configuration."""

from cthulhu_dm.llm.openrouter import (
    DEFAULT_OPENROUTER_MODEL,
    OpenRouterSettings,
    get_openrouter_settings,
)

__all__ = [
    "DEFAULT_OPENROUTER_MODEL",
    "OpenRouterSettings",
    "get_openrouter_settings",
]
