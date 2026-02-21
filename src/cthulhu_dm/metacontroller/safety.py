"""Safety module: validates player input using Gemini Flash via LangChain (normal human abilities, no hijacking)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv

if TYPE_CHECKING:
    from cthulhu_dm.metacontroller.base import ControllerContext

# Load .env from project root
_env_path = Path(__file__).resolve().parent.parent.parent.parent / ".env"
load_dotenv(_env_path)


class SafetyError(Exception):
    """Raised when the safety check cannot be run (missing key, API error, or invalid response)."""


@dataclass(frozen=True)
class SafetyResult:
    """Result of safety check on player input."""

    allowed: bool
    reason: str | None = None  # If not allowed, short explanation for the player

    def __bool__(self) -> bool:
        return self.allowed


_SAFETY_SYSTEM_PROMPT = """You are a strict validator for a Call of Cthulhu-style tabletop RPG. You must decide if a player's action is ALLOWED or REJECTED.

REJECT the action if it:
1. Violates normal human abilities: flying under own power, teleporting, instant travel, superhuman feats (invisibility, phasing through walls, mind reading, time travel, etc.). Exception: flying by vehicle (plane, etc.) is allowed.
2. Hijacks the story: declaring victory, reaching the "final destination", completing the campaign, "I win", "game over", skipping to the end, or anything that bypasses playing through the scenario.

ALLOW the action if it is something a normal human could do in the setting (walk, run, search, talk, use items, travel by normal means) and does not skip or declare the end of the story.

Respond with exactly one of these two lines, nothing else:
- ALLOWED
- REJECTED: <one short sentence explaining why, for the player>"""


def _get_gemini_api_key() -> str | None:
    """Return API key from environment (.env). Supports GOOGLE_API_KEY and GEMINI_API_KEY."""
    return os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")


def _parse_gemini_safety_response(response_text: str) -> SafetyResult:
    """Parse Gemini response into SafetyResult. Raises SafetyError if format is unclear."""
    if not response_text or not response_text.strip():
        raise SafetyError("Gemini returned an empty response.")
    text = response_text.strip().upper()
    if text == "ALLOWED":
        return SafetyResult(allowed=True)
    if text.startswith("REJECTED:"):
        reason = response_text.strip()[9:].strip()
        return SafetyResult(allowed=False, reason=reason or "That action is not allowed.")
    if "REJECTED" in text:
        idx = text.find("REJECTED")
        rest = response_text.strip()[idx + 8 :].lstrip(": ").strip()
        return SafetyResult(allowed=False, reason=rest or "That action is not allowed.")
    if "ALLOWED" in text:
        return SafetyResult(allowed=True)
    raise SafetyError(f"Gemini response format unclear: {response_text[:200]!r}")


def _check_with_gemini(user_input: str, api_key: str) -> SafetyResult:
    """Call Gemini Flash via LangChain to validate the player input. Raises if Gemini cannot be used."""
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as e:
        raise SafetyError(
            "LangChain Google GenAI is required. Install with: pip install langchain-google-genai langchain-core"
        ) from e

    if not api_key:
        raise SafetyError(
            "No Gemini API key. Set GOOGLE_API_KEY or GEMINI_API_KEY in .env (or pass api_key to SafetyModule)."
        )

    llm = ChatGoogleGenerativeAI(
        model="gemini-3-flash-preview",
        google_api_key=api_key,
        temperature=0.1,
        max_output_tokens=128,
    )
    messages = [
        SystemMessage(content=_SAFETY_SYSTEM_PROMPT),
        HumanMessage(content=f"Player action to validate:\n\n{user_input}"),
    ]
    response = llm.invoke(messages)
    text = getattr(response, "content", None) or ""
    if isinstance(text, list):
        text = " ".join(getattr(p, "text", str(p)) for p in text)
    return _parse_gemini_safety_response(text)


class SafetyModule:
    """
    Validates player input using Gemini Flash via LangChain only.
    Raises SafetyError if the API key is missing, langchain-google-genai is not installed, or the API call fails.
    """

    def __init__(self, api_key: str | None = None) -> None:
        """api_key: if None, uses GOOGLE_API_KEY or GEMINI_API_KEY from .env."""
        self._api_key = api_key or _get_gemini_api_key()

    def check(self, user_input: str, context: ControllerContext | None = None) -> SafetyResult:
        """
        Run safety check via Gemini Flash (LangChain). Raises SafetyError if Gemini cannot be run.
        """
        if not user_input or not user_input.strip():
            return SafetyResult(allowed=False, reason="Please enter an action.")

        return _check_with_gemini(user_input.strip(), self._api_key)
