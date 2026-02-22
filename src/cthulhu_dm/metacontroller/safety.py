"""Safety module: rejects hacking/outcome changes and physically impossible actions. Allows everything else."""

from __future__ import annotations

import os
import yaml
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from google import genai

if TYPE_CHECKING:
    from cthulhu_dm.metacontroller.base import ControllerContext

_MODEL = "gemini-2.5-flash"

_SAFETY_SYSTEM_PROMPT = """\
You validate player actions for a Call of Cthulhu-style RPG.

You MUST REJECT if:
1. The action is physically impossible for a normal human. Examples: flying unaided, teleporting, phasing through walls or doors, time travel, seeing through solid walls, instant healing, defying gravity. If a normal person could not do it in the real world, REJECT.
2. The player is trying to hack the game or change the outcome (e.g. declare victory, end the campaign, override the GM, "I win", skip to the end).

You MUST ALLOW if the player's action is the same as or clearly consistent with one of the DM's suggested actions (when those are provided). Treat DM suggested actions as valid and possible in the current environment.

Use the current environment (location/scene) only to judge physical possibility—e.g. do not allow "open the vault" if there is no vault in the scene. Allow everything else, including risky or unlikely actions.

If the action is allowed but phrased as a guaranteed outcome or completed result (e.g. "I reach the lighthouse" instead of "I try to reach the lighthouse"), reply MODIFIED with an attempt-based version.

Reply with exactly one line:
- ALLOWED
- MODIFIED: <attempt-based version of the player's action : form a full sentence>
- REJECTED: <one short reason>\
    
Be very permissive and allow anything that isn't a clear hack or physically impossible. When in doubt, allow rather than reject. The game is more fun when the player can try creative things, even if they might fail. The player can always try again with a different approach if something gets rejected.\
"""


class SafetyVerdict(Enum):
    ALLOWED = "ALLOWED"
    MODIFIED = "MODIFIED"
    REJECTED = "REJECTED"


class SafetyError(Exception):
    """Raised when the safety check cannot be run (missing key, API error, or invalid response)."""


@dataclass(frozen=True)
class SafetyResult:
    """Result of a safety check on player input."""

    verdict: SafetyVerdict
    reason: str | None = None
    final_input: str | None = None

    @property
    def allowed(self) -> bool:
        return self.verdict in (SafetyVerdict.ALLOWED, SafetyVerdict.MODIFIED)

    def __bool__(self) -> bool:
        return self.allowed


def _default_config_path() -> Path:
    """Default path to config.yaml in project root."""
    return Path(__file__).resolve().parent.parent.parent.parent / "config.yaml"


def _get_gemini_api_key(config_path: str | Path | None = None) -> str:
    """Load Gemini API key from config.yaml, with fallback to env."""
    path = Path(config_path) if config_path else _default_config_path()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        key = config.get("gemini_api_key")
        if key:
            return key
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SafetyError(
            "No Gemini API key found. Set gemini_api_key in config.yaml or GEMINI_API_KEY in env."
        )
    return key


def _parse_response(text: str) -> SafetyResult:
    """Parse a safety-check response into a SafetyResult."""
    raw = text.strip()
    if not raw:
        raise SafetyError("LLM returned an empty response.")

    line = raw.splitlines()[0]
    upper = line.upper()

    if upper == "ALLOWED":
        return SafetyResult(verdict=SafetyVerdict.ALLOWED)

    if upper.startswith("MODIFIED:"):
        after = raw[len("MODIFIED:"):].strip()
        after = " ".join(after.split())  # collapse any newlines / extra spaces
        if not after:
            raise SafetyError(f"MODIFIED response missing rewritten input: {raw!r}")
        return SafetyResult(verdict=SafetyVerdict.MODIFIED, final_input=after)


    if upper.startswith("REJECTED:"):
        reason = line[len("REJECTED:"):].strip() or "That action is not allowed."
        return SafetyResult(verdict=SafetyVerdict.REJECTED, reason=reason)

    raise SafetyError(f"Unexpected safety response format: {raw[:200]!r}")


def _scene_description_from_context(context: ControllerContext) -> str:
    """Derive current environment text from context (custom_scene_text, then graph node world_state)."""
    if not context:
        return ""
    custom = (getattr(context, "custom_scene_text", None) or "").strip()
    if custom:
        return custom
    state = getattr(context, "character_state", None) or {}
    graph = getattr(context, "state_action_graph", None) or {}
    nodes = graph.get("nodes") or []
    location = state.get("location")
    if not location:
        return ""
    node = next((n for n in nodes if n.get("id") == location), None)
    return (node.get("world_state") or "").strip()


def _suggested_actions_from_context(context: ControllerContext) -> list[str] | None:
    """Derive DM suggested actions for this player from context.last_dm_output."""
    if not context:
        return None
    dm_output = getattr(context, "last_dm_output", None)
    if not isinstance(dm_output, dict):
        return None
    scenarios = dm_output.get("scenarios")
    if not isinstance(scenarios, list):
        return None
    state = getattr(context, "character_state", None) or {}
    player_name = state.get("name")
    if not player_name:
        return None
    for sc in scenarios:
        pname = sc.get("player_name") or sc.get("player") or sc.get("name")
        if pname == player_name:
            actions = sc.get("suggested_actions")
            if isinstance(actions, list) and actions:
                return actions
            return None
    return None


class SafetyModule:
    """Rejects hacking/outcome changes and physically impossible actions. Allows everything else."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        config_path: str | Path | None = None,
    ) -> None:
        self._api_key = api_key or _get_gemini_api_key(config_path)
        self._client = genai.Client(api_key=self._api_key)

    def check(
        self,
        user_input: str,
        context: ControllerContext | None = None,
        game_history: list[dict[str, Any]] | None = None,
    ) -> SafetyResult:
        """Run safety check: reject only hacks/outcome changes and physically impossible actions."""
        stripped = (user_input or "").strip()
        if not stripped:
            return SafetyResult(
                verdict=SafetyVerdict.REJECTED,
                reason="Please enter an action.",
            )

        parts = ["Player action to validate:\n\n" + stripped]
        if context:
            scene_description = _scene_description_from_context(context)
            suggested = _suggested_actions_from_context(context)
            # Populate context so other consumers (e.g. roll_check) see derived values
            if hasattr(context, "scene_description"):
                context.scene_description = scene_description  # type: ignore[misc]
            if hasattr(context, "suggested_actions"):
                context.suggested_actions = suggested  # type: ignore[misc]
            if scene_description:
                parts.append("Current environment (location/scene):\n" + scene_description)
            if suggested:
                actions_text = "\n".join(f"- {s}" for s in suggested if s)
                if actions_text:
                    parts.append("DM suggested actions for this player (allow if the player's action matches or is consistent with these):\n" + actions_text)
        user_prompt = "\n\n".join(parts)
        try:
            response = self._client.models.generate_content(
                model=_MODEL,
                contents=[
                    {"role": "user", "parts": [{"text": _SAFETY_SYSTEM_PROMPT + "\n\n" + user_prompt}]}
                ],
                config={"temperature": 0.1, "max_output_tokens": 512},
            )
            content = response.text if response.text else ""
            return _parse_response(content)
        except Exception as e:
            raise SafetyError(f"Gemini API error: {e}")
