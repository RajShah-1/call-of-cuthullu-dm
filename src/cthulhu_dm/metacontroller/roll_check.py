"""Roll check module: decides whether to roll and dice dimension from user prompt, user_info, and state-action graph."""

from __future__ import annotations

import re
import yaml
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from cthulhu_dm.metacontroller.state_space import StateSpaceChecker

if TYPE_CHECKING:
    from cthulhu_dm.metacontroller.base import ControllerContext

_MODEL = "arcee-ai/trinity-large-preview:free"


def _get_openrouter_api_key(config_path: str | Path | None = None) -> str:
    """Load OpenRouter API key from config.yaml."""
    path = Path(config_path) if config_path else Path(__file__).resolve().parent.parent.parent.parent / "config.yaml"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        key = config.get("OPENROUTER_API_KEY") or config.get("openrouter_api_key")
        if key:
            return key
    raise RollError(
        "No OpenRouter API key found. Set OPENROUTER_API_KEY (or openrouter_api_key) in config.yaml."
    )


def _default_graph_path() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "state_action_graph.json"


# Ground truth: all valid Call of Cthulhu skills. If the LLM names a skill in this set
# but the investigator does not have it in user_info.json, we return NO_ROLL and deny the action.
ALL_SKILLS: frozenset[str] = frozenset({
    "Accounting", "Appraise", "Art/Craft (Art History)", "Art/Craft (Painting)",
    "Art/Craft (Sketching)", "Charm", "Climb", "Credit Rating", "Dodge", "Drive Auto",
    "Elec Repair", "Fast Talk", "Fighting (Brawl)", "Firearms (Handgun)", "First Aid",
    "History", "Jump", "Language (Other) Italian", "Language (Other) Latin",
    "Language (Own) English", "Law", "Library Use", "Listen", "Mech. Repair",
    "Natural World", "Navigate", "Occult", "Persuade", "Pilot (Boat)", "Psychology",
    "Science (Biology)", "Science (Botany)", "Science (Zoology)", "Spot Hidden",
    "Stealth", "Swim", "Throw", "Track",
})

def _roll_system_prompt(superset_skills: list[str]) -> str:
    skills_list = ", ".join(sorted(superset_skills))
    return f"""\
You are a Call of Cthulhu Keeper acting as a RULEDICE GATE. Your job is to decide whether a dice roll is required for the player's action.

You will receive: current state, investigator sheet (skills + characteristics), and the player's action. Use only skills that appear on the investigator's sheet for "Skill:" output; if you choose a skill that the investigator does not have, the system will DENY.

Superset of valid skill names (exact spelling if you pick a skill): {skills_list}

Core rule: Default NO_ROLL. Call for a roll only when BOTH are true: (1) outcome is genuinely uncertain, (2) outcome has meaningful consequence (risk, harm, time pressure, lost opportunity, escalation, important information). If either is missing, output NO_ROLL.

Skill selection:
- Specialized action (surgery, piloting boat in demanding conditions, operating machinery, demolitions, casting spell, hotwiring): requires that skill. If the investigator does not have that skill on their sheet, output DENY: <short reason>.
- Normal-human action (climb, push, search room, avoid hazards, quick judgment): if the investigator has a relevant skill, use it; otherwise use a Characteristic — STR (force, lift, break), DEX (balance, agility, hazards, reactions), INT (reasoning, deduction), CON (endurance), POW (mental resilience), APP (presence), SIZ (mass/impact), EDU (knowledge recall). Do not deny for lacking skill; use a characteristic instead.

Interpretation:
- Navigate = wayfinding, bearings, maps, direction over distance. Not for avoiding a single obstacle nearby; that is DEX or INT.
- Steering/rowing/sailing toward a destination = Pilot (Boat), not DEX (unless trivial, then NO_ROLL). Operating the craft (heading, wind/current, timing strokes, surf/rocks) = Pilot (Boat); if they lack it, DENY. Helping without controlling = NO_ROLL or DEX. Bracing, keeping bow pointed, balance = DEX or STR.
- Match what the action actually tests; do not over-map verbs to skill names.

Dice: d100 for skills and characteristics. d4, d6, or d10 only for damage, sanity loss, luck table, or explicitly requested small random outcomes.

Output format — reply with exactly one of the following (parser reads first line then optional second line):

  NO_ROLL

  DENY: <one short sentence>

  ROLL: d100
  Skill: <exact skill name from investigator's list>

  ROLL: d100
  Characteristic: STR|DEX|INT|CON|APP|POW|SIZ|EDU

  ROLL: d4
  (or ROLL: d6 or ROLL: d10 — no second line)

Be conservative; do not invent rolls to create drama.
"""


class RollError(Exception):
    """Raised when the roll decision cannot be run (missing key, API error, or invalid response)."""


@dataclass
class RollDecision:
    """Result of the roll module: whether to roll and which die."""

    should_roll: bool
    dice: str | None = None  # e.g. "d100", "d6"
    skill_or_stat: str | None = None  # optional, e.g. "Pilot (Boat)", "Spot Hidden"
    action_denied: bool = False  # True if skill is in ground truth but not in user_info
    deny_reason: str | None = None  # reason when action_denied

    def __post_init__(self) -> None:
        if self.should_roll and not self.dice:
            self.dice = "d100"


def _parse_roll_response(text: str) -> RollDecision:
    raw = (text or "").strip()
    if not raw:
        raise RollError("LLM returned an empty response.")

    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    first = lines[0].upper() if lines else ""

    if first == "NO_ROLL":
        return RollDecision(should_roll=False)

    if first.startswith("DENY:"):
        reason = lines[0][len("DENY:"):].strip() or "Action denied."
        return RollDecision(
            should_roll=False,
            action_denied=True,
            deny_reason=reason,
        )

    if first.startswith("ROLL:"):
        rest = lines[0][len("ROLL:"):].strip()
        dice_match = re.search(r"d(\d+)", rest, re.IGNORECASE)
        dice = f"d{dice_match.group(1)}" if dice_match else "d100"
        skill_or_stat = None
        for ln in lines[1:]:
            if ln.upper().startswith("SKILL:") or ln.upper().startswith("CHARACTERISTIC:"):
                skill_or_stat = ln.split(":", 1)[-1].strip()
                break
        return RollDecision(should_roll=True, dice=dice, skill_or_stat=skill_or_stat or None)

    raise RollError(f"Unexpected roll response format: {raw[:200]!r}")


class RollModule:
    """Decides whether to roll and the dice dimension using the same model as the safety module."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        config_path: str | Path | None = None,
        user_info: dict[str, Any] | str | Path | None = None,
        state_action_graph: dict[str, Any] | str | Path | None = None,
    ) -> None:
        self._api_key = api_key or _get_openrouter_api_key(config_path)
        self._llm = ChatOpenAI(
            api_key=self._api_key,
            base_url="https://openrouter.ai/api/v1",
            model=_MODEL,
            temperature=0.1,
            max_tokens=128,
        )
        self._user_info = user_info
        self._state_action_graph = state_action_graph

    def _state_space_checker(self, context: ControllerContext | None) -> StateSpaceChecker | None:
        user_info: dict[str, Any] | str | Path | None = None
        graph: dict[str, Any] | str | Path | None = None

        if context and context.character_state:
            user_info = context.character_state
        if user_info is None:
            user_info = self._user_info

        if context and getattr(context, "state_action_graph", None) is not None:
            graph = context.state_action_graph
        if graph is None:
            graph = self._state_action_graph
        if graph is None and _default_graph_path().exists():
            graph = str(_default_graph_path())

        if user_info is None and graph is None:
            return None
        return StateSpaceChecker(user_info=user_info, state_action_graph=graph)

    def _build_context_block(self, state_checker: StateSpaceChecker) -> str:
        """Build context string: state, investigator skills (full), and characteristics."""
        node = state_checker.current_node
        ui = state_checker._user_info
        lines = []
        if node:
            lines.extend([
                f"Current state id: {node.get('id', '?')}.",
                f"World state: {node.get('world_state', '')}",
                f"Player location: {node.get('player_location', '')}",
            ])
            valid_actions = state_checker.valid_transition_actions
            if valid_actions:
                lines.append("Valid transitions from here: " + ", ".join(valid_actions))
        else:
            lines.append(f"Current state id: {state_checker.current_location_id or 'unknown'}.")

        # Investigator skills (full list) — only these may be used for ROLL Skill:
        skills = ui.get("skills") or {}
        if isinstance(skills, dict) and skills:
            skill_list = [f"{k}:{v.get('regular', v)}" for k, v in skills.items()]
            lines.append("Investigator's skills (name: regular %): " + ", ".join(skill_list))
        else:
            lines.append("Investigator's skills: none")

        # Characteristics — use when no skill in superset matches (e.g. STR, DEX, INT, CON, APP, POW, SIZ, EDU)
        characteristics = ui.get("characteristics") or {}
        if isinstance(characteristics, dict) and characteristics:
            char_list = [f"{k}:{v.get('regular', v)}" for k, v in characteristics.items()]
            lines.append("Investigator's characteristics (name: regular %): " + ", ".join(char_list))
        else:
            lines.append("Investigator's characteristics: not provided")

        return "\n".join(lines)

    def decide(
        self,
        user_prompt: str,
        context: ControllerContext | None = None,
    ) -> RollDecision:
        """
        Decide whether to roll and what dice dimension based on user prompt, Not every action requires a roll; if the action is purely narrative or doesn't have a meaningful uncertainty, return should_roll=False. Use user_prompt, user_info from context or init, and state_action_graph from context or init to make the decision. If the LLM suggests rolling but the required skill is in the ground truth set of valid skills and not in the investigator's skills from user_info, return should_roll=False with action_denied=True. This ensures we don't call for rolls that are doomed to fail due to missing skills. The response from the LLM must be strictly one of: "NO_ROLL", "ROLL: d100\nSkill: <skill name>", "ROLL: d6\nCharacteristic: <char name>", or "DENY: <reason>". Raise RollError on any parsing issues or unexpected formats.
        But if this is not a very specific skill-based action and the investigator doesn't have the skill, consider whether a characteristic-based roll would be appropriate before denying. For example, if the action is "dodge out of the way" and the investigator doesn't have a specific "Dodge" skill but has a decent DEX characteristic, it might be better to call for a "ROLL: d100\nCharacteristic: DEX" instead of denying outright. Use the context of the action and the investigator's stats to make a nuanced decision. Always ensure that rolls are only called for when there's meaningful uncertainty and potential for failure, and avoid rolling for purely narrative actions or those that should succeed automatically. Use the LLM to interpret the player's intent and the context, but apply grounding checks against the investigator's actual skills and characteristics to ensure the roll decision is valid.
        user_info, and state_action_graph. Uses the same OpenRouter model as safety.py.
        Raises RollError on failure.
        """
        stripped = (user_prompt or "").strip()
        if not stripped:
            return RollDecision(should_roll=False)

        state_checker = self._state_space_checker(context)
        system_content = _roll_system_prompt(sorted(ALL_SKILLS))
        human_parts = [f"Player action:\n\n{stripped}"]

        suggested = getattr(context, "suggested_actions", None) if context else None
        if suggested and isinstance(suggested, (list, tuple)):
            actions_list = "\n".join(f"- {a}" for a in suggested if a)
            human_parts.append(
                f"Suggested actions from the Keeper for this player (use these as hints when the player's action aligns with one):\n{actions_list}"
            )

        if state_checker is not None:
            context_block = self._build_context_block(state_checker)
            system_content += f"\n\n--- Current state and investigator (skills + characteristics) ---\n{context_block}\n---"
            human_parts.append(
                "Match the action to a skill from the superset if applicable; if that skill is not in the investigator's list, output DENY. If no skill fits, consider characteristics and output ROLL with Characteristic or NO_ROLL."
            )

        messages = [
            SystemMessage(content=system_content),
            HumanMessage(content="\n\n".join(human_parts)),
        ]
        response = self._llm.invoke(messages)
        content = response.content if isinstance(response.content, str) else str(response.content)
        decision = _parse_roll_response(content)

        # Ground truth check: if LLM named a skill in ALL_SKILLS but investigator doesn't have it, deny
        if decision.should_roll and decision.skill_or_stat and state_checker is not None:
            user_skills_raw = state_checker._user_info.get("skills") or {}
            user_skill_keys = set(user_skills_raw.keys()) if isinstance(user_skills_raw, dict) else set()
            named_skill = decision.skill_or_stat.strip()
            if named_skill in ALL_SKILLS and named_skill not in user_skill_keys:
                return RollDecision(
                    should_roll=False,
                    action_denied=True,
                    deny_reason=f"Investigator does not have the required skill: {named_skill}.",
                )

        return decision
