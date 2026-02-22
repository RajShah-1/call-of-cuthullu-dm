"""Roll module: performs the dice roll when given a RollDecision from roll_check and a perform_roll call."""

from __future__ import annotations

import re
import random
from dataclasses import dataclass
from typing import Any

from cthulhu_dm.metacontroller.roll_check import RollDecision


@dataclass
class RollResult:
    """Result of performing a roll (when perform_roll was called and decision allowed it)."""

    performed: bool  # True if a roll was actually made
    dice: str  # e.g. "d100", "d6"
    value: int  # result of the roll (1 to N)
    target: int | None = None  # roll-under target from skill/characteristic, if applicable
    success: bool | None = None  # for d100: True if value <= target, None if no target
    skill_or_stat: str | None = None  # echo from RollDecision
    success_level: str | None = None  # e.g. "regular: a regular success was obtained"
    is_critical: bool = False
    is_fumble: bool = False
    counts_as_failure: bool = False  # True when roll is failure or fumble (for game logic)

    def __str__(self) -> str:
        if not self.performed:
            return "No roll performed."
        out = f"Rolled {self.dice}: {self.value}"
        if self.skill_or_stat:
            out += f" for {self.skill_or_stat}"
        if self.target is not None:
            out += f" (target {self.target})"
        if self.success_level:
            out += f" — {self.success_level}"
        elif self.success is not None:
            out += " — success" if self.success else " — failure"
        return out

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-serializable dict representing this result."""
        return {
            "performed": self.performed,
            "dice": self.dice,
            "value": self.value,
            "target": self.target,
            "success": self.success,
            "skill_or_stat": self.skill_or_stat,
            "success_level": self.success_level,
            "is_critical": self.is_critical,
            "is_fumble": self.is_fumble,
            "counts_as_failure": self.counts_as_failure,
        }


def _parse_dice_sides(dice: str) -> int:
    """Return number of sides from 'd100' or 'd6'."""
    match = re.match(r"d(\d+)", dice or "", re.IGNORECASE)
    return int(match.group(1)) if match else 100


def _get_target_from_user_info(
    user_info: dict[str, Any] | None,
    skill_or_stat: str | None,
) -> int | None:
    """Get roll-under target for a skill or characteristic from user_info."""
    if not user_info or not skill_or_stat:
        return None
    name = skill_or_stat.strip()
    # Skill
    skills = user_info.get("skills") or {}
    if isinstance(skills, dict) and name in skills:
        raw = skills[name]
        if isinstance(raw, dict):
            val = raw.get("regular")
        else:
            val = raw
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError):
                return None
    # Characteristic (STR, DEX, INT, CON, APP, POW, SIZ, EDU)
    characteristics = user_info.get("characteristics") or {}
    if isinstance(characteristics, dict) and name in characteristics:
        raw = characteristics[name]
        if isinstance(raw, dict):
            val = raw.get("regular")
        else:
            val = raw
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError):
                return None
    return None

ALLOWED_DICE = {"d4": 4, "d6": 6, "d10": 10, "d100": 100}

# CoC 7e success level keys -> human-readable description (level: description)
SUCCESS_LEVEL_DESCRIPTIONS: dict[str, str] = {
    "critical": "critical success was obtained; grants additional advantage or benefit",
    "extreme": "extreme success was obtained; outcome is especially favorable",
    "hard": "hard success was obtained; a solid success with good effect",
    "regular": "regular success was obtained; the check succeeds as normal",
    "failure": "failure was obtained; the check does not succeed",
    "fumble": "fumble was obtained; worst outcome, with disadvantage or complication",
}


def _format_success_level(level: str | None) -> str | None:
    """Return 'level: description' for the given CoC success level key, or None."""
    if not level:
        return None
    desc = SUCCESS_LEVEL_DESCRIPTIONS.get(level)
    if desc is None:
        return level  # unknown level, pass through
    return f"{level}: {desc}"


def _roll_basic_die(dice: str, rng: random.Random) -> int:
    dice = dice.lower()
    if dice not in ALLOWED_DICE:
        raise ValueError(f"Unsupported dice type: {dice}")

    sides = ALLOWED_DICE[dice]
    return rng.randint(1, sides)


def _roll_d100_with_bonus_penalty(
    rng: random.Random,
    bonus_dice: int = 0,
    penalty_dice: int = 0,
) -> int:
    """
    Call of Cthulhu 7e bonus/penalty dice for d100.
    """
    ones = rng.randint(0, 9)
    tens_rolls = [rng.randint(0, 9)]

    extra = max(bonus_dice, penalty_dice)
    for _ in range(extra):
        tens_rolls.append(rng.randint(0, 9))

    if bonus_dice > 0:
        tens = min(tens_rolls)
    elif penalty_dice > 0:
        tens = max(tens_rolls)
    else:
        tens = tens_rolls[0]

    value = tens * 10 + ones
    return 100 if value == 0 else value


def _determine_coc_success(value: int, target: int):
    """
    Implements Call of Cthulhu 7e success rules.
    """
    is_critical = False
    is_fumble = False
    success_level = None

    # Critical
    if target >= 50 and 1 <= value <= 5:
        is_critical = True
        success_level = "critical"
    elif value == 1:
        is_critical = True
        success_level = "critical"

    # Fumble
    if value == 100:
        is_fumble = True
    elif target < 50 and 96 <= value <= 100:
        is_fumble = True

    # Success tiers
    if not is_fumble and not is_critical:
        if value <= target // 5:
            success_level = "extreme"
        elif value <= target // 2:
            success_level = "hard"
        elif value <= target:
            success_level = "regular"
        else:
            success_level = "failure"

    if is_fumble:
        success_level = "fumble"

    return success_level, is_critical, is_fumble


def perform_roll(
    decision: RollDecision,
    *,
    user_info: dict[str, Any] | None = None,
    perform_roll_call: bool = True,
    rng: random.Random | None = None,
) -> RollResult:
    if rng is None:
        rng = random.SystemRandom()

    if not perform_roll_call or not decision.should_roll or decision.action_denied:
        return RollResult(
            performed=False,
            dice=decision.dice or "d100",
            value=0,
            skill_or_stat=decision.skill_or_stat,
        )

    dice = (decision.dice or "d100").lower()

    # === d100 (Call of Cthulhu logic) ===
    if dice == "d100":
        value = _roll_d100_with_bonus_penalty(
            rng,
            getattr(decision, "bonus_dice", 0),
            getattr(decision, "penalty_dice", 0),
        )

        target = _get_target_from_user_info(user_info, decision.skill_or_stat)

        success = None
        success_level = None
        is_critical = False
        is_fumble = False

        if target is not None:
            success_level, is_critical, is_fumble = _determine_coc_success(value, target)
            success = success_level not in ("failure", "fumble")

        counts_as_failure = success_level in ("failure", "fumble")

        return RollResult(
            performed=True,
            dice=dice,
            value=value,
            target=target,
            success=success,
            success_level=_format_success_level(success_level),
            is_critical=is_critical,
            is_fumble=is_fumble,
            counts_as_failure=counts_as_failure,
            skill_or_stat=decision.skill_or_stat,
        )

    # === d4, d6, d10 (simple rolls) ===
    if dice in {"d4", "d6", "d10"}:
        value = _roll_basic_die(dice, rng)

        return RollResult(
            performed=True,
            dice=dice,
            value=value,
            skill_or_stat=decision.skill_or_stat,
        )

    raise ValueError(f"Unsupported dice type: {dice}")