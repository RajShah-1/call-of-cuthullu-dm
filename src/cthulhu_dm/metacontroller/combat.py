from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from google import genai
from google.genai import types

from cthulhu_dm.metacontroller.base import ControllerContext
from cthulhu_dm.metacontroller.roll import perform_roll
from cthulhu_dm.metacontroller.roll_check import RollModule


@dataclass
class EnemyGroup:
    enemy_type: str = "youngling"
    count: int = 1
    hp_per_enemy: int = 8
    attack_damage: str = "1d6+1"
    total_hp: int = 8


@dataclass
class CombatRuntimeState:
    active: bool = False
    round_number: int = 0
    enemy: EnemyGroup = field(default_factory=EnemyGroup)
    trigger_reason: str = ""


class CombatEngine:
    """Special combat mode resolver driven by Gemini 2.5 Flash with deterministic safety rails."""

    def __init__(self, config_path: str, state_action_graph: dict[str, Any] | None = None) -> None:
        self.config_path = config_path
        self._api_key = self._load_gemini_api_key(config_path)
        self._client = genai.Client(api_key=self._api_key)
        self._model = "gemini-2.5-flash"
        self._roll_module = RollModule(config_path=config_path, state_action_graph=state_action_graph)
        self._rng = random.SystemRandom()

    @staticmethod
    def _load_gemini_api_key(config_path: str | Path) -> str:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        key = config.get("gemini_api_key")
        if not key:
            raise ValueError("Missing gemini_api_key in config.yaml")
        return str(key)

    @staticmethod
    def _roll_damage(expr: str, rng: random.Random) -> int:
        txt = (expr or "").strip().lower()
        m = re.match(r"(\d+)d(\d+)([+-]\d+)?", txt)
        if not m:
            return 0
        n = int(m.group(1))
        d = int(m.group(2))
        mod = int(m.group(3) or 0)
        return sum(rng.randint(1, d) for _ in range(max(1, n))) + mod

    @staticmethod
    def _has_ranged_weapon(player: dict[str, Any]) -> bool:
        weapons = player.get("weapons") or []
        gear = (player.get("gear_and_possessions") or "").lower()
        for w in weapons:
            name = (w.get("name") if isinstance(w, dict) else "") or ""
            lname = name.lower()
            if any(k in lname for k in ["gun", "handgun", "pistol", "revolver", "rifle", "shotgun"]):
                return True
        if any(k in gear for k in ["gun", "handgun", "pistol", "revolver", "rifle", "shotgun"]):
            return True
        return False

    @staticmethod
    def _action_is_ranged(action: str) -> bool:
        txt = (action or "").lower()
        return any(k in txt for k in ["shoot", "fire", "gun", "pistol", "rifle", "revolver", "shot"])

    def _validate_action(self, player: dict[str, Any], action: str) -> tuple[bool, str | None]:
        if self._action_is_ranged(action) and not self._has_ranged_weapon(player):
            return False, "Cannot use ranged attack without a gun in weapons/possessions."
        return True, None

    @staticmethod
    def _build_combat_prompt(payload: dict[str, Any]) -> str:
        return (
            "You are the Call of Cthulhu Combat Resolver.\n"
            "Resolve ONE combat round only. Keep output as strict JSON.\n\n"
            "Rules:\n"
            "1) Younglings have fixed HP and fixed attack damage from input enemy_state.\n"
            "2) Use player action validations and roll outcomes provided in input.\n"
            "3) Do not invent weapons/skills players do not have.\n"
            "4) Determine if combat continues or ends this round (combat_over true/false).\n"
            "5) If combat ends, provide end_reason from: enemies_defeated | players_fled | players_defeated | narrative_exit.\n"
            "6) Provide concise per-player combat narration and concrete hp_change/sanity_change deltas.\n"
            "7) Output valid JSON only with schema below.\n\n"
            "Output schema:\n"
            "{\n"
            "  \"combat_over\": bool,\n"
            "  \"end_reason\": \"enemies_defeated|players_fled|players_defeated|narrative_exit|ongoing\",\n"
            "  \"enemy_hp_delta\": int,\n"
            "  \"per_player\": [\n"
            "    {\"player_name\": str, \"narrative\": str, \"hp_change\": int, \"sanity_change\": int, \"suggested_action\": str}\n"
            "  ],\n"
            "  \"round_summary\": str,\n"
            "  \"next_state_hint\": str\n"
            "}\n\n"
            f"COMBAT_INPUT:\n{json.dumps(payload, indent=2)}"
        )

    def start_combat(self, enemy_count: int = 1, reason: str = "") -> CombatRuntimeState:
        count = max(1, int(enemy_count or 1))
        enemy = EnemyGroup(
            enemy_type="youngling",
            count=count,
            hp_per_enemy=8,
            attack_damage="1d6+1",
            total_hp=8 * count,
        )
        return CombatRuntimeState(active=True, round_number=0, enemy=enemy, trigger_reason=reason)

    def resolve_round(
        self,
        state: CombatRuntimeState,
        *,
        players: list[dict[str, Any]],
        player_actions: list[str],
        current_node_id: str | None,
        state_action_graph: dict[str, Any] | None,
    ) -> dict[str, Any]:
        state.round_number += 1

        resolved_actions: list[dict[str, Any]] = []
        enemy_total_damage = 0

        for idx, player in enumerate(players):
            action = (player_actions[idx] if idx < len(player_actions) else "wait") or "wait"
            allowed, deny_reason = self._validate_action(player, action)
            effective_action = action if allowed else "defend and reposition"

            context = ControllerContext(
                character_state=player,
                state_action_graph=state_action_graph,
                tension_level=0.7,
            )
            decision = self._roll_module.decide(effective_action, context=context)
            roll_result = perform_roll(decision, user_info=player)

            damage = 0
            # FIXED: Only apply damage if action was allowed AND roll succeeded
            if allowed and (roll_result.success or roll_result.success_level in {"regular", "hard", "extreme", "critical"}):
                if self._action_is_ranged(effective_action):
                    damage = self._roll_damage("1d10", self._rng)
                else:
                    damage = self._roll_damage("1d4", self._rng)

            enemy_total_damage += max(0, damage)
            resolved_actions.append(
                {
                    "player_name": player.get("name", f"Player{idx+1}"),
                    "requested_action": action,
                    "action_allowed": allowed,
                    "deny_reason": deny_reason,
                    "effective_action": effective_action,
                    "roll": roll_result.to_json(),
                    "damage_to_enemy": damage,
                    "current_hp": int(str(player.get("hit_points", "0")) or 0),
                    "current_sanity": int(str(player.get("sanity", "0")) or 0),
                }
            )

        state.enemy.total_hp = max(0, state.enemy.total_hp - enemy_total_damage)

        llm_payload = {
            "round_number": state.round_number,
            "location": current_node_id,
            "enemy_state": {
                "type": state.enemy.enemy_type,
                "count": state.enemy.count,
                "hp_per_enemy": state.enemy.hp_per_enemy,
                "attack_damage": state.enemy.attack_damage,
                "total_hp": state.enemy.total_hp,
            },
            "resolved_actions": resolved_actions,
        }

        prompt = self._build_combat_prompt(llm_payload)

        try:
            resp = self._client.models.generate_content(
                model=self._model,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.3,
                    top_p=0.9,
                ),
                contents=[prompt],
            )
            model_result = json.loads(resp.text)
        except Exception:
            model_result = {
                "combat_over": state.enemy.total_hp <= 0,
                "end_reason": "enemies_defeated" if state.enemy.total_hp <= 0 else "ongoing",
                "enemy_hp_delta": -enemy_total_damage,
                "per_player": [
                    {
                        "player_name": a["player_name"],
                        "narrative": f"{a['player_name']} {a['effective_action']}.",
                        "hp_change": 0,
                        "sanity_change": 0,
                        "suggested_action": "press the advantage" if state.enemy.total_hp > 0 else "regroup",
                    }
                    for a in resolved_actions
                ],
                "round_summary": "Combat round resolved with fallback logic.",
                "next_state_hint": current_node_id or "",
            }

        enemy_hp_delta = int(model_result.get("enemy_hp_delta", 0) or 0)
        # Clamp so model cannot heal or overkill unexpectedly
        if enemy_hp_delta > 0:
            enemy_hp_delta = 0
        state.enemy.total_hp = max(0, state.enemy.total_hp + enemy_hp_delta)

        if state.enemy.total_hp == 0:
            model_result["combat_over"] = True
            model_result["end_reason"] = "enemies_defeated"

        model_result["combat_state"] = {
            "active": not bool(model_result.get("combat_over", False)),
            "round_number": state.round_number,
            "enemy_total_hp": state.enemy.total_hp,
            "enemy_count": state.enemy.count,
            "enemy_type": state.enemy.enemy_type,
        }

        return model_result
