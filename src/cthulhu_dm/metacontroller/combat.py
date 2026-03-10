from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from cthulhu_dm.llm import get_openrouter_settings
from cthulhu_dm.metacontroller.base import ControllerContext
from cthulhu_dm.metacontroller.roll import perform_roll
from cthulhu_dm.metacontroller.roll_check import RollModule


@dataclass
class YounglingState:
    id: int
    hp: int = 8
    next_attack: str = "1d6+1"  # updated each round from model's next_state_hint


@dataclass
class EnemyGroup:
    enemy_type: str = "youngling"
    count: int = 2
    hp_per_enemy: int = 8
    attack_damage: str = "1d6+1"
    younglings: list[YounglingState] = field(default_factory=list)

    @property
    def total_hp(self) -> int:
        return sum(y.hp for y in self.younglings)

    @property
    def alive_younglings(self) -> list[YounglingState]:
        return [y for y in self.younglings if y.hp > 0]

    def apply_damage(self, damage: int) -> None:
        """Distribute incoming damage across alive younglings evenly (round-robin)."""
        alive = self.alive_younglings
        if not alive or damage <= 0:
            return
        # Distribute damage round-robin across alive younglings
        remaining = damage
        idx = 0
        while remaining > 0 and any(y.hp > 0 for y in alive):
            y = alive[idx % len(alive)]
            dealt = min(y.hp, remaining)
            y.hp -= dealt
            remaining -= dealt
            idx += 1
            alive = [y for y in alive if y.hp > 0]
            if not alive:
                break

    def sync_from_model(self, per_youngling: list[dict[str, Any]]) -> None:
        """Apply per-youngling hp updates from the model response."""
        for entry in per_youngling:
            yid = entry.get("youngling_id")
            remaining_hp = entry.get("remaining_hp")
            next_attack = entry.get("next_attack")
            for y in self.younglings:
                if y.id == yid:
                    if remaining_hp is not None:
                        y.hp = max(0, int(remaining_hp))
                    if next_attack:
                        y.next_attack = next_attack
                    break

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.enemy_type,
            "count": self.count,
            "hp_per_enemy": self.hp_per_enemy,
            "attack_damage": self.attack_damage,
            "total_hp": self.total_hp,
            "younglings": [
                {"id": y.id, "hp": y.hp, "next_attack": y.next_attack}
                for y in self.younglings
            ],
        }


@dataclass
class CombatRuntimeState:
    active: bool = False
    round_number: int = 0
    enemy: EnemyGroup = field(default_factory=EnemyGroup)
    trigger_reason: str = ""


class CombatEngine:
    """Special combat mode resolver driven by OpenRouter with deterministic safety rails."""

    def __init__(self, config_path: str, state_action_graph: dict[str, Any] | None = None) -> None:
        self.config_path = config_path
        self._api_key = self._load_openrouter_api_key(config_path)
        settings = get_openrouter_settings(config_path)
        self._llm = ChatOpenAI(
            api_key=self._api_key,
            base_url=settings.base_url,
            model=settings.model,
            temperature=0.3,
            max_tokens=1400,
        )
        self._roll_module = RollModule(config_path=config_path, state_action_graph=state_action_graph)
        self._rng = random.SystemRandom()

    @staticmethod
    def _load_openrouter_api_key(config_path: str | Path) -> str:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        key = config.get("OPENROUTER_API_KEY") or config.get("openrouter_api_key")
        if not key:
            raise ValueError("Missing OPENROUTER_API_KEY (or openrouter_api_key) in config.yaml")
        return str(key)

    @staticmethod
    def _extract_json_text(raw: str) -> str:
        txt = (raw or "").strip()
        if txt.startswith("```"):
            txt = re.sub(r"^```(?:json)?\s*", "", txt)
            txt = re.sub(r"\s*```$", "", txt)
        return txt.strip()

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
            "1) Each youngling has a fixed base HP of 8. Track each youngling individually by their id.\n"
            "2) Use player action validations and roll outcomes provided in input.\n"
            "3) Do not invent weapons/skills players do not have.\n"
            "4) Determine if combat continues or ends this round (combat_over true/false).\n"
            "5) If combat ends, provide end_reason from: enemies_defeated | players_fled | players_defeated | narrative_exit.\n"
            "6) Provide concise per-player and per-youngling combat narration with concrete hp_change/sanity_change deltas.\n"
            "7) For each youngling in per_youngling, set remaining_hp as the current HP after this round's damage, "
            "and set next_attack to the dice expression they will use next round (escalate if HP is low, e.g. '2d6+2').\n"
            "8) hp_change values must be non-negative integers (absolute damage amount). "
            "If action was invalid or roll failed, hp_change should be 0.\n"
            "9) Output valid JSON only with schema below.\n\n"
            "Output schema:\n"
            "{\n"
            "  \"combat_over\": bool,\n"
            "  \"end_reason\": \"enemies_defeated|players_fled|players_defeated|narrative_exit|ongoing\",\n"
            "  \"enemy_hp_delta\": int,\n"
            "  \"per_player\": [\n"
            "    {\"player_name\": str, \"narrative\": str, \"hp_change\": int, \"remaining_hp\": int, "
            "\"sanity_change\": int, \"remaining_sanity\": int, \"suggested_action\": str}\n"
            "  ],\n"
            "  \"per_youngling\": [\n"
            "    {\"youngling_id\": int, \"narrative\": str, \"hp_change\": int, \"remaining_hp\": int, \"next_attack\": str}\n"
            "  ],\n"
            "  \"round_summary\": str,\n"
            "  \"next_state_hint\": str\n"
            "}\n\n"
            f"COMBAT_INPUT:\n{json.dumps(payload, indent=2)}"
        )

    def start_combat(self, enemy_count: int = 1, reason: str = "") -> CombatRuntimeState:
        count = max(1, int(enemy_count or 1))
        younglings = [
            YounglingState(id=i + 1, hp=8, next_attack="1d6+1")
            for i in range(count)
        ]
        enemy = EnemyGroup(
            enemy_type="youngling",
            count=count,
            hp_per_enemy=8,
            attack_damage="1d6+1",
            younglings=younglings,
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

        # Apply player damage to individual younglings before sending to model
        state.enemy.apply_damage(enemy_total_damage)

        llm_payload = {
            "round_number": state.round_number,
            "location": current_node_id,
            "enemy_state": state.enemy.to_dict(),
            "resolved_actions": resolved_actions,
        }

        prompt = self._build_combat_prompt(llm_payload)

        try:
            resp = self._llm.invoke([HumanMessage(content=prompt)])
            content = resp.content if isinstance(resp.content, str) else str(resp.content)
            model_result = json.loads(self._extract_json_text(content))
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
                "per_youngling": [
                    {
                        "youngling_id": y.id,
                        "narrative": f"Youngling {y.id} continues to fight." if y.hp > 0 else f"Youngling {y.id} is defeated.",
                        "hp_change": 0,
                        "remaining_hp": y.hp,
                        "next_attack": y.next_attack,
                    }
                    for y in state.enemy.younglings
                ],
                "round_summary": "Combat round resolved with fallback logic.",
                "next_state_hint": current_node_id or "",
            }

        # Sync authoritative per-youngling state from model (next_attack + confirmation of remaining_hp)
        per_youngling = model_result.get("per_youngling") or []
        state.enemy.sync_from_model(per_youngling)

        # Clamp: model cannot heal younglings beyond what we already computed
        # (apply_damage already set the floor; sync_from_model respects max(0, ...))
        if state.enemy.total_hp == 0:
            model_result["combat_over"] = True
            model_result["end_reason"] = "enemies_defeated"

        model_result["combat_state"] = {
            "active": not bool(model_result.get("combat_over", False)),
            "round_number": state.round_number,
            "enemy_total_hp": state.enemy.total_hp,
            "enemy_count": state.enemy.count,
            "enemy_type": state.enemy.enemy_type,
            "younglings": [
                {"id": y.id, "hp": y.hp, "next_attack": y.next_attack}
                for y in state.enemy.younglings
            ],
        }

        return model_result