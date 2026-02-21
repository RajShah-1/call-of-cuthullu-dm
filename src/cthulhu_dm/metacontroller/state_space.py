"""State space checker: validates player location and actions against the state-action graph."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_json(path: str | Path) -> dict[str, Any]:
    """Load JSON from file path."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _nodes_by_id(graph: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Index graph nodes by id."""
    return {n["id"]: n for n in graph.get("nodes", [])}


def _edges_from(graph: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Index edges by source node id."""
    by_source: dict[str, list[dict[str, Any]]] = {}
    for e in graph.get("edges", []):
        src = e.get("source")
        if src not in by_source:
            by_source[src] = []
        by_source[src].append(e)
    return by_source


class StateSpaceChecker:
    """
    Checks whether the player's current location and proposed action are valid
    according to the Call of Cthulhu state-action graph and user characteristics.
    """

    def __init__(
        self,
        user_info: dict[str, Any] | str | Path | None = None,
        state_action_graph: dict[str, Any] | str | Path | None = None,
    ) -> None:
        if user_info is None and state_action_graph is None:
            self._user_info: dict[str, Any] = {}
            self._graph: dict[str, Any] = {"nodes": [], "edges": []}
            self._nodes_by_id = {}
            self._edges_from = {}
            return

        if isinstance(user_info, (str, Path)):
            self._user_info = _load_json(user_info)
        else:
            self._user_info = user_info or {}

        if isinstance(state_action_graph, (str, Path)):
            self._graph = _load_json(state_action_graph)
        else:
            self._graph = state_action_graph or {"nodes": [], "edges": []}

        self._nodes_by_id = _nodes_by_id(self._graph)
        self._edges_from = _edges_from(self._graph)

    @property
    def current_location_id(self) -> str | None:
        """Player's current state node id from user_info (e.g. 'adrift_in_lifeboat')."""
        return self._user_info.get("location") or None

    @property
    def current_node(self) -> dict[str, Any] | None:
        """Full node for current location, or None if unknown."""
        loc = self.current_location_id
        return self._nodes_by_id.get(loc) if loc else None

    @property
    def valid_transition_actions(self) -> list[str]:
        """List of action labels that are valid transitions from the current state."""
        loc = self.current_location_id
        if not loc:
            return []
        edges = self._edges_from.get(loc, [])
        return [e.get("action", "") for e in edges if e.get("action")]

    @property
    def valid_transitions(self) -> list[dict[str, Any]]:
        """Full list of edges (with action, target, conditions) from current state."""
        loc = self.current_location_id
        if not loc:
            return []
        return self._edges_from.get(loc, [])

    @property
    def is_terminal(self) -> bool:
        """True if the current state is an ending (no valid narrative continuation)."""
        node = self.current_node
        return bool(node and node.get("is_terminal"))

    @property
    def user_characteristics_summary(self) -> str:
        """Short summary of user stats for prompt context (sanity, HP, key skills)."""
        parts = []
        if self._user_info.get("sanity") is not None:
            parts.append(f"Sanity: {self._user_info['sanity']}")
        if self._user_info.get("hit_points") is not None:
            parts.append(f"HP: {self._user_info['hit_points']}")
        if self._user_info.get("occupation"):
            parts.append(f"Occupation: {self._user_info['occupation']}")
        skills = self._user_info.get("skills")
        if isinstance(skills, dict) and skills:
            # Optionally list a few key skills; keep it short
            key_skills = ["Spot Hidden", "Dodge", "Library Use", "Pilot (Boat)"]
            present = [f"{k}({v.get('regular', v)})" for k, v in skills.items() if k in key_skills]
            if present:
                parts.append("Relevant skills: " + ", ".join(present[:4]))
        return "; ".join(parts) if parts else ""

    def format_state_context_for_prompt(self) -> str:
        """
        Build a block of text describing current state and valid actions
        for inclusion in the safety LLM prompt.
        """
        node = self.current_node
        if not node:
            loc_id = self.current_location_id or "unknown"
            return (
                f"Current state id: {loc_id} (not found in graph). "
                "No location-based constraints can be applied."
            )

        lines = [
            f"Current state id: {node.get('id', '?')}.",
            f"World state: {node.get('world_state', '')}",
            f"Player location: {node.get('player_location', '')}",
        ]
        # valid_actions = self.valid_transition_actions
        # if valid_actions:
        #     lines.append(
        #         "Valid narrative transitions from here (player action or outcome): "
        #         + ", ".join(valid_actions)
        #     )
        # else:
        #     if node.get("is_terminal"):
        #         lines.append(
        #             "This is a terminal/ending state. No further narrative transitions are allowed."
        #         )
        #     else:
        #         lines.append("No outgoing transitions defined in the graph.")

        summary = self.user_characteristics_summary
        if summary:
            lines.append(f"Investigator: {summary}")

        return "\n".join(lines)

    def check_action_against_state_space(self, user_input: str) -> tuple[bool, str | None]:
        """
        Decide whether the described action is consistent with the state-action graph.
        Returns (allowed, reason_if_rejected).
        - If current state is unknown, allow (no graph constraint).
        - If current state is terminal, reject any action that implies continuing the story.
        - Otherwise allow; the LLM will use valid_transition_actions in the prompt
          to judge semantic fit.
        """
        if not (user_input or "").strip():
            return False, "Please enter an action."

        node = self.current_node
        if not node:
            return True, None  # No graph constraint

        if node.get("is_terminal"):
            # Reject actions that sound like continuing play
            lower = user_input.strip().lower()
            continue_keywords = (
                "go to", "enter", "walk", "run", "search", "open", "take", "leave",
                "head", "move", "explore", "investigate", "climb", "navigate", "steer",
                "look", "examine", "talk", "attack", "flee", "use the", "pick up",
            )
            if any(kw in lower for kw in continue_keywords):
                return False, (
                    "The scenario has reached an ending state. "
                    "No further narrative actions are possible."
                )

        return True, None
