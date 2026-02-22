"""Meta controller backbone: coordinates safety, tension, and narrative oversight."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from cthulhu_dm.metacontroller.safety import SafetyModule, SafetyResult


@dataclass
class ControllerContext:
    """Current game/scene context for meta controller decisions."""

    scene_description: str = ""
    character_state: dict[str, Any] | None = None
    state_action_graph: dict[str, Any] | None = None
    tension_level: float = 0.5
    suggested_actions: list[str] | None = None  # DM's suggested actions for this player (set by safety from last_dm_output)
    # Raw data for safety to derive scene + suggested_actions (pipeline only sets these):
    custom_scene_text: str = ""
    last_dm_output: dict[str, Any] | None = None
    # Extensible: add pacing, location, inventory, etc.


class MetaController(ABC):
    """
    Hidden director above the narrative engine.
    Knows characters, judges state, tracks tension/pacing, adjusts difficulty.
    """

    def __init__(
        self,
        safety: SafetyModule | None = None,
        config_path: str | None = None,
    ) -> None:
        self.safety = safety or SafetyModule(config_path=config_path)

    def check_player_input(self, user_input: str, context: ControllerContext | None = None, game_history: list[dict[str, Any]] | None = None) -> SafetyResult:
        """
        Run safety (and future) checks on player input before it reaches the narrative engine.
        Returns a result indicating whether the input is allowed and why not if rejected.
        
        Args:
            user_input: The player's action input
            context: Current game context
            game_history: Optional list of previous game state nodes for consistency checks
        """
        return self.safety.check(user_input, context, game_history=game_history)

    # Future hooks for tension, pacing, difficulty (stub for backbone)
    def get_tension_level(self, context: ControllerContext) -> float:
        """Return current tension level (0–1). Override for dynamic tracking."""
        return context.tension_level

    def should_roll_dice(self, action: str, context: ControllerContext) -> bool:
        """Decide if this action warrants a dice roll. Override for intentional dice use."""
        return False
