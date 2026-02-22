"""Meta controller: safety, tension, pacing, and narrative oversight."""

from cthulhu_dm.metacontroller.base import ControllerContext, MetaController
from cthulhu_dm.metacontroller.combat import CombatEngine, CombatRuntimeState
from cthulhu_dm.metacontroller.roll import perform_roll, RollResult
from cthulhu_dm.metacontroller.roll_check import RollDecision, RollError, RollModule
from cthulhu_dm.metacontroller.safety import SafetyError, SafetyModule, SafetyResult, SafetyVerdict
from cthulhu_dm.metacontroller.state_space import StateSpaceChecker

__all__ = [
    "ControllerContext",
    "MetaController",
    "CombatEngine",
    "CombatRuntimeState",
    "perform_roll",
    "RollDecision",
    "RollError",
    "RollModule",
    "RollResult",
    "SafetyError",
    "SafetyModule",
    "SafetyResult",
    "SafetyVerdict",
    "StateSpaceChecker",
]
