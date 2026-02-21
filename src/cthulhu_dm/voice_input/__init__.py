"""
Voice input: collect each player's action via speech-to-text (Deepgram Flux).

Use after narration: call collect_player_actions(players) to prompt each player
in turn and get back a dict {player_name: spoken_action}.
"""

from cthulhu_dm.voice_input.collect_actions import (
    collect_player_actions,
    collect_player_actions_async,
    collect_single_player_action,
    collect_single_player_action_async,
)
from cthulhu_dm.voice_input.flux_listener import listen_until_end_of_turn

__all__ = [
    "collect_player_actions",
    "collect_player_actions_async",
    "collect_single_player_action",
    "collect_single_player_action_async",
    "listen_until_end_of_turn",
]
