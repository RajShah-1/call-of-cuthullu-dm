"""
Collect "what do you want to do?" from each player via speech-to-text.

After narration, call collect_player_actions(players) to prompt each player in turn
and return a dict mapping player name -> spoken action (transcript).
"""

import asyncio
from typing import Callable, List

from cthulhu_dm.voice_input.flux_listener import listen_until_end_of_turn


def _default_prompt(player: str) -> None:
    """Print a simple prompt to the console (no TTS)."""
    print(f"\n{player}, what do you want to do? (speak now)")


async def collect_player_actions_async(
    players: List[str],
    *,
    prompt_fn: Callable[[str], None] | None = None,
) -> dict[str, str]:
    """
    Ask each player in order what they want to do; capture speech and return actions.

    For each player we:
      1. Call prompt_fn(player) if provided, else print a default prompt.
      2. Listen to the microphone until end-of-turn (Deepgram Flux).
      3. Store the transcript as actions[player].

    Requires DEEPGRAM_API_KEY in config.yaml. Microphone must be available.

    Args:
        players: List of player identifiers (e.g. ["Player 1 - Alice", "Player 2 - Bob"]).
        prompt_fn: Optional callable(player_name) to prompt the player (e.g. TTS or print).
                   If None, a default print prompt is used.

    Returns:
        Dict mapping each player name to their spoken action (transcript string).
        Empty or failed turns are stored as "".
    """
    prompt = prompt_fn or _default_prompt
    actions: dict[str, str] = {}
    for player in players:
        prompt(player)
        transcript = await listen_until_end_of_turn()
        actions[player] = transcript or ""
    return actions


def collect_player_actions(
    players: List[str],
    *,
    prompt_fn: Callable[[str], None] | None = None,
) -> dict[str, str]:
    """
    Synchronous wrapper: ask each player what they want to do and return {player: action}.

    See collect_player_actions_async for details.
    """
    return asyncio.run(collect_player_actions_async(players, prompt_fn=prompt_fn))


async def collect_single_player_action_async(
    player_key: str,
    display_name: str | None = None,
    *,
    prompt_fn: Callable[[str], None] | None = None,
    retry_prompt: bool = False,
) -> str:
    """
    Prompt one player and return their spoken action (transcript).
    Used for initial input or re-prompt on safety/roll rejection.

    Args:
        player_key: Key to identify the player (e.g. player_id); used in prompt if display_name is None.
        display_name: Name to show in the prompt (e.g. from player_id_to_name). If None, uses player_key.
        prompt_fn: Optional callable(name) to prompt. If None, prints a default prompt.
        retry_prompt: If True, prompt says "Try again" to indicate a retry.

    Returns:
        Transcript string (empty if nothing captured).
    """
    name = display_name if display_name is not None else player_key
    prompt = prompt_fn or _default_prompt
    if retry_prompt:
        if prompt_fn is None:
            print(f"\n{name}, that wasn't allowed. Try again — what do you want to do? (speak now)")
        else:
            prompt(name)
    else:
        prompt(name)
    transcript = await listen_until_end_of_turn()
    return transcript or ""


def collect_single_player_action(
    player_key: str,
    display_name: str | None = None,
    *,
    prompt_fn: Callable[[str], None] | None = None,
    retry_prompt: bool = False,
) -> str:
    """
    Synchronous: prompt one player and return their spoken action.
    See collect_single_player_action_async for details.
    """
    return asyncio.run(
        collect_single_player_action_async(
            player_key, display_name, prompt_fn=prompt_fn, retry_prompt=retry_prompt
        )
    )
