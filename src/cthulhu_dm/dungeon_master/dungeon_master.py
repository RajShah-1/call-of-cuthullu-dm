"""
LLM-based Dungeon Master using Gemini AI.
Generates scenarios for players based on game state and full rulebook context.
"""
import json
import time
import yaml
import unicodedata
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional
from pathlib import Path
from google import genai
from google.genai import types
import PyPDF2

_CACHE_REF_FILENAME = "cache_ref.txt"


class DungeonMaster:
    """
    LLM-based Dungeon Master that generates scenarios for players.
    Uses full rulebook context passed directly to the model.
    """
    
    def __init__(self, config_path: str = "src/config.yaml", pdf_path: str = "Input.txt"):
        """
        Initialize Dungeon Master.
        
        Args:
            config_path: Path to config.yaml containing Gemini API key
            pdf_path: Path to input.pdf rulebook
        """
        self.config_path = config_path
        self.pdf_path = pdf_path
        self.api_key = self._load_api_key()
        self.client = genai.Client(api_key=self.api_key)
        self.model_name = "gemini-3-flash-preview"#gemini-3-flash"  # or "gemini-2.5-flash" for faster responses
        self.rulebook_content = self._extract_rulebook_text()
        self._rulebook_cache = None
        self._cache_expiry = 0.0
        self._init_rulebook_cache()
    
    def _load_api_key(self) -> str:
        """Load Gemini API key from YAML file."""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config['gemini_api_key']

    def _extract_rulebook_text(self) -> str:
        """Extract full rulebook text from Input.txt (preferred) or PDF fallback."""
        source_path = Path(self.pdf_path)
        if not source_path.exists():
            return ""

        try:
            if source_path.suffix.lower() == ".txt":
                return source_path.read_text(encoding="utf-8")

            text = ""
            with open(source_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages, 1):
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        text += f"\n--- PAGE {page_num} ---\n{page_text}\n"
            return text
        except Exception:
            return ""

    def _cache_ref_path(self) -> Path:
        """Path to persisted cache reference file (survives restarts)."""
        return Path(__file__).resolve().parent / _CACHE_REF_FILENAME

    def _init_rulebook_cache(self) -> None:
        """Upload rulebook to Gemini context cache once; reuse handle from file if still valid."""
        if not self.rulebook_content or not self.rulebook_content.strip():
            return
        cache_ref = self._cache_ref_path()
        try:
            # Try to reuse cached content from previous run
            if cache_ref.exists():
                name = cache_ref.read_text(encoding="utf-8").strip()
                if name:
                    try:
                        cache = self.client.caches.get(name=name)
                        if not cache.expire_time or cache.model != self.model_name:
                            raise ValueError("cache expired or wrong model")
                        exp = (
                            cache.expire_time
                            if cache.expire_time.tzinfo
                            else cache.expire_time.replace(tzinfo=timezone.utc)
                        )
                        if exp <= datetime.now(timezone.utc):
                            raise ValueError("cache already expired")
                        self._rulebook_cache = cache
                        self._cache_expiry = (exp - timedelta(minutes=10)).timestamp()
                        print(f"Rulebook cache reused: {cache.name}")
                        return
                    except Exception:
                        pass
            # Create new cache and persist name
            cache = self.client.caches.create(
                model=self.model_name,
                config=types.CreateCachedContentConfig(
                    contents=[
                        types.Content(
                            role="user",
                            parts=[
                                types.Part(
                                    text=(
                                        "COMPLETE RULEBOOK CONTEXT:\n"
                                        + self.rulebook_content
                                        + "\n\nUse this rulebook to inform all scenario generation."
                                    )
                                )
                            ],
                        )
                    ],
                    ttl="36000s",  # 10 hours
                    display_name="rulebook",
                ),
            )
            self._rulebook_cache = cache
            self._cache_expiry = time.time() + 35400  # refresh ~10 min before 10h TTL
            try:
                cache_ref.write_text(cache.name, encoding="utf-8")
            except Exception:
                pass
            print(f"Rulebook cached: {cache.name}")
        except Exception as e:
            print(f"Context caching unavailable, falling back to inline: {e}")
            self._rulebook_cache = None

    def _ensure_cache_valid(self) -> None:
        """Refresh cache if it is about to expire."""
        if self._rulebook_cache and time.time() > self._cache_expiry:
            self._init_rulebook_cache()

    def _build_prompt(self, game_data: Dict) -> str:
        """
        Build the prompt for the LLM based on game data.
        
        Args:
            game_data: Dictionary containing player and game-level information
            
        Returns:
            Formatted prompt string
        """
        players = game_data.get('players', [])
        current_state = game_data.get('current_state', {})
        game_info = game_data.get('game_info', {})
        
        prompt = """You are an expert Dungeon Master for a Call of Cthulhu investigative horror game.

Your role is to generate compelling, narratively consistent scenarios that move the game forward for each character based on their current situation, the game state, and the rules of the game.

GAME CONTEXT:
"""
    # Functions available to the runtime (for informational purposes).
    # The environment exposes the following character-state helper functions:
    # - set_hit_points(player_name: str, new_hp: int): set the investigator's hit points.
    # - set_sanity(player_name: str, new_sanity: int): set the investigator's sanity value.
    # When you recommend HP or sanity changes in your scenarios, include the fields
    # described in OUTPUT FORMAT below (do NOT attempt to invoke code; return the
    # hp/sanity changes as structured JSON fields so the environment can apply them).

        
        # Add game-level information
        if game_info:
            prompt += f"- Current Tension Level: {game_info.get('current_tension', 'Unknown')}\n"
            prompt += f"- Current Mood: {game_info.get('current_mood', 'Unknown')}\n"
            # if game_info.get("tension_directive"):
            #     prompt += f"- Tension directive (follow this beat): {game_info['tension_directive']}\n"
            prompt += f"- Current Game Graph State: {json.dumps(game_info.get('current_game_graph', {}), indent=2)}\n\n"
        
        # Add current state information
        if current_state:
            prompt += f"CURRENT STATE:\n"
            prompt += f"- Location in State-Action Graph: {current_state.get('location', 'Unknown')}\n"
            prompt += f"- World State: {current_state.get('world_state', 'Unknown')}\n"
            prompt += f"- Player Location: {current_state.get('player_location', 'Unknown')}\n"
            prompt += f"- Available Clues: {', '.join(current_state.get('available_clues', []))}\n"
            prompt += f"- Possible Next Events: {', '.join(current_state.get('possible_next_events', []))}\n"
            prompt += f"- Possible Next States: {json.dumps(current_state.get('next_states', []), indent=2)}\n\n"
        
        # Add player information
        prompt += "PLAYER CHARACTERS:\n"
        for i, player in enumerate(players, 1):
            prompt += f"\nPlayer {i} - {player.get('name', 'Unknown')}:\n"
            prompt += f"- Occupation: {player.get('occupation', 'Unknown')}\n"
            prompt += f"- Current Status: HP={player.get('hit_points', '?')}, Sanity={player.get('sanity', '?')}, Luck={player.get('luck', '?')}\n"
            
            # Add recent roll information
            if player.get('roll_information'):
                prompt += f"- Recent Rolls: {json.dumps(player.get('roll_information', {}), indent=2)}\n"
            
            # Add current action (safety-checked) the player wants to do
            if player.get('current_action'):
                prompt += f"- Current Action (what they want to do): {player.get('current_action')}\n"
            
            # Add suggested next states for this player
            if player.get('suggested_next_state'):
                next_states = player.get('suggested_next_state', [])
                if next_states:
                    prompt += f"- Suggested Next States: {json.dumps(next_states, indent=2)}\n"
            
            # Add character details
            if player.get('characteristics'):
                prompt += f"- Key Characteristics: {json.dumps(player.get('characteristics', {}), indent=2)}\n"
            
            if player.get('skills'):
                prompt += f"- Relevant Skills: {json.dumps(player.get('skills', {}), indent=2)}\n"
            
            if player.get('backstory'):
                prompt += f"- Backstory: {player.get('backstory', '')[:200]}...\n"
        
        # Include previous game states (last 5) for model context if provided
        prev_states = game_data.get("previous_game_states") if isinstance(game_data, dict) else None
        if prev_states:
            try:
                prompt += "\nPREVIOUS GAME NODES (last 5):\n"

                def _truncate_node(n: dict) -> dict:
                    nd = {
                        "node_id": n.get("node_id"),
                        "turn_number": n.get("turn_number"),
                        "players": [],
                    }
                    # Include each player's minimal info and their per-player node id
                    player_nodes = {}
                    player_suggested_states = {}
                    for p in n.get("players", []):
                        pd = {
                            "name": p.get("name"),
                            "occupation": p.get("occupation"),
                            "hit_points": p.get("hit_points"),
                            "sanity": p.get("sanity"),
                            "current_action": p.get("current_action"),
                        }
                        nd["players"].append(pd)
                        # capture the per-player state-action graph node
                        player_nodes[p.get("name")] = p.get("state_action_graph_node") or p.get("player_location")
                        # capture per-player suggested next states (possible transitions from their location)
                        if p.get("suggested_next_state"):
                            player_suggested_states[p.get("name")] = p.get("suggested_next_state")
                    if player_nodes:
                        nd["player_nodes"] = player_nodes
                    if player_suggested_states:
                        nd["player_suggested_next_states"] = player_suggested_states
                    
                    # Extract per-player narratives from node-level dm_narratives dict (not from player dict)
                    node_narratives = n.get("dm_narratives", {})
                    if node_narratives:
                        truncated_narratives = {}
                        for pname, narrative in node_narratives.items():
                            if narrative:
                                truncated_narratives[pname] = (
                                    narrative[:300] + "..."
                                    if len(narrative) > 300
                                    else narrative
                                )
                        if truncated_narratives:
                            nd["player_narratives"] = truncated_narratives
                    
                    # Also include node-level dm_narrative if present
                    dm = n.get("dm_narrative", "")
                    if dm:
                        nd["dm_narrative"] = (dm[:500] + "...") if len(dm) > 500 else dm
                    return nd

                safe_prev = [_truncate_node(n) for n in prev_states]
                prompt += json.dumps(safe_prev, indent=2)
                prompt += "\n\n"
            except Exception:
                # If anything goes wrong, skip adding previous states rather than breaking prompt construction
                pass

        prompt += """
\nTASK:
Generate a next scenario/narrative for EACH player character that:
1. Incorporates the player's current action (if provided) into the narrative outcome, if two charaters are interacting with each other ensure they have the same narrative outcome. For example, if Player A is trying to help Player B escape a threat, the narrative for both players should reflect this interaction and its consequences.
2. Moves the game forward narratively (AIL FORWARD: If a player fails a roll, DO NOT stall the game with 'nothing happens'. A failure means they succeed but with a terrible consequence, or the failure itself introduces a new threat, forces them to flee, or violently pushes them into a new state.)
3. Is consistent with the current game state and state-action graph
4. Respects the possible next events and next states from the graph
5. Takes into account recent dice rolls and their outcomes
6. Maintains appropriate tension and mood for the game
7. Provides opportunities for investigation, roleplay, and meaningful choices
8. BREAK STAGNATION: The world is alive and dangerous. If players are repeating actions, over-investigating trivial details, or unsure what to do, you MUST introduce a forcing event (an IDEA role (uses int), an NPC enters, a noise is heard, a cultist attacks, a structural collapse occurs) that propels them toward one of the 'Possible Next States'
8. Is valid according to the game rulebook
9. If the game is going to end based on the current state and player conditions, generate an appropriate ending scenario that provides closure to the story.
10. If the game is being too easy or too hard based on the current tension, past few rolls and player conditions, adjust the difficulty of the next scenario accordingly (e.g., introduce a new threat if tension is low, or provide a helpful clue if tension is high).
11. Select appropriate ambient music for the next state. Choose ONLY from these options: "ship_wreck_and_arrival.mp3", "inside_lighthouse_they_find_blood.mp3", "younglings_fight_flight.mp3", "contemplative_ending.mp3", or "none". Keep the current music playing unless a major scene or mood change requires a new track or silence.
12. Select an appropriate visual handout or image to display to the players based on the current scene and if they have done sufficient exploration. Choose ONLY from these options: "handout_1_newburyport_letter.png", "handout_2_cassidys_journal.png", "handout_3_turners_notebook.png", "map_beacon_island.png", "map_lighthouse_blueprints.png", "map_rockport_and_folly_point.png", "scene_study_creepy_painting.png", "art_youngling_creature.png", "scene_dead_hybrid_and_youngling.png", "art_lighthouse_shipwreck.png", or "none". Show "none" unless a specific map, letter, or monster is newly encountered.
13. Suggested actions should not contradict the current state and possible next events in the graph. For example, if the next possible events are "discovery", "sanity_check", and "encounter", you should not suggest an action like "search for hidden door" that doesn't align with those events.
14. while suggesting changes in sanity, be mindfull to only have a loss if the player is currently in a situation that would cause sanity loss according to the rules (e.g. witnessing a horrific scene (only 1 loss), encountering a monster(first time 1 loss), or experiencing a supernatural event(can roll)). Do not suggest sanity loss for mundane actions or situations that do not meet the criteria for sanity loss in the rulebook.
15. if the user looses a lot of sanity at once (e.g. witnessing a scene of extreme horror or encountering a powerful monster), you can suggest a specific description of its impact on the character's mental state and the ignore their next action.
- Any clues, NPCs, or environmental elements that become relevant based on the player's role, skills and rolls. Do not give any information about the game world that is not relevant to the player's role, skills and rolls.
- How this scenario connects to the state-action graph
- Dont be stuck in the first few nodes of the graph. If players are repeatedly in the same node or not progressing, introduce a forcing event that pushes them toward one of the next states.

OUTPUT FORMAT:
Return a JSON object with this structure:
{
    "start_combat_scenario": false,
    "combat_setup": {
        "enemy_type": "youngling",
        "enemy_count": 0,
        "reason": "short reason or empty"
    },
        "scenarios": [
        {
            "player_name": "Player Name",
            "narrative": "What happens next for this character...What SPECIFIC event, threat, or clue is introduced right now to force the player to take a meaningful new action? This is all the narrative you return for this character, so make it count. Be specific and descriptive. Do not say 'the player sees a clue' without describing what the clue is and where it is. If the player is in danger, describe the threat in detail. If the player has just made an important discovery, describe it vividly and explain how it changes their understanding of the world. This narrative should be directly tied to the player's current action and recent rolls to create a personalized experience that feels responsive to their choices and the dice outcomes. AWLAYS mention where they end up after this narrative (e.g. 'The player flees to the lighthouse basement, pursued by the cultist. or washes ashore after a failed roll')",
            "suggested_actions": ["action 1", "action 2", "action 3"],
            "suggested_next_node": "state_id or null",  # Recommended next node in state-action graph for this player based on narrative
            "relevant_clues": ["clue 1", "clue 2"],
            "relevant_npcs": ["NPC 1", "NPC 2"],
            "environmental_elements": ["element 1", "element 2"],
            "graph_connection": "How this connects to state-action graph",
            "tension_impact": "low/medium/high",
            "mood_shift": "description of mood change if any",
            "hp_change": 0,                     # integer: positive or negative delta to apply to HP
            "sanity_loss": false,               # boolean: whether sanity should be deducted
            "sanity_loss_amount": null          # integer or null: if provided, exact points to deduct; otherwise environment will roll d4 #only d4 if is is a big sanity loss event
        }
    ],
  "game_state_update": {
    "tension_change": "+1/-1/0",
    "mood_change": "description",
    "ambient_music": "filename.mp3 or none",
    "handout_image": "filename.png or none"
  }
}

IMPORTANT: Ensure all scenarios are valid according to the game rules and respect the constraints of the state-action graph. try to start a combat scenario if tension is high and players are in a dangerous situation according to the rules. If tension is low and players are stagnating, introduce a forcing event to push them toward the next nodes in the graph. Always tie the narrative directly to the player's current action and recent rolls to create a personalized and responsive experience. 
Launch a combat scenario with a youngling as soon as all players are on the island as an intro to the game, to set the tone and stakes right away. The combat scenario should be challenging but winnable, and should introduce players to the core mechanics of combat in a way that feels integrated into the story (e.g. being attacked by a youngling while exploring the beach). Always provide a vivid narrative that describes the scene, the threat, and how it connects to the state-action graph.
"""
        
        # If regeneration constraints are provided (from validator), include them
        regen = game_data.get("regenerate_constraints") if isinstance(game_data, dict) else None
        if regen:
            prompt += "\nREGENERATION CONSTRAINTS:\n"
            allowed = regen.get("allowed_nodes_within_2_hops")
            if allowed:
                prompt += f"- Only suggest transitions to these nodes (or closer): {allowed}\n"
            if regen.get("message"):
                prompt += f"- Note: {regen.get('message')}\n"
        
        return prompt
    
    def generate_scenarios(self, game_data: Dict) -> Dict:
        """
        Generate next scenarios for each player character.
        
        Args:
            game_data: Dictionary containing:
                - players: List of player character data
                - current_state: Current state in state-action graph
                - game_info: Game-level information (tension, mood, graph)
                
        Returns:
            Dictionary containing generated scenarios and validation results
        """
        self._ensure_cache_valid()

        base_prompt = self._build_prompt(game_data)
        unicode_instruction = "\n\nDo not use special Unicode characters like em dashes, en dashes, curly quotes, or ligatures. Use only standard ASCII characters."

        if self._rulebook_cache:
            print('Using cache for the rulebook')
            dynamic_prompt = base_prompt + unicode_instruction
            full_prompt_for_debug = dynamic_prompt
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    config=types.GenerateContentConfig(
                        response_mime_type='application/json',
                        temperature=0.7,
                        top_p=0.9,
                        cached_content=self._rulebook_cache.name,
                    ),
                    contents=[dynamic_prompt],
                )
            except Exception as e:
                print(f"Cache use failed, falling back to inline rulebook: {e}")
                self._rulebook_cache = None
                full_prompt_for_debug = (
                    f"{base_prompt}\n\nCOMPLETE RULEBOOK CONTEXT:\n"
                    f"{self.rulebook_content}\n\n"
                    "Please ensure your generated scenarios comply with this complete rulebook context."
                    + unicode_instruction
                )
                response = self.client.models.generate_content(
                    model=self.model_name,
                    config=types.GenerateContentConfig(
                        response_mime_type='application/json',
                        temperature=0.7,
                        top_p=0.9,
                    ),
                    contents=[full_prompt_for_debug],
                )
        else:
            print('Fallingback to full rulebook prompt')
            if self.rulebook_content:
                full_prompt_for_debug = (
                    f"{base_prompt}\n\nCOMPLETE RULEBOOK CONTEXT:\n"
                    f"{self.rulebook_content}\n\n"
                    "Please ensure your generated scenarios comply with this complete rulebook context."
                    + unicode_instruction
                )
            else:
                full_prompt_for_debug = base_prompt + unicode_instruction
            response = self.client.models.generate_content(
                model=self.model_name,
                config=types.GenerateContentConfig(
                    response_mime_type='application/json',
                    temperature=0.7,
                    top_p=0.9,
                ),
                contents=[full_prompt_for_debug],
            )

        # Save full prompt for debugging
        try:
            debug_dir = Path(__file__).resolve().parent / "debug_queries"
            debug_dir.mkdir(parents=True, exist_ok=True)
            prompt_path = debug_dir / "latest_dm_full_prompt.txt"
            prompt_path.write_text(full_prompt_for_debug, encoding="utf-8")
            
            # Parse response
            scenarios_data = json.loads(response.text)

            # Helper: decode escaped unicode sequences if present (e.g. "\\u2019")
            def _decode_escaped_unicode(s: str) -> str:
                if not isinstance(s, str):
                    return s
                if "\\u" not in s and "\\x" not in s:
                    return s
                try:
                    # Prefer unicode_escape decoding for common escape sequences
                    return s.encode("utf-8").decode("unicode_escape")
                except Exception:
                    try:
                        # Fallback: use JSON string parsing to interpret escapes
                        return json.loads('"' + s.replace('"', '\\"') + '"')
                    except Exception:
                        return s

            # Sanitize narrative text fields to remove control/special unicode characters
            def _sanitize_text(txt: str) -> str:
                if not isinstance(txt, str):
                    return txt
                # First decode any escaped unicode sequences like '\\u2019'
                decoded = _decode_escaped_unicode(txt)
                # Normalize and remove characters in Unicode 'Other' categories (Cc, Cf, Cs, Co, Cn)
                s = unicodedata.normalize("NFKC", decoded)
                text = s.replace('\u2014', '--').replace('\u2013', '-')
                text = text.replace('\u2019', "'").replace('\u201c', '"').replace('\u201d', '"')
                return "".join(ch for ch in text if not unicodedata.category(ch).startswith("C"))

            # Recursively process scenarios dict/list and sanitize string fields
            def _process_value(v):
                if isinstance(v, str):
                    return _sanitize_text(v)
                if isinstance(v, dict):
                    return {k: _process_value(val) for k, val in v.items()}
                if isinstance(v, list):
                    return [_process_value(x) for x in v]
                return v

            if isinstance(scenarios_data, dict):
                scenarios_data = _process_value(scenarios_data)
            return scenarios_data
            
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON response: {e}")
            print(f"Response text: {response.text[:500]}")
            return {
                "error": "Failed to parse LLM response",
                "raw_response": response.text[:500] if 'response' in locals() else "No response"
            }
        except Exception as e:
            print(f"Error generating scenarios: {e}")
            return {
                "error": str(e)
            }
    
    def process_game_turn(self, input_json: Dict) -> Dict:
        """
        Process a game turn with JSON input.
        
        Args:
            input_json: JSON containing player and game-level information
            
        Returns:
            Dictionary with generated scenarios for each character
        """
        return self.generate_scenarios(input_json)


def main():
    """Example usage of the Dungeon Master."""
    # Example game data structure
    example_game_data = {
        "players": [
            {
                "name": "Dr. Sarah Chen",
                "occupation": "Archaeologist",
                "hit_points": "12",
                "sanity": "45",
                "luck": "60",
                "characteristics": {
                    "STR": {"regular": "50"},
                    "DEX": {"regular": "60"},
                    "INT": {"regular": "80"}
                },
                "skills": {
                    "Library Use": {"regular": "70"},
                    "Archaeology": {"regular": "80"}
                },
                "roll_information": {
                    "last_roll": "Library Use",
                    "result": "success",
                    "value": "65"
                },
                "backstory": "Expert in ancient civilizations..."
            }
        ],
        "current_state": {
            "location": "investigation_library",
            "world_state": "Investigators are researching ancient texts in the library",
            "player_location": "Miskatonic University Library",
            "available_clues": ["Ancient Symbol", "Mysterious Text"],
            "possible_next_events": ["discovery", "sanity_check", "encounter"],
            "next_states": [
                {
                    "state_id": "discovery_state",
                    "action": "Successfully decipher text",
                    "conditions": "INT check success"
                }
            ]
        },
        "game_info": {
            "current_tension": "medium",
            "current_mood": "mysterious",
            "current_game_graph": {
                "current_node": "investigation_library",
                "visited_nodes": ["start", "arrival"]
            }
        }
    }
    
    # Initialize dungeon master
    dm = DungeonMaster(config_path="config.yaml", pdf_path="input.pdf")
    
    # Generate scenarios
    result = dm.process_game_turn(example_game_data)
    
    # Print results
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
