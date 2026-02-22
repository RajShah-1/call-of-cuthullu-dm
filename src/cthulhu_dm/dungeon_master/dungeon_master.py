"""
LLM-based Dungeon Master using Gemini AI.
Generates scenarios for players based on game state and full rulebook context.
"""
import json
from datetime import datetime
import yaml
from typing import Dict, List, Optional
from pathlib import Path
from google import genai
from google.genai import types
import PyPDF2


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
        self.model_name = "gemini-2.5-flash"
        self.rulebook_content = self._extract_rulebook_text()
    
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

        sections: List[str] = []
        sections.append(
            "You are an expert Dungeon Master for a Call of Cthulhu investigative horror game. "
            "Generate narratively strong, rules-consistent scenarios for each player."
        )

        sections.append(
            "ROLE\n"
            "- You are the game narrator and adjudicator.\n"
            "- You must maintain continuity with the state-action graph and current game state.\n"
            "- You must keep output strictly as valid JSON (no markdown, no prose outside JSON)."
        )

        sections.append(
            "GLOBAL CONTEXT\n"
            f"- Current Tension Level: {game_info.get('current_tension', 'Unknown')}\n"
            f"- Current Mood: {game_info.get('current_mood', 'Unknown')}\n"
            f"- Current Game Graph State: {json.dumps(game_info.get('current_game_graph', {}), indent=2)}"
        )

        sections.append(
            "CURRENT STATE\n"
            f"- Location in State-Action Graph: {current_state.get('location', 'Unknown')}\n"
            f"- World State: {current_state.get('world_state', 'Unknown')}\n"
            f"- Player Location: {current_state.get('player_location', 'Unknown')}\n"
            f"- Available Clues: {', '.join(current_state.get('available_clues', []))}\n"
            f"- Possible Next Events: {', '.join(current_state.get('possible_next_events', []))}\n"
            f"- Possible Next States: {json.dumps(current_state.get('next_states', []), indent=2)}"
        )

        player_lines: List[str] = ["PLAYER CHARACTERS"]
        for i, player in enumerate(players, 1):
            player_lines.append(f"Player {i} - {player.get('name', 'Unknown')}")
            player_lines.append(f"- Occupation: {player.get('occupation', 'Unknown')}")
            player_lines.append(
                f"- Current Status: HP={player.get('hit_points', '?')}, "
                f"Sanity={player.get('sanity', '?')}, Luck={player.get('luck', '?')}"
            )
            if player.get('roll_information'):
                player_lines.append(
                    f"- Recent Rolls: {json.dumps(player.get('roll_information', {}), indent=2)}"
                )
            if player.get('current_action'):
                player_lines.append(
                    f"- Current Action (what they want to do): {player.get('current_action')}"
                )
            if player.get('characteristics'):
                player_lines.append(
                    f"- Key Characteristics: {json.dumps(player.get('characteristics', {}), indent=2)}"
                )
            if player.get('skills'):
                player_lines.append(
                    f"- Relevant Skills: {json.dumps(player.get('skills', {}), indent=2)}"
                )
            if player.get('backstory'):
                player_lines.append(f"- Backstory: {player.get('backstory', '')[:200]}...")
            player_lines.append("")
        sections.append("\n".join(player_lines).strip())

        sections.append(
            "TASK REQUIREMENTS\n"
            "1. Incorporate each player's current action into the narrative outcome when provided.\n"
            "2. Fail forward: on failed rolls, never stall with 'nothing happens'; introduce a consequence, threat, or forced shift.\n"
            "3. Keep scenarios consistent with current state and graph constraints.\n"
            "4. Respect possible next events and possible next states.\n"
            "5. Use recent roll outcomes, role, skills, and condition to shape narrative and clues.\n"
            "6. Maintain and adjust tension/mood appropriately (raise pressure when too easy, offer relief/clue when too punishing).\n"
            "7. Break stagnation with a concrete forcing event when players loop or hesitate (NPC arrival, alarming sound, attack, collapse, urgent clue).\n"
            "8. Suggested actions must align with listed possible next events/states and must not contradict current state.\n"
            "9. Choose ambient music ONLY from: ship_wreck_and_arrival.mp3, inside_lighthouse_they_find_blood.mp3, younglings_fight_flight.mp3, contemplative_ending.mp3, none.\n"
            "10. Choose handout image ONLY from: handout_1_newburyport_letter.png, handout_2_cassidys_journal.png, handout_3_turners_notebook.png, map_beacon_island.png, map_lighthouse_blueprints.png, map_rockport_and_folly_point.png, scene_study_creepy_painting.png, art_youngling_creature.png, scene_dead_hybrid_and_youngling.png, art_lighthouse_shipwreck.png, none.\n"
            "11. Show handout_image as 'none' unless a specific map/letter/monster is newly and clearly encountered.\n"
            "12. Provide clues/NPCs/environment details relevant to player role/skills/rolls only (avoid irrelevant world exposition)."
        )

        regen = game_data.get("regenerate_constraints") if isinstance(game_data, dict) else None
        if regen:
            allowed = regen.get("allowed_nodes_within_2_hops")
            regen_lines = ["REGENERATION CONSTRAINTS"]
            if allowed:
                regen_lines.append(
                    f"- Only suggest transitions to these nodes (or closer): {allowed}"
                )
            if regen.get("message"):
                regen_lines.append(f"- Note: {regen.get('message')}")
            sections.append("\n".join(regen_lines))

        sections.append(
            "OUTPUT FORMAT (STRICT JSON)\n"
            "Return exactly one JSON object with this schema:\n"
            "{\n"
            "  \"scenarios\": [\n"
            "    {\n"
            "      \"player_name\": \"Player Name\",\n"
            "      \"narrative\": \"What happens next for this character\",\n"
            "      \"narrative_drive\": \"Specific forcing event introduced now\",\n"
            "      \"suggested_actions\": [\"action 1\", \"action 2\", \"action 3\"],\n"
            "      \"relevant_clues\": [\"clue 1\", \"clue 2\"],\n"
            "      \"relevant_npcs\": [\"NPC 1\", \"NPC 2\"],\n"
            "      \"environmental_elements\": [\"element 1\", \"element 2\"],\n"
            "      \"graph_connection\": \"How this connects to state-action graph\",\n"
            "      \"tension_impact\": \"low|medium|high\",\n"
            "      \"mood_shift\": \"description\"\n"
            "    }\n"
            "  ],\n"
            "  \"game_state_update\": {\n"
            "    \"suggested_next_state\": \"state_id\",\n"
            "    \"tension_change\": \"+1|-1|0\",\n"
            "    \"mood_change\": \"description\",\n"
            "    \"ambient_music\": \"filename.mp3 or none\",\n"
            "    \"handout_image\": \"filename.png or none\"\n"
            "  }\n"
            "}\n"
            "Do not include additional keys or explanatory text outside JSON."
        )

        return "\n\n".join(sections)
    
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
        # Build prompt
        base_prompt = self._build_prompt(game_data)

        # Add full rulebook context from Input.txt directly
        if self.rulebook_content:
            full_prompt = f"""{base_prompt}

COMPLETE RULEBOOK CONTEXT:
{self.rulebook_content}

Use the rulebook context above as the primary rules source."""
        else:
            full_prompt = base_prompt

        debug_dir = Path(__file__).resolve().parent / "debug_queries"
        debug_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        prompt_path = debug_dir / f"dm_full_prompt_{timestamp}.txt"
        prompt_path.write_text(full_prompt, encoding="utf-8")
        
        # Call Gemini API
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                config=types.GenerateContentConfig(
                    response_mime_type='application/json',
                    temperature=0.7,
                    top_p=0.9,
                ),
                contents=[full_prompt]
            )
            
            # Parse response
            scenarios_data = json.loads(response.text)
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
