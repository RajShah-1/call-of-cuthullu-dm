import json
import yaml
from pathlib import Path
from google import genai
from google.genai import types


def load_api_key(yaml_path: str) -> str:
    """Load Gemini API key from YAML file."""
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    return config['gemini_api_key']


def create_state_action_graph(pdf_path: str, yaml_config: str, output_json: str) -> None:
    """
    Call Gemini with PDF and generate state-action graph.
    """
    api_key = load_api_key(yaml_config)
    client = genai.Client(api_key=api_key)

    prompt = """You are an expert narrative systems analyst.

1. Analyze the full script of The Lightless Beacon, a Call of Cthulhu scenario.

2. Construct a complete state action directed graph representing all meaningful narrative progressions, branching possibilities, and resolution paths described in the script.

3. Extract world states and the player actions that transition between them. The result must be suitable for deterministic game engine implementation.

State Node Requirements

4. Each node represents a distinct, stable world configuration after player actions resolve.

5. Each node must include the following fields:

5.1 id
Unique, short, machine readable identifier in snake_case.

5.2 world_state
Concise description of the overall situation.
Must include changes in NPC status such as alive, hostile, dead, missing.
Must include environmental conditions such as storm, darkness, fire, destroyed structures.
Must include active threats.
Must include major plot progression markers.

5.3 player_location
Exact location within the scenario such as dock, beacon tower, shipwreck, basement, cliffside.

5.4 available_clues
List of important discoverable clues available in this state.
Only include clues explicitly supported by the script.

5.5 possible_events
Events that may trigger while in this state such as combat encounter, ambush, sanity event, discovery, environmental hazard. 
These possible_events should have their own nodes generated  have the same id(state_id as the possible_events) and the corresponding edges

5.6 is_terminal
Boolean indicating whether this is a valid ending state.
Multiple terminal states are expected.

Edge Requirements

6. Each edge represents a meaningful player decision or action that transitions from one stable state to another.

7. Each edge must include the following fields:

7.1 source
Node id of the origin state.

7.2 target
Node id of the resulting state.

7.3 action
Clear description of the player action or condition that causes the transition.
This may include skill check outcomes such as successful Spot Hidden, combat resolution, fleeing, environmental interaction, or NPC dialogue choice.
If a dice roll outcome materially changes the state, represent separate edges for success and failure.

7.4 conditions
Optional. Preconditions required such as possessing a specific clue, NPC alive, nightfall.

7.5 probabilistic
Optional boolean. True if the transition depends on dice outcome or randomness.

Modeling Constraints

8. Capture all major branching paths described in the script.

9. Include alternate investigation orders.

10. Include combat versus avoidance paths.

11. Include failure states.

12. Include all distinct endings.

13. Do not invent new narrative content.

14. Do not merge states that meaningfully differ in threat level, NPC condition, clue possession, or location.

15. Avoid redundant nodes.

16. The graph must be logically consistent and acyclic unless the script explicitly allows return transitions.

Output Requirements

17. Return only a valid JSON object.

18. The JSON must have the following exact structure:

{
"nodes": [
{
"id": "state_id",
"world_state": "description",
"player_location": "location_name",
"available_clues": ["clue_1", "clue_2"],
"possible_events": ["event_1", "event_2"], 
"is_terminal": false
}
],
"edges": [
{
"source": "state_id",
"target": "next_state_id",
"action": "player_action_description",
"conditions": "optional_preconditions",
"probabilistic": true
}
]
}

19. Do not include explanations or commentary.

20. If uncertainty exists in the script, explicitly model alternative transitions rather than collapsing ambiguity.

21. Output only the graph JSON."""

    # Read PDF as raw bytes (NO base64 needed)
    pdf_bytes = Path(pdf_path).read_bytes()

    response = client.models.generate_content(
        model='gemini-3-flash-preview',
        config=types.GenerateContentConfig(
            response_mime_type='application/json',
        ),
        contents=[
            types.Part.from_bytes(
                data=pdf_bytes,
                mime_type="application/pdf",
            ),
            # Add a hint in the prompt to be safe
            prompt + "\nOutput in raw JSON format.",
        ],
    )

    # Now response.text is GUARANTEED to be valid JSON string without backticks
    graph_data = json.loads(response.text)

    with open(output_json, 'w') as f:
        json.dump(graph_data, f, indent=2)

    print(f"State-action graph saved to {output_json}")


if __name__ == "__main__":
    create_state_action_graph(
        pdf_path="input.pdf",
        yaml_config="config.yaml",
        output_json="state_action_graph.json"
    )
