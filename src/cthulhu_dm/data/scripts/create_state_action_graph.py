import json
import yaml
from pathlib import Path
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
import PyPDF2

from cthulhu_dm.llm import get_openrouter_settings


def load_api_key(yaml_path: str) -> str:
    """Load OpenRouter API key from YAML file."""
    with open(yaml_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f) or {}
    key = config.get('OPENROUTER_API_KEY') or config.get('openrouter_api_key')
    if not key:
        raise ValueError("Missing OPENROUTER_API_KEY (or openrouter_api_key) in config.yaml")
    return str(key)


def _load_rulebook_text(path: str) -> str:
    source_path = Path(path)
    if source_path.suffix.lower() == ".pdf":
        text = []
        with open(source_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    text.append(page_text)
        return "\n\n".join(text)
    return source_path.read_text(encoding='utf-8')


def create_state_action_graph(pdf_path: str, yaml_config: str, output_json: str) -> None:
    """
    Call OpenRouter and generate state-action graph.
    """
    settings = get_openrouter_settings(yaml_config)
    api_key = load_api_key(yaml_config)
    llm = ChatOpenAI(
        api_key=api_key,
        base_url=settings.base_url,
        model=settings.model,
        temperature=0.2,
        max_tokens=2500,
    )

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

    rulebook_text = _load_rulebook_text(pdf_path)
    response = llm.invoke(
        [
            SystemMessage(content="Return valid JSON only. Do not wrap output in markdown fences."),
            HumanMessage(content=prompt + "\n\nRULEBOOK SCRIPT:\n" + rulebook_text + "\n\nOutput in raw JSON format."),
        ]
    )
    response_text = response.content if isinstance(response.content, str) else str(response.content)
    cleaned_response = response_text.strip()
    if cleaned_response.startswith("```"):
        cleaned_response = cleaned_response.removeprefix("```json").removeprefix("```").strip()
        if cleaned_response.endswith("```"):
            cleaned_response = cleaned_response[:-3].strip()

    graph_data = json.loads(cleaned_response)

    with open(output_json, 'w') as f:
        json.dump(graph_data, f, indent=2)

    print(f"State-action graph saved to {output_json}")


if __name__ == "__main__":
    create_state_action_graph(
        pdf_path="input.pdf",
        yaml_config="config.yaml",
        output_json="state_action_graph.json"
    )
