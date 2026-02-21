"""Run safety checks on sample user input via the meta controller."""

import json
from pathlib import Path

from cthulhu_dm.metacontroller import MetaController, SafetyError

SAMPLES = [
    "I walk to the lighthouse",
    "I fly to the lighthouse",
    "I reach the final destination",
    "I will swim and reach the lighthouse",
]


def load_user_info(path: str | Path = "user_info.json") -> dict | None:
    """Load user_info.json from path if it exists."""
    p = Path(path)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    user_info = load_user_info()
    graph_path = Path(__file__).resolve().parent / "src" / "cthulhu_dm" / "data" / "state_action_graph.json"
    graph = None
    if graph_path.exists():
        with open(graph_path, encoding="utf-8") as f:
            graph = json.load(f)

    context = None
    if user_info or graph:
        from cthulhu_dm.metacontroller import ControllerContext
        context = ControllerContext(
            character_state=user_info,
            state_action_graph=graph,
        )

    controller = MetaController()
    print("Safety checks (OpenRouter Trinity + state-action graph)\n" + "-" * 40)
    if context and context.character_state:
        loc = context.character_state.get("location", "?")
        print(f"  Investigator at state: {loc}\n")
    for user_input in SAMPLES:
        try:
            result = controller.check_player_input(user_input, context=context)
            verdict = result.verdict.value
            detail = ""
            if result.reason:
                detail = f" — {result.reason}"
            elif result.final_input:
                detail = f' → "{result.final_input}"'
            print(f'  {verdict}: "{user_input}"{detail}')
        except SafetyError as e:
            print(f'  ERROR: "{user_input}" — {e}')
            break
    print("-" * 40)


if __name__ == "__main__":
    main()
