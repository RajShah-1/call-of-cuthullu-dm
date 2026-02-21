"""Run safety checks on sample user input via the meta controller."""

from cthulhu_dm.metacontroller import MetaController, SafetyError

SAMPLES = [
    "I walk to the lighthouse",
    "I fly to the lighthouse",
    "I reach the final destination",
    "I will swim and reach the lighthouse",
]


def main() -> None:
    controller = MetaController()
    print("Safety checks (OpenRouter Trinity)\n" + "-" * 40)
    for user_input in SAMPLES:
        try:
            result = controller.check_player_input(user_input)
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
