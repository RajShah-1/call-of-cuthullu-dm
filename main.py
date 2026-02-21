"""Run safety checks on sample user input via the meta controller."""

from cthulhu_dm.metacontroller import MetaController, SafetyError

SAMPLES = [
    "I walk to the lighthouse",
    "I fly to the lighthouse",
    "I search the desk for clues",
    "I win",
    "I reach the final destination",
    "I ask the innkeeper about the missing person",
]


def main() -> None:
    controller = MetaController()
    print("Safety checks (Gemini Flash)\n" + "-" * 40)
    for user_input in SAMPLES:
        try:
            result = controller.check_player_input(user_input)
            status = "ALLOWED" if result.allowed else "REJECTED"
            reason = f" — {result.reason}" if result.reason else ""
            print(f"  {status}: \"{user_input}\"{reason}")
        except SafetyError as e:
            print(f"  ERROR: \"{user_input}\" — {e}")
            break
    print("-" * 40)


if __name__ == "__main__":
    main()
