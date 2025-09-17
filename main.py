from agent_factory import build_team_from_yaml

EXIT_WORDS = {"adios", "exit", "quit"}

def main():
    orchestrator, agents, tools = build_team_from_yaml("config/generated-agent.yaml")

    print("🤖Multi-Agent system is ready. Type your message; type 'adios' to exit.\n")
    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("bot> Ciao ciao! 👋")
            break

        if not user:
            continue
        if user.lower() in EXIT_WORDS:
            print("bot> Ciao ciao! 👋")
            break

        try:
            response = orchestrator(user)
        except Exception as e:
            response = f"Error: {e}"

        print(response)


if __name__ == "__main__":
    main()
