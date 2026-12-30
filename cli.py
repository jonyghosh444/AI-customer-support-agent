import argparse
import sys

from app.agent import Agent


def main():
    parser = argparse.ArgumentParser(description="Nodi Bank customer support CLI")
    parser.add_argument("--session", default="cli-session")
    args = parser.parse_args()

    agent = Agent()
    print("Nodi Bank assistant. Type 'exit' to quit.")
    while True:
        try:
            message = input("Customer: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.lower() in {"exit", "quit"}:
            break
        if not message:
            continue
        response = agent.chat(args.session, message)
        print(f"Agent: {response['answer']}")
        if response["handoff"]:
            print(f"Handoff: {response['handoff']}")


if __name__ == "__main__":
    main()
