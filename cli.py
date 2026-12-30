import argparse

from dotenv import load_dotenv

from app.agent import Agent


def print_model_status(response: dict) -> None:
    if response.get("model_used"):
        route = "secondary fallback" if response.get("fallback_used") else "primary"
        print(f"LLM: Gemini {route} model used ({response['model_used']}).")
    elif response.get("model_error"):
        attempts = response.get("model_attempts", 0)
        if response.get("type") == "handoff":
            print(f"LLM: Gemini unavailable after {attempts} attempt(s); handed off safely.")
        elif response.get("faq_ids"):
            print(f"LLM: Gemini unavailable after {attempts} attempt(s); used local FAQ fallback.")
        else:
            print(f"LLM: Gemini unavailable after {attempts} attempt(s); used local safe response.")
    else:
        print("LLM: not used; handled by local rules.")


def main():
    load_dotenv()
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
        print_model_status(response)
        if response["handoff"]:
            print(f"Handoff: {response['handoff']}")


if __name__ == "__main__":
    main()
