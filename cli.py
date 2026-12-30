import argparse
import os
import sys

from dotenv import load_dotenv

from app.agent import Agent


def _debug_enabled() -> bool:
    return os.getenv("CLI_DEBUG", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _model_status(response: dict) -> str:
    model_used = response.get("model_used")
    if model_used:
        if response.get("fallback_used"):
            return f"LLM: Gemini secondary fallback model used ({model_used})."
        return f"LLM: Gemini model used ({model_used})."
    if response.get("model_attempts", 0):
        return "LLM: model request attempted but unavailable; local fallback or handoff used."
    return "LLM: not used; handled by local rules."


def _print_model_status(response: dict, debug_enabled: bool) -> None:
    if debug_enabled:
        print(_model_status(response))


def main():
    load_dotenv()
    debug_enabled = _debug_enabled()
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
        streaming = sys.stdout.isatty()
        streamed = False

        def show_token(token: str) -> None:
            nonlocal streamed
            if not streamed:
                print("Agent: ", end="", flush=True)
                sys.stdout.write("\033[s")
                streamed = True
            print(token, end="", flush=True)

        def reset_stream() -> None:
            nonlocal streamed
            if streamed:
                sys.stdout.write("\033[u\033[J")
                sys.stdout.flush()
                streamed = False

        response = agent.chat(
            args.session,
            message,
            on_token=show_token if streaming else None,
            on_reset=reset_stream if streaming else None,
        )
        if streamed:
            print()
        else:
            print(f"Agent: {response['answer']}")
        _print_model_status(response, debug_enabled)
        if response["handoff"]:
            print(f"Handoff: {response['handoff']}")


if __name__ == "__main__":
    main()
