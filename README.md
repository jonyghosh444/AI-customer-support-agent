# Nodi Bank AI Customer Support Agent

Mid-Level take-home implementation for XYZ/Nodi Bank's web chat and WhatsApp-style agent.

## Setup and run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Optional model fallback credentials belong in `.env`. Copy `.env.example` to `.env` and set primary/secondary OpenAI-compatible API values.

## CLI

```bash
python cli.py
```

## Test and evaluate

```bash
pytest -q
python eval_run.py
```

## API

- `POST /chat` with `{"session_id":"customer-1","message":"What is the annual fee for a debit card?"}`
- `GET /health`
- `POST /fallback-demo` exercises the primary-to-secondary fallback path in the provider.

## Architecture

The agent has five small layers:

1. `faq.py` contains the approved knowledge base.
2. `core_banking.py` provides local banking functions and mock accounts.
3. `agent.py` handles language detection, intent routing, verification state, and handoff objects.
4. `provider.py` implements primary/secondary OpenAI-compatible model fallback.
5. FastAPI and the CLI expose the agent. Structured logging masks account, phone, and OTP values.

Deterministic FAQ and guardrail routing is preferred over unconstrained generation. This prevents hallucinated rates and policies. The optional model provider is isolated for ambiguous expansion and only runs if configured; it is not used to invent account or policy data.

## Key decisions and trade-offs

- FAQ answers are returned only by ID-matched rules and cited in `[Fxx]` form.
- Verification carries over by session; account-specific calls require a prior successful verification.
- Card blocking requires a second explicit confirmation.
- Human handoff is a structured response with reason, language, and summary.
- The fallback provider attempts the primary model, then the secondary model on failure or timeout.
- No PII or API key is committed. Logs mask account numbers, phones, and OTPs.
- The mock uses the fixed OTP `482916` and in-memory session state. It is not suitable for production auth.

## Evaluation

See `EVAL.md`. The script reports 30 seeded plus custom cases, handoff precision/recall, groundedness, tool-call accuracy, latency percentiles, and cost estimates.

## Known limitations

- Session state is in-memory and not shared across multiple application workers.
- FAQ intent matching is rule-based rather than semantic retrieval.
- Bangla and Banglish translations cover common cases but are not comprehensive.
- OTP verification is intentionally only a mock and must be replaced with a real secure challenge.
- The model fallback is demonstrated through configuration/provider code and `/fallback-demo`; production should add retries, jitter, circuit breaking, and tracing.

## AI coding assistant usage

GitHub Copilot-assisted with project scaffolding, test creation, and documentation. Every implementation and test was reviewed and can be modified without the assistant.
