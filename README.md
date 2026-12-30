# Nodi Bank AI Customer Support Agent

Mid-Level take-home implementation for XYZ/Nodi Bank's web chat and WhatsApp-style agent.

## Setup and run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your Gemini API key to .env
uvicorn app.main:app --reload
```

Without a key, the agent uses local phrase rules and hands unrecognized requests to a human. With `GEMINI_API_KEY` set in `.env`, unmatched messages are sent to Gemini as a redacted intent-classification request. Latin-script messages without clear local English or Banglish signals also use that classifier to detect language; if a local FAQ rule matches, the app returns its canonical FAQ answer in the detected language. Gemini can classify the language and intent, select an FAQ ID, or flag out-of-scope or handoff cases. The app maps selected IDs to canonical FAQ text; Gemini never executes banking tools. `models/gemini-3.5-flash-lite` is primary and `models/gemini-3.1-flash-lite` is secondary. Model IDs may change or vary by account; check the model list available to your API key.

## CLI

```bash
python cli.py
```

For an interactive terminal, directly matched FAQ answer generation streams tokens as they arrive. If a model attempt fails after emitting text, the CLI clears that partial response and streams the fallback model instead. Requests that first need dynamic intent or language classification, local responses, non-interactive output, and the REST API remain non-streaming.

Set `CLI_DEBUG=true` in `.env` to print an `LLM:` status line after each CLI response. It reports whether a model was used, whether fallback was used, or whether the request was handled locally. The default is `false`; this setting only affects CLI diagnostics.

## Test and evaluate

```bash
pytest -q
python eval_run.py
```

## API

- `POST /chat` with `{"session_id":"customer-1","message":"What is the annual fee for a debit card?"}`
- `GET /health`
- `POST /fallback-demo` intentionally submits an invalid primary model name and verifies that the configured secondary Gemini model answers.

## Architecture

The agent is organized into these components:

1. `faq.py` contains the approved knowledge base.
2. `core_banking.py` provides local banking functions and mock accounts.
3. `intent_classifier.py` redacts common identifiers and asks Gemini to classify unmatched requests or detect language for uncertain Latin-script messages, using the approved FAQ.
4. `agent.py` validates the classification and routes FAQ, account, greeting, refusal, and handoff outcomes.
5. `provider.py` implements Gemini primary/secondary model fallback.
6. FastAPI and the CLI expose the agent. The CLI streams FAQ answers; structured API logging masks account, phone, and OTP values.

Account verification and banking tools stay local and deterministic. Clear FAQ matches can send only approved FAQ text to Gemini for wording. Unmatched messages and ambiguous Latin-script messages are sent to Gemini for intent/language classification after redaction of email addresses, phone-like numbers, long digit sequences, and common monetary amounts; a selected FAQ answer still comes from the local approved FAQ. Redaction cannot guarantee that all personal or confidential details are removed. Google's unpaid API terms allow submitted content to be used to improve services, so do not use this prototype with real customer data.

## Key decisions and trade-offs

- FAQ answers come from the approved entries and cite `[Fxx]`. For uncommon wording, Gemini may classify the intent and choose an FAQ ID; the application supplies the answer from that FAQ entry.
- Gemini can classify an account request, but the application verifies the customer before it calls any account tool. Gemini never receives account-tool results.
- Verification carries over by session; account-specific calls require a prior successful verification.
- Card blocking requires a second explicit confirmation.
- Human handoff is a structured response with reason, language, and summary.
- The provider attempts the primary Gemini model, then the secondary on timeout or provider/response failure. `pytest -q tests/test_provider.py` exercises fallback with a mocked primary timeout.
- The Gemini free tier has usage limits, and Google's unpaid-service terms allow submitted content to be used to improve services. Redaction is best-effort, not a guarantee of anonymity.
- No PII or API key is committed. Logs mask account numbers, phones, and OTPs.
- The mock uses the fixed OTP `482916` and in-memory session state. It is not suitable for production auth.

## Mid-Level requirements

- **Model fallback:** Gemini primary requests fall back to the configured secondary on provider errors or timeouts. `POST /fallback-demo` exercises the route; mocked timeout/fallback tests run without an API key.
- **Multi-turn memory:** verification and pending account actions are retained per `session_id` in process memory. State is lost on restart and is not shared between workers.
- **Structured logging and PII masking:** API logs use structured JSON records, with 10-digit account IDs, phone-like numbers, and six-digit codes masked. CLI model-status diagnostics are optional and controlled by `CLI_DEBUG`.

## Evaluation

See `EVAL.md`. The script reports 30 fixed cases, handoff precision/recall, groundedness proxies, tool-call accuracy, latency percentiles, Gemini API attempts, and whether a cost estimate applies.

## Known limitations

- Session state is in-memory and not shared across multiple application workers.
- The dynamic classifier depends on model availability; on failure, unmatched requests are handed off safely.
- Bangla and Banglish translations cover common cases but are not comprehensive.
- OTP verification is intentionally only a mock and must be replaced with a real secure challenge.
- The fallback demo requires a valid Gemini API key and makes one failed-model request followed by a secondary-model request. Automated fallback tests need no API key.

With more time, I would persist session state in a shared store, connect verification and account actions to a sandbox banking API, and expand multilingual evaluation with real user-reviewed examples. I would also run and report a separate Gemini-enabled evaluation, since the current recorded EVAL results are offline.

## AI coding assistant usage

GitHub Copilot-assisted with project scaffolding, test creation, and documentation. Every implementation and test was reviewed and can be modified without the assistant.
