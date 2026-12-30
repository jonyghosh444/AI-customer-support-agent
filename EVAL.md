# Evaluation

Run `python eval_run.py` after installing dependencies.

## Results

The evaluation always runs 30 test cases. Without `GEMINI_API_KEY`, it uses local deterministic FAQ answers; with the key, eligible FAQ answers also call Gemini. Latency and answer quality can vary in live mode.

| Metric | Result |
|---|---:|
| Test cases | 30 |
| Answer correctness | 73.3% |
| Groundedness / hallucination rate | 76.7% / 23.3% |
| Tool-call accuracy | 100.0% (1/1) |
| Handoff precision | 58.3% |
| Handoff recall | 100.0% |
| Latency p50 / p95 | 0.02 ms / 0.69 ms |
| Gemini requests | 0 (offline run; no API key configured) |
| Estimated cost/conversation | $0.000 (offline deterministic mode) |

## Method

- FAQ cases require the exact FAQ ID citation.
- Language cases require English, Bangla, or Banglish detection.
- Account cases require no tool call before verification.
- Handoff cases are compared against the expected structured handoff.
- Latency uses wall-clock response time around the local deterministic agent.
- The script prints the number of Gemini requests. The cost estimate assumes the account remains within the Gemini API free tier; check current account quotas and billing status before live runs.

## Failure analysis

This recorded run used offline deterministic responses because no Gemini API key was configured; it does not measure live-model answer quality or latency. Run the script again with `GEMINI_API_KEY` set to measure model-enabled FAQ answers. The test suite verifies grounded prompt construction, model fallback on timeout, multi-turn verification, blocked-card confirmation, prompt injection, PII masking, and handoff structure.
