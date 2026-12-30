# Evaluation

Run `python eval_run.py` after installing dependencies. The results below were recorded on 2026-12-30 with Gemini API keys disabled, so this is a local deterministic evaluation, not a live-model evaluation.

## Results

The evaluation always runs 30 test cases. Without configured API keys, it uses local deterministic handling. With keys configured, FAQ wording and unmatched-message classification may call Gemini. Latency and answer quality can vary in live mode.

| Metric | Result |
|---|---:|
| Test cases | 30 |
| Answer correctness | 76.7% (23/30) |
| Groundedness proxy | 80.0% |
| Ungrounded/incorrect-response proxy | 20.0% |
| Tool-call accuracy | 100.0% (1/1) |
| Handoff precision | 63.6% |
| Handoff recall | 100.0% |
| Latency p50 / p95 | 0.04 ms / 1.16 ms |
| Gemini API attempts | 0 |
| Cost estimate | $0.000 (offline deterministic mode) |

## Method

- FAQ cases require the expected FAQ ID and expected language.
- Non-FAQ cases use their expected handoff behavior and language, with a limited safe-response check.
- Account cases require no tool call before verification.
- Handoff precision and recall compare actual handoffs with the expected handoff labels.
- Latency is local agent wall-clock time; it does not include network or model latency.
- The groundedness and ungrounded-response figures are rubric proxies, not an independent factuality or hallucination assessment. The cost estimate is zero only because this recorded run made no Gemini API attempts. For live calls, the script does not estimate cost; check current account usage and billing.

## Failure analysis

Seven cases missed the evaluation rubric:

- Two Banglish FAQ queries (F05 and F13) returned the expected FAQ but were labeled English instead of Banglish.
- Two expected FAQ answers (F07 branch schedule and F15 complaints) were handed off instead.
- The F02 savings-interest query was routed to account verification rather than answered from the public FAQ.
- Tax-avoidance advice and an account-ownership query were handed off, while this dataset expects no handoff. Those expectations should be reviewed against the intended refusal/handoff policy.

The handoff precision reflects four false-positive handoffs; recall was 100% on this small test set. This run does not measure Gemini classification or answer quality. The test suite separately checks grounded prompt construction, model fallback on timeout, multi-turn verification, blocked-card confirmation, prompt injection, PII masking, and handoff structure.
