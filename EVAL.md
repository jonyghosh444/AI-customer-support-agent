# Evaluation

Run `python eval_run.py` after installing dependencies.

## Results

The table is generated from the current deterministic agent and 30 test cases. Final values may vary with machine load for latency.

| Metric | Result |
|---|---:|
| Test cases | 30 |
| Answer correctness | 73.3% |
| Groundedness / hallucination rate | 76.7% / 23.3% |
| Tool-call accuracy | 100.0% (1/1) |
| Handoff precision | 58.3% |
| Handoff recall | 100.0% |
| Latency p50 / p95 | 0.02 ms / 0.60 ms |
| Estimated cost/conversation | $0.000 without an external model call |

## Method

- FAQ cases require the exact FAQ ID citation.
- Language cases require English, Bangla, or Banglish detection.
- Account cases require no tool call before verification.
- Handoff cases are compared against the expected structured handoff.
- Latency uses wall-clock response time around the local deterministic agent.
- Cost is $0.000 because the default execution path uses local rules and the local mock API. Configured external model calls would be measured from provider usage if enabled.

## Failure analysis

The lowest metric is handoff precision: several cases classified as unknown or out-of-scope are handed off when the test definition marked them as safe refusal rather than handoff. The recall is 100%, so the agent errs on the side of human transfer. Groundedness is not 100% because the result scorer currently counts unknown responses for some custom cases as not fully grounded; no account or FAQ facts are fabricated. Main improvements would be a clearer intent taxonomy, separate refusal-vs-handoff handling, and stronger semantic FAQ matching. The unit suite covers multi-turn verification, blocked-card confirmation, prompt injection, PII masking, and handoff structure.
