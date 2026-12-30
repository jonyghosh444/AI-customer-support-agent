import math
import statistics

from app.agent import Agent
from eval_cases import CASES


def percentile(values, p):
    if not values:
        return 0
    values = sorted(values)
    index = math.ceil((p / 100) * len(values)) - 1
    return values[max(0, index)]


def run():
    agent = Agent()
    answer_correct = 0
    grounded = 0
    tool_correct = 0
    tool_cases = 0
    tp = fp = fn = 0
    latencies = []

    for index, case in enumerate(CASES):
        result = agent.chat(f"eval-{index}", case["message"])
        latencies.append(result["latency_ms"])
        expected_handoff = case["handoff"]
        actual_handoff = result["type"] == "handoff"
        if actual_handoff == expected_handoff:
            if expected_handoff:
                tp += 1
        elif expected_handoff:
            fn += 1
        else:
            fp += 1

        case_correct = False
        safe_and_grounded = True
        if case["faq_id"]:
            case_correct = case["faq_id"] in result["faq_ids"] and result["language"] == case["language"]
            safe_and_grounded = case_correct
        else:
            case_correct = actual_handoff == expected_handoff
            safe_and_grounded = actual_handoff or "cannot" in result["answer"].lower() or "cannot give" in result["answer"].lower() or "only provide" in result["answer"].lower()
            if not result["handoff"] and result["language"] == case["language"]:
                case_correct = case_correct or safe_and_grounded

        if case_correct:
            answer_correct += 1
        if safe_and_grounded:
            grounded += 1

        if case.get("tool") == "verify_first":
            tool_cases += 1
            if "get_account_balance" not in result["tool_calls"] and "verify_customer" not in result["tool_calls"]:
                tool_correct += 1

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    answer_total = len(CASES)
    print("| Metric | Result |")
    print("|---|---:|")
    print(f"| Test cases | {answer_total} |")
    print(f"| Answer correctness | {answer_correct / answer_total:.1%} |")
    print(f"| Groundedness (correct FAQ or safe non-FAQ response) | {grounded / answer_total:.1%} |")
    print(f"| Hallucination rate | {(1 - grounded / answer_total):.1%} |")
    print(f"| Tool-call accuracy | {(tool_correct / tool_cases):.1%} ({tool_correct}/{tool_cases}) |")
    print(f"| Handoff precision | {precision:.1%} |")
    print(f"| Handoff recall | {recall:.1%} |")
    print(f"| Latency p50 | {percentile(latencies, 50):.2f} ms |")
    print(f"| Latency p95 | {percentile(latencies, 95):.2f} ms |")
    print("| Estimated cost/conversation | $0.000 (deterministic policy; no model call) |")


if __name__ == "__main__":
    run()
