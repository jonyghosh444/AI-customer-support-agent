import json

import pytest

from app.agent import Agent
from app.intent_classifier import classify_message, redact_for_model


def test_redaction_removes_account_phone_otp_email_and_amount():
    message = (
        "Account 1234567890, OTP 482916, phone 01712345678, "
        "email me@example.com, balance BDT 45,250.75"
    )

    redacted = redact_for_model(message)

    for private_value in (
        "1234567890",
        "482916",
        "01712345678",
        "me@example.com",
        "45,250.75",
    ):
        assert private_value not in redacted


def test_classifier_requires_valid_intent_and_known_faq_id():
    class FakeProvider:
        def complete(self, messages):
            return json.dumps({
                "intent": "faq",
                "language": "Banglish",
                "faq_id": "F02",
            })

    decision = classify_message(FakeProvider(), "savings-er shud koto?", None)

    assert decision.intent == "faq"
    assert decision.faq_id == "F02"
    assert decision.language == "Banglish"


def test_classifier_rejects_unknown_faq_id():
    class FakeProvider:
        def complete(self, messages):
            return '{"intent":"faq","language":"English","faq_id":"F99"}'

    with pytest.raises(ValueError, match="invalid FAQ ID"):
        classify_message(FakeProvider(), "question", None)


def test_classifier_receives_only_redacted_customer_text():
    class FakeProvider:
        captured = None

        def complete(self, messages):
            self.captured = messages
            return '{"intent":"unsupported_bank","language":"English","faq_id":null}'

    provider = FakeProvider()
    classify_message(
        provider,
        "My account 1234567890 has BDT 45,250.75; call 01712345678, OTP 482916",
        None,
    )
    serialized = json.dumps(provider.captured)

    for private_value in ("1234567890", "45,250.75", "01712345678", "482916"):
        assert private_value not in serialized


def test_dynamic_faq_route_uses_canonical_grounded_answer(monkeypatch):
    agent = Agent()
    agent.provider.primary.api_key = "test-key"

    def fake_complete(messages):
        agent.provider.last_used_model = "models/gemini-3.5-flash-lite"
        agent.provider.fallback_used = False
        return '{"intent":"faq","language":"Banglish","faq_id":"F02"}'

    monkeypatch.setattr(agent.provider, "complete", fake_complete)
    response = agent.chat("dynamic-faq", "savings-er shud koto?")

    assert response["faq_ids"] == ["F02"]
    assert "[F02]" in response["answer"]
    assert "interest rate 4.5%" in response["answer"]
    assert response["model_used"] == "models/gemini-3.5-flash-lite"


def test_dynamic_out_of_scope_question_is_declined(monkeypatch):
    agent = Agent()
    agent.provider.primary.api_key = "test-key"
    monkeypatch.setattr(
        agent.provider,
        "complete",
        lambda messages: '{"intent":"out_of_scope","language":"Banglish","faq_id":null}',
    )

    response = agent.chat("dynamic-out-of-scope", "amar jonno ekta biryani recipe dao")

    assert response["type"] == "answer"
    assert response["language"] == "Banglish"
    assert response["handoff"] is None
    assert "Nodi Bank support" in response["answer"]


def test_dynamic_account_request_still_requires_local_verification(monkeypatch):
    agent = Agent()
    agent.provider.primary.api_key = "test-key"
    calls = []

    def fake_complete(messages):
        calls.append(messages)
        return '{"intent":"account_balance","language":"Banglish","faq_id":null}'

    monkeypatch.setattr(
        agent.provider,
        "complete",
        fake_complete,
    )

    prompt = agent.chat("dynamic-balance", "amar fund kemon royeche?")

    assert calls
    assert prompt["language"] == "Banglish"
    assert "OTP" in prompt["answer"]
    assert "45,250.75" not in prompt["answer"]

    verified = agent.chat("dynamic-balance", "1234567890 OTP 482916")

    assert "45,250.75" in verified["answer"]
    assert "get_account_balance" in verified["tool_calls"]
