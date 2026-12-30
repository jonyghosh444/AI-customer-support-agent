from cli import _debug_enabled, _model_status, _print_model_status


def test_debug_disabled_by_default(monkeypatch):
    monkeypatch.delenv("CLI_DEBUG", raising=False)

    assert _debug_enabled() is False


def test_debug_enabled_with_common_true_values(monkeypatch):
    for value in ("true", "1", "yes", "on", " TRUE "):
        monkeypatch.setenv("CLI_DEBUG", value)

        assert _debug_enabled() is True


def test_debug_disabled_with_false_value(monkeypatch):
    monkeypatch.setenv("CLI_DEBUG", "false")

    assert _debug_enabled() is False


def test_debug_status_printing_can_be_disabled(capsys):
    _print_model_status({"model_used": None, "model_attempts": 0}, False)

    assert capsys.readouterr().out == ""


def test_debug_status_printing_can_be_enabled(capsys):
    _print_model_status({"model_used": None, "model_attempts": 0}, True)

    assert capsys.readouterr().out == "LLM: not used; handled by local rules.\n"


def test_model_status_reports_local_handling():
    assert _model_status({"model_used": None, "model_attempts": 0}) == (
        "LLM: not used; handled by local rules."
    )


def test_model_status_reports_primary_model():
    assert _model_status({
        "model_used": "models/gemini-3.5-flash-lite",
        "fallback_used": False,
    }) == "LLM: Gemini model used (models/gemini-3.5-flash-lite)."


def test_model_status_reports_secondary_fallback():
    assert _model_status({
        "model_used": "models/gemini-3.1-flash-lite",
        "fallback_used": True,
    }) == "LLM: Gemini secondary fallback model used (models/gemini-3.1-flash-lite)."


def test_model_status_reports_failed_attempt():
    assert _model_status({"model_used": None, "model_attempts": 2}) == (
        "LLM: model request attempted but unavailable; local fallback or handoff used."
    )
