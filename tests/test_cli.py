from cli import print_model_status


def test_cli_reports_primary_model(capsys):
    print_model_status({
        "model_used": "models/gemini-3.5-flash-lite",
        "fallback_used": False,
    })

    assert "Gemini primary model used (models/gemini-3.5-flash-lite)" in capsys.readouterr().out


def test_cli_reports_secondary_fallback(capsys):
    print_model_status({
        "model_used": "models/gemini-3.1-flash-lite",
        "fallback_used": True,
    })

    assert "Gemini secondary fallback model used" in capsys.readouterr().out


def test_cli_reports_local_mode_and_model_failure(capsys):
    print_model_status({"model_used": None, "model_error": None})
    print_model_status({
        "model_used": None,
        "model_error": "provider error detail",
        "model_attempts": 2,
        "faq_ids": ["F01"],
    })
    print_model_status({
        "type": "handoff",
        "model_used": None,
        "model_error": "provider error detail",
        "model_attempts": 2,
    })

    output = capsys.readouterr().out
    assert "LLM: not used; handled by local rules." in output
    assert "Gemini unavailable after 2 attempt(s); used local FAQ fallback." in output
    assert "Gemini unavailable after 2 attempt(s); handed off safely." in output
