import logging

from app.logging_utils import PIIMaskingFilter


def test_pii_filter_masks_account_phone_and_otp():
    record = logging.LogRecord(
        "test", logging.INFO, __file__, 1,
        "account=%s phone=%s otp=%s",
        ("1234567890", "01712345678", "482916"),
        None,
    )
    assert PIIMaskingFilter().filter(record)
    rendered = record.getMessage()
    assert "1234567890" not in rendered
    assert "01712345678" not in rendered
    assert "482916" not in rendered
