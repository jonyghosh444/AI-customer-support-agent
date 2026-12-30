import logging
import re
import sys


class PIIMaskingFilter(logging.Filter):
    ACCOUNT_RE = re.compile(r"\b\d{10}\b")
    PHONE_RE = re.compile(r"\b(?:\+?880|01)\d{9,10}\b")
    OTP_RE = re.compile(r"(?i)\b(?:otp|password)\s*[:= ]\s*\d{6}\b")

    def filter(self, record: logging.LogRecord) -> bool:
        message = str(record.msg)
        message = self.ACCOUNT_RE.sub(lambda m: f"{m.group(0)[:2]}****{m.group(0)[-4:]}", message)
        message = self.PHONE_RE.sub("***MASKED_PHONE***", message)
        message = self.OTP_RE.sub("OTP=******", message)
        if record.args:
            masked_args = []
            for arg in (record.args if isinstance(record.args, tuple) else (record.args,)):
                value = str(arg)
                value = self.ACCOUNT_RE.sub(lambda m: f"{m.group(0)[:2]}****{m.group(0)[-4:]}", value)
                value = self.PHONE_RE.sub("***MASKED_PHONE***", value)
                value = re.sub(r"^\d{6}$", "******", value)
                masked_args.append(value)
            args = tuple(masked_args)
            record.args = args
        record.msg = message
        return True


def configure_logging() -> logging.Logger:
    logger = logging.getLogger("nodi-agent")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(
            '{"timestamp":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","message":"%(message)s"}'
        ))
        handler.addFilter(PIIMaskingFilter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger
