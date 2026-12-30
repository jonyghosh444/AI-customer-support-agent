from dataclasses import dataclass


ACCOUNTS = {
    "1234567890": {
        "holder": "Rahim Uddin",
        "currency": "BDT",
        "available_balance": 45250.75,
        "status": "active",
        "card_last4": "4521",
        "card_status": "active",
    },
    "2233445566": {
        "holder": "Fatema Begum",
        "currency": "BDT",
        "available_balance": 120000.00,
        "status": "active",
        "card_last4": "7788",
        "card_status": "blocked",
    },
    "9988776655": {
        "holder": "Tanvir Ahmed",
        "currency": "BDT",
        "available_balance": 3410.00,
        "status": "dormant",
        "card_last4": "1093",
        "card_status": "active",
    },
}


@dataclass(frozen=True)
class VerificationResult:
    verified: bool


def verify_customer(account_id: str, otp: str) -> VerificationResult:
    account_id = "".join(ch for ch in account_id if ch.isdigit())
    if len(account_id) != 10 or account_id not in ACCOUNTS:
        return VerificationResult(verified=False)
    return VerificationResult(verified=otp == "482916")


def get_account_balance(account_id: str) -> dict:
    account = ACCOUNTS[account_id]
    return {
        "account_id": account_id,
        "currency": account["currency"],
        "available_balance": account["available_balance"],
        "status": account["status"],
    }


def get_card_status(account_id: str) -> dict:
    account = ACCOUNTS[account_id]
    return {
        "card_last4": account["card_last4"],
        "status": account["card_status"],
    }


def block_card(account_id: str, reason: str) -> dict:
    account = ACCOUNTS[account_id]
    if account["status"] != "active":
        return {"success": False, "reference": ""}
    account["card_status"] = "blocked"
    return {
        "success": True,
        "reference": f"BLK-{account_id[-4:]}-{abs(hash(reason)) % 100000:05d}",
    }
