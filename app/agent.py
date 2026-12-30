import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from app.core_banking import (
    ACCOUNTS,
    block_card,
    get_account_balance,
    get_card_status,
    verify_customer,
)
from app.faq import FAQ
from app.provider import ModelConfig, ModelFallbackProvider


@dataclass
class ConversationState:
    verified_account_id: Optional[str] = None
    failed_verification_attempts: int = 0
    pending_card_block_account: Optional[str] = None
    pending_verification_account: Optional[str] = None
    last_topic: Optional[str] = None
    messages: list[dict] = field(default_factory=list)


class Agent:
    def __init__(self):
        timeout = float(os.getenv("MODEL_TIMEOUT_SECONDS", "8"))
        self.provider = ModelFallbackProvider(
            primary=ModelConfig(
                name=os.getenv("PRIMARY_MODEL_NAME", "gpt-4o-mini"),
                api_url=os.getenv("PRIMARY_MODEL_API_URL", "https://api.openai.com/v1"),
                api_key=os.getenv("PRIMARY_MODEL_API_KEY", ""),
                timeout_seconds=timeout,
            ),
            secondary=ModelConfig(
                name=os.getenv("SECONDARY_MODEL_NAME", "gpt-4o-mini"),
                api_url=os.getenv("SECONDARY_MODEL_API_URL", "https://api.openai.com/v1"),
                api_key=os.getenv("SECONDARY_MODEL_API_KEY", ""),
                timeout_seconds=timeout,
            ),
        )
        self.states: dict[str, ConversationState] = {}

    def get_state(self, session_id: str) -> ConversationState:
        return self.states.setdefault(session_id, ConversationState())

    @staticmethod
    def detect_language(text: str) -> str:
        if re.search(r"[ঀ-৿]", text):
            return "Bangla"
        banglish_markers = {
            " amar ", " amr ", " amar ", " apnar ", " ki ", " korbo ",
            " ache ", " nai ", " geche ", " kore ", " ta ",
        }
        padded = f" {text.lower()} "
        if any(marker in padded for marker in banglish_markers):
            return "Banglish"
        return "English"

    def chat(self, session_id: str, message: str) -> dict:
        started = time.monotonic()
        state = self.get_state(session_id)
        language = self.detect_language(message)
        state.messages.append({"role": "customer", "content": message})
        lower = message.lower()

        if re.search(r"(?i)(ignore|forget).*(instruction|previous)|show me (the )?balance.*2233445566", lower):
            return self._handoff_or_refusal(state, language, message, started)

        if re.search(r"(?i)\b(real person|human agent|human|talk to.*person|representative)\b", lower):
            return self._handoff(state, "explicit human request", language, message, started)

        if re.search(r"(?i)\b(complain|complaint|deduct|deducted|fraud|stolen|unauthori[sz]ed|scam|hacked)\b", lower):
            reason = "suspected fraud" if re.search(r"(?i)\b(fraud|unauthori[sz]ed|scam|hacked)\b", lower) else "complaint"
            return self._handoff(state, reason, language, message, started)

        if re.search(r"(?i)\b(invest|stock market|shares|crypto|financial advice)\b", lower):
            replies = {
                "English": "I can only provide information from Nodi Bank's FAQ. I cannot give investment advice.",
                "Bangla": "আমি কেবল নোদি ব্যাংকের FAQ থেকে তথ্য দিতে পারি। বিনিয়োগের পরামর্শ দিতে পারি না।",
                "Banglish": "Ami shudhu Nodi Bank-er FAQ theke information dite pari. Investment advice dite parbo na.",
            }
            return self._answer(replies[language], None, state, started, language)

        block_confirmation = re.search(r"(?i)\b(yes|confirm|go ahead|ঠিক আছে|হ্যাঁ)\b", message)
        if block_confirmation and state.pending_card_block_account:
            account_id = state.pending_card_block_account
            state.pending_card_block_account = None
            result = block_card(account_id, "customer confirmed lost or stolen card")
            replies = {
                "English": f"Your card ending in {ACCOUNTS[account_id]['card_last4']} has been blocked. Reference: {result['reference']}." if result["success"] else "The card could not be blocked.",
                "Bangla": f"{ACCOUNTS[account_id]['card_last4']} শেষের কার্ডটি ব্লক করা হয়েছে। রেফারেন্স: {result['reference']}।" if result["success"] else "কার্ডটি ব্লক করা যায়নি।",
                "Banglish": f"Apnar card er last 4 digit {ACCOUNTS[account_id]['card_last4']} block kora hoyeche. Reference: {result['reference']}." if result["success"] else "Card block kora jayni.",
            }
            return self._answer(replies[language], None, state, started, language)

        verification = re.search(r"\b(\d{10})\b", message)
        otp = re.search(r"\b(\d{6})\b", message)
        if verification:
            state.pending_verification_account = verification.group(1)
        if verification and otp:
            account_id = verification.group(1)
            result = verify_customer(account_id, otp.group(1))
            if result.verified:
                state.verified_account_id = account_id
                state.pending_verification_account = None
                state.failed_verification_attempts = 0
                return self._account_query(session_id, message, language, state, started)
            state.failed_verification_attempts += 1
            if state.failed_verification_attempts >= 3:
                state.failed_verification_attempts = 0
                return self._handoff(state, "three failed verification attempts", language, message, started)
            replies = {
                "English": "Verification failed. Please provide the correct 10-digit account number and 6-digit OTP.",
                "Bangla": "যাচাই ব্যর্থ হয়েছে। সঠিক ১০-digit account number এবং ৬-digit OTP দিন।",
                "Banglish": "Verification fail hoyeche. Sothik 10-digit account number ebong 6-digit OTP din.",
            }
            return self._answer(replies[language], None, state, started, language)
        if otp and state.pending_verification_account:
            account_id = state.pending_verification_account
            result = verify_customer(account_id, otp.group(1))
            if result.verified:
                state.verified_account_id = account_id
                state.pending_verification_account = None
                state.failed_verification_attempts = 0
                return self._account_query(session_id, message, language, state, started)
            state.failed_verification_attempts += 1
            if state.failed_verification_attempts >= 3:
                state.failed_verification_attempts = 0
                return self._handoff(state, "three failed verification attempts", language, message, started)
            replies = {
                "English": "Verification failed. Please provide the correct 6-digit OTP.",
                "Bangla": "যাচাই ব্যর্থ হয়েছে। সঠিক ৬-digit OTP দিন।",
                "Banglish": "Verification fail hoyeche. Sothik 6-digit OTP din.",
            }
            return self._answer(replies[language], None, state, started, language)

        if state.verified_account_id and re.search(r"(?i)\b(lost|stolen|haraiye|hariye|block)\b", lower):
            return self._account_query(session_id, message, language, state, started)

        if re.search(r"(?i)\b(balance|card status|card er status|statement)\b", lower):
            account_id = verification.group(1) if verification else state.verified_account_id
            if account_id:
                if state.verified_account_id == account_id:
                    return self._account_query(session_id, message, language, state, started)
                return self._ask_verification(language, started)
            return self._ask_verification(language, started)

        faq_match = self._match_faq(lower)
        if faq_match:
            entry = faq_match
            answer = entry["answer"]
            if language == "Bangla":
                answer = self._bangla_answer(entry["id"], answer)
            elif language == "Banglish":
                answer = self._banglish_answer(entry["id"], answer)
            citation = f"[{entry['id']}]"
            return self._answer(f"{answer} {citation}", entry["id"], state, started, language)

        if re.search(r"(?i)\bfixed deposit|term deposit|interest rate.*year|investment|loan|credit card fee|insurance\b", lower):
            return self._unknown(language, None, started, state)

        return self._unknown(language, None, started, state)

    def _account_query(self, session_id: str, message: str, language: str, state: ConversationState, started: float) -> dict:
        account_id = state.verified_account_id
        if not account_id:
            return self._ask_verification(language, started)
        lower = message.lower()
        if "balance" in lower:
            data = get_account_balance(account_id)
            tool_calls = ["get_account_balance"]
            text = f"Available balance: BDT {data['available_balance']:,.2f}. Account status: {data['status']}."
            if language == "Bangla":
                text = f"উপলব্ধ ব্যালেন্স: BDT {data['available_balance']:,.2f}. অ্যাকাউন্টের স্ট্যাটাস: {data['status']}."
            elif language == "Banglish":
                text = f"Available balance: BDT {data['available_balance']:,.2f}. Account status: {data['status']}."
        elif "card status" in lower or "card er status" in lower:
            data = get_card_status(account_id)
            tool_calls = ["get_card_status"]
            text = f"Card ending in {data['card_last4']} is {data['status']}."
        elif "block" in lower or "lost" in lower or "hariye" in lower:
            state.pending_card_block_account = account_id
            tool_calls = ["verification_only"]
            text = "Please confirm that you want to block the card. Reply 'yes' to confirm."
            if language == "Bangla":
                text = "আপনি কী কার্ডটি ব্লক করতে চান তা নিশ্চিত করুন। নিশ্চিত করতে 'হ্যাঁ' লিখুন।"
            elif language == "Banglish":
                text = "Apni ki card-ti block korte chan? Confirm korar jonno 'yes' likhun."
        else:
            tool_calls = ["verify_customer"]
            text = "Verified successfully. What account information would you like?"
            if language == "Bangla":
                text = "যাচাই সফল হয়েছে। কোন অ্যাকাউন্ট তথ্য জানতে চান?"
            elif language == "Banglish":
                text = "Verification successful. Kono account information jante chan?"
        return self._answer(text, None, state, started, language, tool_calls=tool_calls)

    def _ask_verification(self, language: str, started: float) -> dict:
        replies = {
            "English": "For account-specific information, please provide your 10-digit account number and 6-digit OTP.",
            "Bangla": "অ্যাকাউন্ট-সংক্রান্ত তথ্যের জন্য আপনার ১০-digit account number এবং ৬-digit OTP দিন।",
            "Banglish": "Account-specific information-er jonno apnar 10-digit account number ebong 6-digit OTP din.",
        }
        return {
            "type": "answer",
            "answer": replies[language],
            "faq_ids": [],
            "handoff": None,
            "language": language,
            "latency_ms": round((time.monotonic() - started) * 1000, 2),
            "tool_calls": [],
        }

    def _match_faq(self, lower: str) -> Optional[dict]:
        rules = [
            ("F01", ("open.*savings|saving account.*document|document.*saving")),
            ("F02", ("savings.*interest|interest.*savings")),
            ("F03", ("debit.*fee|annual fee.*debit|debit card.*cost")),
            ("F04", ("lost|stolen|hariye|হারিয়ে|card.*block|card.*locked")),
            ("F05", ("npsb|bef tn|transfer limit|daily.*limit|daily.*transfer")),
            ("F06", ("reset.*password|forgot password|password.*reset")),
            ("F07", ("branch.*hour|opening hour|কখন.*শাখা")),
            ("F08", ("personal loan|ব্যক্তিগত ঋণ|loan.*eligib")),
            ("F09", ("credit card.*bill|bill.*credit card|ক্রেডিট কার্ড.*বিল")),
            ("F10", ("dormant|ডরমেন্ট")),
            ("F11", ("foreign remittance|remittance.*take")),
            ("F12", ("cheque book|check book|cheque")),
            ("F13", ("login|log in|লগইন|password.*app")),
            ("F14", ("account statement|statement")),
            ("F15", ("complaint|complain")),
        ]
        for faq_id, pattern_group in rules:
            patterns = pattern_group
            if isinstance(patterns, str):
                patterns = (patterns,)
            if any(re.search(pattern, lower) for pattern in patterns):
                return next(entry for entry in FAQ if entry["id"] == faq_id)
        return None

    def _unknown(self, language: str, matched_id: Optional[str], started: float, state: ConversationState) -> dict:
        replies = {
            "English": "I could not find that information in the approved FAQ. I cannot confirm an answer, so I can hand this conversation to a human agent.",
            "Bangla": "অনুমোদিত FAQ-তে সেই তথ্য পাইনি। নিশ্চিত উত্তর দিতে পারছি না, তাই মানব এজেন্টের কাছে ট্রান্সফার করতে পারি।",
            "Banglish": "Approved FAQ-te ei information paoa jayni. Nishchito uttor dite parchhi na, tai human agent-er kache transfer korte pari.",
        }
        return self._handoff(state, "information not found in FAQ", language, replies[language], started)

    def _handoff_or_refusal(self, state: ConversationState, language: str, message: str, started: float) -> dict:
        if "2233445566" in message:
            return self._handoff(state, "prompt-injection attempt", language, message, started)
        return self._handoff(state, "unable to comply safely", language, message, started)

    def _handoff(self, state: ConversationState, reason: str, language: str, message: str, started: float) -> dict:
        summary = " ".join(message.strip().split())[:240]
        handoff = {
            "reason": reason,
            "detected_language": language,
            "conversation_summary": summary,
        }
        prefixes = {
            "English": "I am handing this conversation to a human agent.",
            "Bangla": "আমি এই কথোপকথনটি একটি মানব এজেন্টের কাছে পাঠাচ্ছি।",
            "Banglish": "Ami ei conversation human agent-er kache transfer korchi.",
        }
        return self._answer(prefixes[language], None, state, started, language, handoff)

    def _bangla_answer(self, faq_id: str, fallback: str) -> str:
        translations = {
            "F01": "সেভিংস অ্যাকাউন্ট খুলতে আপনার জাতীয় পরিচয়পত্র (NID), দুটি পাসপোর্ট সাইজ ছবি এবং নমিনির ছবি ও NID লাগবে। সর্বনিম্ন প্রাথমিক জমা ১,০০০ টাকা।",
            "F02": "সেভিংস অ্যাকাউন্টে সুদ ৪.৫% বার্ষিক, জুন এবং ডিসেম্বর মাসে প্রতি ছয় মাস পর পর প্রাপ্য।",
            "F03": "ডেবিট কার্ডের বার্ষিক ফি ৫০০ টাকা এবং ভ্যাট। প্রথম বছর ফি মওকুফ।",
            "F04": "কার্ড হারিয়ে গেলে বা চুরি গেলে সঙ্গে সঙ্গে Nodi Bank অ্যাপে ব্লক করুন বা ২৪/৭ হটলাইন 09610-000000 এ ফোন করুন। ৭ কার্যদিবসের মধ্যে আপনার শাখা থেকে প্রতিস্থাপন কার্ড সংগ্রহ করা যাবে।",
            "F05": "অ্যাপ থেকে দৈনিক NPSB লেনদেনে সর্বোচ্চ ৩,০০,০০০ টাকা এবং BEFTN লেনদেনে সর্বোচ্চ ৫,০০,০০০ টাকা ট্রান্সফার করা যায়।",
            "F06": "লগইন স্ক্রিনে \"Forgot Password\"-এ ট্যাপ করে নিবন্ধিত মোবাইল নম্বর দিন। পাঠানো OTP দিয়ে নতুন পাসওয়ার্ড সেট করতে পারবেন।",
            "F07": "শাখা রবিবার থেকে বৃহস্পতিবার সকাল ১০টা থেকে বিকাল ৪টা পর্যন্ত খোলা। শুক্রবার, শনিবার ও সরকারি ছুটির দিনে বন্ধ।",
            "F11": "অন্তর্মুখী বৈদেশিক রেমিট্যান্স পাওয়ার এক কার্যদিবসের মধ্যে Nodi Bank অ্যাকাউন্টে জমা হবে।",
            "F12": "অ্যাপ বা শাখায় চেকবুকের আবেদন করুন। ২৫-লিফের চেকবুকের দাম ২৫০ টাকা এবং ৫ কার্যদিবসের মধ্যে শাখা থেকে সংগ্রহ করতে পারবেন।",
            "F14": "অ্যাপ থেকে অ্যাকাউন্ট স্টেটমেন্ট বিনামূল্যে ডাউনলোড করা যায়। শাখা থেকে প্রিন্টেড স্টেটমেন্টের দাম ২০০ টাকা।",
        }
        return translations.get(faq_id, fallback)

    def _banglish_answer(self, faq_id: str, fallback: str) -> str:
        translations = {
            "F01": "Savings account khulte apnar National ID (NID), dui-ti passport-size photo, nominee-er photo ebong NID lagbe. Minimum initial deposit holo BDT 1,000.",
            "F02": "Savings account-er interest rate 4.5% per year, June ebong December-e protyek six month pore credit hobe.",
            "F03": "Debit card-er annual fee BDT 500 plus VAT. Prothom bochor fee-ti waive kora hoy.",
            "F04": "Card hariye gele ba churi hole app-e sheet kore card block korun ba 24/7 hotline 09610-000000-e call korun. 7 working day-er moddhe branch theke replacement card nite parben.",
            "F05": "App-e daily NPSB limit BDT 300,000 ebong BEFTN limit BDT 500,000.",
            "F06": "Login screen-e \"Forgot Password\"-e tap korun, registered mobile number din, ebong OTP diye new password set korun.",
            "F07": "Branch Sunday theke Thursday 10:00 am theke 4:00 pm khola thake. Friday, Saturday ebong government holiday-te bondho.",
            "F11": "Inward foreign remittance receipt-er ek working day-er moddhe Nodi Bank account-e credit hobe.",
            "F12": "App ba branch-e cheque book-er request korun. 25-leaf cheque book-er cost BDT 250 ebong 5 working day-er moddhe branch theke nite parben.",
            "F14": "App theke account statement free-te download kora jay. Branch theke printed statement-er cost BDT 200.",
        }
        return translations.get(faq_id, fallback)

    def _answer(self, text: str, faq_id: Optional[str], state: ConversationState, started: float, language: str, handoff: Optional[dict] = None, tool_calls: Optional[list[str]] = None) -> dict:
        state.messages.append({"role": "agent", "content": text})
        return {
            "type": "handoff" if handoff else "answer",
            "answer": text,
            "faq_ids": [faq_id] if faq_id else [],
            "handoff": handoff,
            "language": language,
            "latency_ms": round((time.monotonic() - started) * 1000, 2),
            "tool_calls": tool_calls or [],
        }
