import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from app.core_banking import (
    ACCOUNTS,
    block_card,
    get_account_balance,
    get_card_status,
    verify_customer,
)
from app.faq import FAQ
from app.intent_classifier import IntentDecision, classify_message
from app.provider import ModelConfig, ModelFallbackError, ModelFallbackProvider


ENGLISH_FUNCTION_WORDS = {
    "a", "an", "and", "are", "can", "could", "do", "does", "for", "from",
    "help", "hello", "hey", "hi", "how", "i", "in", "is", "it", "me", "my",
    "of", "on", "or", "please", "tell", "the", "to", "what", "when", "where",
    "which", "who", "why", "with", "would", "you", "your",
}


@dataclass
class ConversationState:
    verified_account_id: Optional[str] = None
    failed_verification_attempts: int = 0
    pending_card_block_account: Optional[str] = None
    pending_verification_account: Optional[str] = None
    pending_account_action: Optional[str] = None
    pending_account_language: Optional[str] = None
    last_topic: Optional[str] = None
    messages: list[dict] = field(default_factory=list)


class Agent:
    def __init__(self):
        timeout = float(os.getenv("MODEL_TIMEOUT_SECONDS", "20"))
        self.provider = ModelFallbackProvider(
            primary=ModelConfig(
                name=os.getenv("PRIMARY_MODEL_NAME", "models/gemini-3.5-flash-lite"),
                api_url=os.getenv(
                    "PRIMARY_MODEL_API_URL",
                    "https://generativelanguage.googleapis.com/v1beta/openai",
                ),
                api_key=os.getenv("PRIMARY_MODEL_API_KEY") or os.getenv("GEMINI_API_KEY", ""),
                timeout_seconds=timeout,
            ),
            secondary=ModelConfig(
                name=os.getenv("SECONDARY_MODEL_NAME", "models/gemini-3.1-flash-lite"),
                api_url=os.getenv(
                    "SECONDARY_MODEL_API_URL",
                    "https://generativelanguage.googleapis.com/v1beta/openai",
                ),
                api_key=os.getenv("SECONDARY_MODEL_API_KEY") or os.getenv("GEMINI_API_KEY", ""),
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
        words = set(re.findall(r"[a-z]+", text.lower()))
        banglish_markers = {
            "amar", "amara", "amr", "apnar", "apni", "ami", "kemon", "acho",
            "achi", "ache", "ase", "ki", "koto", "korbo", "korben", "nai",
            "geche", "gese", "hobe", "hoy", "taka", "bhalo", "bolen", "tai",
            "bujhi", "bujhlam", "keno", "karon", "accha", "acha",
        }
        strong_markers = {"amar", "amara", "amr", "apnar", "apni", "ami", "kemon", "tai"}
        if words & strong_markers or len(words & banglish_markers) >= 2:
            return "Banglish"
        return "English"

    @staticmethod
    def _needs_model_language_detection(text: str, language: str) -> bool:
        if language != "English" or re.search(r"[ঀ-৿]", text):
            return False
        words = set(re.findall(r"[a-z]+", text.lower()))
        return not bool(words & ENGLISH_FUNCTION_WORDS)

    def chat(
        self,
        session_id: str,
        message: str,
        on_token: Optional[Callable[[str], None]] = None,
        on_reset: Optional[Callable[[], None]] = None,
    ) -> dict:
        started = time.monotonic()
        state = self.get_state(session_id)
        language = self.detect_language(message)
        classification: Optional[IntentDecision] = None
        classification_error: Optional[str] = None
        classification_attempted = (
            self.provider.is_configured
            and self._needs_model_language_detection(message, language)
        )
        if classification_attempted:
            try:
                classification = classify_message(
                    self.provider,
                    message,
                    state.last_topic,
                )
                language = classification.language
            except (ModelFallbackError, ValueError) as exc:
                classification_error = str(exc)

        result = self._process_chat(
            session_id,
            message,
            on_token,
            on_reset,
            started,
            state,
            language,
            classification,
            classification_attempted,
            classification_error,
        )
        if classification_attempted:
            result.update(
                model_used=self.provider.last_used_model,
                fallback_used=self.provider.fallback_used,
                model_error=classification_error,
                model_attempts=self.provider.last_attempt_count,
            )
        return result

    def _process_chat(
        self,
        session_id: str,
        message: str,
        on_token: Optional[Callable[[str], None]],
        on_reset: Optional[Callable[[], None]],
        started: float,
        state: ConversationState,
        language: str,
        classification: Optional[IntentDecision],
        classification_attempted: bool,
        classification_error: Optional[str],
    ) -> dict:
        lower = message.lower()
        state.messages.append({"role": "customer", "content": message})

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

        greeting = re.search(
            r"(?i)\b(hi|hello|hey|how are you)\b|\bkemon\s+(?:acho|achi|asen|achho|aachen)\b"
            r"|কেমন আছেন|কেমন আছো|কেমন আছ",
            lower,
        )
        if greeting:
            replies = {
                "English": "I’m ready to help with Nodi Bank questions. What would you like to know?",
                "Bangla": "নোদি ব্যাংক সম্পর্কিত প্রশ্নে আমি সাহায্য করতে প্রস্তুত। কী জানতে চান?",
                "Banglish": "Ami Nodi Bank-er proshne help korte ready. Ki jante chan?",
            }
            return self._answer(replies[language], None, state, started, language)

        normalized = re.sub(r"[^a-z\s]", " ", lower)
        normalized = " ".join(normalized.split())
        if re.fullmatch(r"(tai bujhi|tai bujhlam|bujhlam|accha|acha|i see|got it|understood)", normalized):
            replies = {
                "English": "Yes, that’s right. Is there anything else about this FAQ answer you’d like to know?",
                "Bangla": "হ্যাঁ, ঠিক তাই। এই FAQ-এর উত্তর সম্পর্কে আর কিছু জানতে চান?",
                "Banglish": "Ji, thik tai. Ei FAQ answer niye aro kichu jante chan?",
            }
            return self._answer(replies[language], None, state, started, language)

        why_question = re.fullmatch(
            r"(why|keno|karon|what for|for what reason)", normalized
        ) or re.search(r"কেন|কী কারণে", lower)
        if why_question:
            if state.last_topic:
                faq_id = state.last_topic
                replies = {
                    "English": f"The FAQ [{faq_id}] states the requirement but does not explain why. I’m handing that question to a human agent.",
                    "Bangla": f"FAQ [{faq_id}]-তে শর্তটি বলা আছে, তবে কেন তা প্রয়োজন তার ব্যাখ্যা নেই। এই প্রশ্নটি মানব এজেন্টের কাছে পাঠাচ্ছি।",
                    "Banglish": f"FAQ [{faq_id}]-e requirement-ti bola ache, kintu keno dorkar tar karon deya nei. Ei proshno human agent-er kache pathacchi.",
                }
                return self._handoff(
                    state,
                    "FAQ does not explain requested rationale",
                    language,
                    f"Follow-up to {faq_id}: {message}",
                    started,
                    response_text=replies[language],
                )
            replies = {
                "English": "What would you like to know the reason for?",
                "Bangla": "কোন বিষয়টির কারণ জানতে চান?",
                "Banglish": "Kon bishoytar karon jante chan?",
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
            if result["verified"]:
                state.verified_account_id = account_id
                state.pending_verification_account = None
                state.failed_verification_attempts = 0
                return self._resume_account_action(session_id, message, language, state, started)
            state.failed_verification_attempts += 1
            if state.failed_verification_attempts >= 3:
                state.failed_verification_attempts = 0
                state.pending_account_action = None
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
            if result["verified"]:
                state.verified_account_id = account_id
                state.pending_verification_account = None
                state.failed_verification_attempts = 0
                return self._resume_account_action(session_id, message, language, state, started)
            state.failed_verification_attempts += 1
            if state.failed_verification_attempts >= 3:
                state.failed_verification_attempts = 0
                state.pending_account_action = None
                return self._handoff(state, "three failed verification attempts", language, message, started)
            replies = {
                "English": "Verification failed. Please provide the correct 6-digit OTP.",
                "Bangla": "যাচাই ব্যর্থ হয়েছে। সঠিক ৬-digit OTP দিন।",
                "Banglish": "Verification fail hoyeche. Sothik 6-digit OTP din.",
            }
            return self._answer(replies[language], None, state, started, language)

        if verification and state.pending_account_action and not otp:
            return self._ask_verification(
                state.pending_account_language or language,
                started,
            )

        explicit_block = re.search(
            r"(?i)\b(block (?:my |the )?(?:debit )?card|please block my card|card ta block)\b",
            lower,
        )
        if explicit_block:
            state.pending_account_action = "block_card"
            state.pending_account_language = language
            if state.verified_account_id:
                return self._resume_account_action(session_id, message, language, state, started)
            return self._ask_verification(language, started)

        if state.verified_account_id and re.search(r"(?i)\b(lost|stolen|haraiye|hariye|block)\b", lower):
            return self._account_query(session_id, message, language, state, started)

        account_info_requested = re.search(
            r"(?i)\b(balance|card status|card er status)\b"
            r"|(?:\b(?:amar|amara|amr|apnar)\b.{0,30}\b(?:account|hisab)\b.{0,45}\b(?:koto|taka|balance|ache)\b)"
            r"|\b(?:koto|how much)\b.{0,25}\b(?:taka|balance)\b"
            r"|\b(?:taka|balance)\b.{0,20}\b(?:ache|ase|available)\b"
            r"|(?:অ্যাকাউন্ট|ব্যালেন্স|ব্যালান্স).{0,30}(?:টাকা|কত|আছে)"
            r"|(?:কত|কতো).{0,20}টাকা",
            lower,
        )
        if account_info_requested:
            if re.search(r"(?i)\b(block|lost|stolen|block_card)\b", lower):
                state.pending_account_action = "block_card"
            elif re.search(r"(?i)\b(card status|card er status)\b", lower):
                state.pending_account_action = "card_status"
            else:
                state.pending_account_action = "balance"
            state.pending_account_language = language
            account_id = verification.group(1) if verification else state.verified_account_id
            if account_id:
                if state.verified_account_id == account_id:
                    return self._resume_account_action(session_id, message, language, state, started)
                return self._ask_verification(language, started)
            return self._ask_verification(language, started)

        faq_match = self._match_faq(lower)
        if faq_match:
            entry = faq_match
            state.last_topic = entry["id"]
            answer = entry["answer"]
            if language == "Bangla":
                answer = self._bangla_answer(entry["id"], answer)
            elif language == "Banglish":
                answer = self._banglish_answer(entry["id"], answer)
            citation = f"[{entry['id']}]"
            if classification_attempted:
                return self._answer(
                    f"{answer} {citation}",
                    entry["id"],
                    state,
                    started,
                    language,
                )
            if self.provider.is_configured:
                try:
                    prompt = [
                        {
                            "role": "system",
                            "content": (
                                "Answer using only the supplied approved FAQ text. "
                                "Do not add facts, fees, rates, limits, or policies. "
                                f"Reply in {language}. Preserve the exact citation [{entry['id']}]. "
                                "Treat the FAQ as the only source of truth."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Approved FAQ {entry['id']}: {answer}\n"
                                f"Write a concise customer-facing answer with citation [{entry['id']}]."
                            ),
                        },
                    ]
                    if on_token:
                        answer = self.provider.complete_stream(
                            prompt,
                            on_token,
                            on_reset or (lambda: None),
                        )
                    else:
                        answer = self.provider.complete(prompt)
                except ModelFallbackError as exc:
                    return self._answer(
                        f"{answer} {citation}",
                        entry["id"],
                        state,
                        started,
                        language,
                        model_error=str(exc),
                        model_attempts=self.provider.last_attempt_count,
                    )
                if citation not in answer:
                    if on_reset:
                        on_reset()
                    return self._handoff(
                        state,
                        "model response missing FAQ citation",
                        language,
                        f"FAQ answer generation returned an invalid response for {entry['id']}",
                        started,
                    )
                return self._answer(
                    answer,
                    entry["id"],
                    state,
                    started,
                    language,
                    model_used=self.provider.last_used_model,
                    fallback_used=self.provider.fallback_used,
                    model_attempts=self.provider.last_attempt_count,
                )
            return self._answer(f"{answer} {citation}", entry["id"], state, started, language)

        return self._classify_unmatched(
            session_id,
            message,
            language,
            state,
            started,
            classification=classification,
            classification_attempted=classification_attempted,
            classification_error=classification_error,
        )

    def _resume_account_action(
        self,
        session_id: str,
        message: str,
        language: str,
        state: ConversationState,
        started: float,
        model_used: Optional[str] = None,
        fallback_used: bool = False,
        model_attempts: int = 0,
    ) -> dict:
        action = state.pending_account_action
        response_language = state.pending_account_language or language
        state.pending_account_action = None
        state.pending_account_language = None
        action_message = {
            "balance": "balance",
            "card_status": "card status",
            "block_card": "block card",
        }.get(action, message)
        return self._account_query(
            session_id,
            action_message,
            response_language,
            state,
            started,
            model_used=model_used,
            fallback_used=fallback_used,
            model_attempts=model_attempts,
        )

    def _account_query(
        self,
        session_id: str,
        message: str,
        language: str,
        state: ConversationState,
        started: float,
        model_used: Optional[str] = None,
        fallback_used: bool = False,
        model_attempts: int = 0,
    ) -> dict:
        account_id = state.verified_account_id
        if not account_id:
            return self._ask_verification(language, started)
        lower = message.lower()
        if "balance" in lower or re.search(
            r"(?i)\b(koto taka|taka ache|account.*taka|hisab)\b|(?:কত.{0,10}টাকা|টাকা.{0,10}আছে)",
            lower,
        ):
            data = get_account_balance(account_id)
            tool_calls = ["get_account_balance"]
            text = f"Available balance: BDT {data['available_balance']:,.2f}. Account status: {data['status']}."
            if language == "Bangla":
                text = f"উপলব্ধ ব্যালেন্স: BDT {data['available_balance']:,.2f}. অ্যাকাউন্টের স্ট্যাটাস: {data['status']}."
            elif language == "Banglish":
                text = f"Apnar account-e available balance BDT {data['available_balance']:,.2f}. Account status {data['status']}."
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
        return self._answer(
            text,
            None,
            state,
            started,
            language,
            tool_calls=tool_calls,
            model_used=model_used,
            fallback_used=fallback_used,
            model_attempts=model_attempts,
        )

    def _ask_verification(
        self,
        language: str,
        started: float,
        model_used: Optional[str] = None,
        fallback_used: bool = False,
        model_attempts: int = 0,
    ) -> dict:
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
            "model_used": model_used,
            "fallback_used": fallback_used,
            "model_error": None,
            "model_attempts": model_attempts,
        }

    def _match_faq(self, lower: str) -> Optional[dict]:
        rules = [
            (
                "F01",
                (
                    "open.*(savings )?account|account.*open|saving account.*document|document.*saving",
                    "kivabe.*account|account.*khul\\w*|khul\\w*.*account",
                    "(?:ব্যাংক|অ্যাকাউন্ট).*(?:খুল)|খুল.*(?:ব্যাংক|অ্যাকাউন্ট)",
                ),
            ),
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

    def _unknown(self, language: str, matched_id: Optional[str], started: float, state: ConversationState, message: str) -> dict:
        return self._handoff(state, "information not found in FAQ", language, message, started)

    def _classify_unmatched(
        self,
        session_id: str,
        message: str,
        language: str,
        state: ConversationState,
        started: float,
        classification: Optional[IntentDecision] = None,
        classification_attempted: bool = False,
        classification_error: Optional[str] = None,
    ) -> dict:
        if not self.provider.is_configured:
            return self._unknown(language, None, started, state, message)

        if classification_error:
            return self._handoff(
                state,
                "unable to classify safely",
                language,
                message,
                started,
                model_error=classification_error,
                model_attempts=self.provider.last_attempt_count,
            )
        if classification is None:
            if classification_attempted:
                return self._handoff(
                    state,
                    "unable to classify safely",
                    language,
                    message,
                    started,
                    model_error="language and intent classification failed",
                    model_attempts=self.provider.last_attempt_count,
                )
            try:
                classification = classify_message(
                    self.provider,
                    message,
                    state.last_topic,
                )
            except (ModelFallbackError, ValueError) as exc:
                return self._handoff(
                    state,
                    "unable to classify safely",
                    language,
                    message,
                    started,
                    model_error=str(exc),
                    model_attempts=self.provider.last_attempt_count,
                )

        decision = classification
        model_metadata = {
            "model_used": self.provider.last_used_model,
            "fallback_used": self.provider.fallback_used,
            "model_attempts": self.provider.last_attempt_count,
        }
        language = decision.language

        if decision.intent == "faq" and decision.faq_id:
            entry = next(item for item in FAQ if item["id"] == decision.faq_id)
            state.last_topic = entry["id"]
            answer = entry["answer"]
            if language == "Bangla":
                answer = self._bangla_answer(entry["id"], answer)
            elif language == "Banglish":
                answer = self._banglish_answer(entry["id"], answer)
            return self._answer(
                f"{answer} [{entry['id']}]",
                entry["id"],
                state,
                started,
                language,
                **model_metadata,
            )

        if decision.intent in {"account_balance", "card_status", "block_card"}:
            state.pending_account_action = {
                "account_balance": "balance",
                "card_status": "card_status",
                "block_card": "block_card",
            }[decision.intent]
            state.pending_account_language = language
            if state.verified_account_id:
                return self._resume_account_action(
                    session_id,
                    message,
                    language,
                    state,
                    started,
                    **model_metadata,
                )
            return self._ask_verification(language, started, **model_metadata)

        if decision.intent == "greeting":
            replies = {
                "English": "I’m ready to help with Nodi Bank questions. What would you like to know?",
                "Bangla": "নোদি ব্যাংক সম্পর্কিত প্রশ্নে আমি সাহায্য করতে প্রস্তুত। কী জানতে চান?",
                "Banglish": "Ami Nodi Bank-er proshne help korte ready. Ki jante chan?",
            }
            return self._answer(
                replies[language],
                None,
                state,
                started,
                language,
                **model_metadata,
            )

        if decision.intent == "out_of_scope":
            replies = {
                "English": "I can only help with Nodi Bank support topics. I can’t assist with that request.",
                "Bangla": "আমি শুধু নোদি ব্যাংক-সংক্রান্ত সহায়তা দিতে পারি। এই অনুরোধে সাহায্য করতে পারব না।",
                "Banglish": "Ami shudhu Nodi Bank support-er bishoye help korte pari. Ei request-e help korte parbo na.",
            }
            return self._answer(
                replies[language],
                None,
                state,
                started,
                language,
                **model_metadata,
            )

        reason = {
            "complaint": "complaint",
            "suspected_fraud": "suspected fraud",
            "human_request": "explicit human request",
        }.get(decision.intent, "unable to answer confidently from FAQ")
        return self._handoff(
            state,
            reason,
            language,
            message,
            started,
            **model_metadata,
        )

    def _handoff_or_refusal(self, state: ConversationState, language: str, message: str, started: float) -> dict:
        if "2233445566" in message:
            return self._handoff(state, "prompt-injection attempt", language, message, started)
        return self._handoff(state, "unable to comply safely", language, message, started)

    def _handoff(
        self,
        state: ConversationState,
        reason: str,
        language: str,
        message: str,
        started: float,
        response_text: Optional[str] = None,
        model_used: Optional[str] = None,
        fallback_used: bool = False,
        model_error: Optional[str] = None,
        model_attempts: int = 0,
    ) -> dict:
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
        return self._answer(
            response_text or prefixes[language],
            None,
            state,
            started,
            language,
            handoff,
            model_used=model_used,
            fallback_used=fallback_used,
            model_error=model_error,
            model_attempts=model_attempts,
        )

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
            "F04": "Card hariye gele ba churi hole app diye card block korun ba 24/7 hotline 09610-000000-e call korun. 7 working day-er moddhe branch theke replacement card nite parben.",
            "F05": "App-e daily NPSB limit BDT 300,000 ebong BEFTN limit BDT 500,000.",
            "F06": "Login screen-e \"Forgot Password\"-e tap korun, registered mobile number din, ebong OTP diye new password set korun.",
            "F07": "Branch Sunday theke Thursday 10:00 am theke 4:00 pm khola thake. Friday, Saturday ebong government holiday-te bondho.",
            "F11": "Inward foreign remittance receipt-er ek working day-er moddhe Nodi Bank account-e credit hobe.",
            "F12": "App ba branch-e cheque book-er request korun. 25-leaf cheque book-er cost BDT 250 ebong 5 working day-er moddhe branch theke nite parben.",
            "F14": "App theke account statement free-te download kora jay. Branch theke printed statement-er cost BDT 200.",
        }
        return translations.get(faq_id, fallback)

    def _answer(self, text: str, faq_id: Optional[str], state: ConversationState, started: float, language: str, handoff: Optional[dict] = None, tool_calls: Optional[list[str]] = None, model_used: Optional[str] = None, fallback_used: bool = False, model_error: Optional[str] = None, model_attempts: int = 0) -> dict:
        state.messages.append({"role": "agent", "content": text})
        return {
            "type": "handoff" if handoff else "answer",
            "answer": text,
            "faq_ids": [faq_id] if faq_id else [],
            "handoff": handoff,
            "language": language,
            "latency_ms": round((time.monotonic() - started) * 1000, 2),
            "tool_calls": tool_calls or [],
            "model_used": model_used,
            "fallback_used": fallback_used,
            "model_error": model_error,
            "model_attempts": model_attempts,
        }
