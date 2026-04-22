"""
Intent Detection — Rule-based overrides + LLM classification.
"""

from __future__ import annotations

import logging
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from app.config import settings, HIGH_INTENT_KEYWORDS
from app.models.intents import IntentType, IntentResult

logger = logging.getLogger(__name__)

INTENT_SYSTEM_PROMPT = """You are an intent classifier for a customer service chatbot.

Classify the user's message into exactly ONE intent:
- GREETING: Greetings, hello, hi, etc.
- INFO: Questions about features, pricing, policies.
- HIGH_INTENT: User wants to buy, subscribe, sign up, get started.
- UNKNOWN: Cannot determine intent.

Respond ONLY with JSON: {{"type": "<GREETING|INFO|HIGH_INTENT|UNKNOWN>", "confidence": <0.0-1.0>}}"""

INTENT_USER_PROMPT = """Conversation history:
{history}

Current message: {message}

Classify the intent:"""


class IntentDetector:
    def __init__(self) -> None:
        self._llm: Optional[ChatOpenAI] = None
        self._chain = None

    def _ensure_llm(self) -> None:
        if self._llm is not None:
            return
        self._llm = ChatOpenAI(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", INTENT_SYSTEM_PROMPT),
            ("human", INTENT_USER_PROMPT),
        ])
        self._chain = prompt | self._llm | JsonOutputParser()

    @staticmethod
    def _rule_based_check(message: str) -> Optional[IntentResult]:
        """Keyword override: HIGH_INTENT keywords → confidence 1.0."""
        lower = message.lower()
        for keyword in HIGH_INTENT_KEYWORDS:
            if keyword in lower:
                return IntentResult(type=IntentType.HIGH_INTENT, confidence=1.0)
        return None

    async def _llm_classify(self, message: str, history: list[dict]) -> IntentResult:
        self._ensure_llm()
        history_text = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in history[-6:]
        ) or "(no history)"
        try:
            result = await self._chain.ainvoke({"message": message, "history": history_text})
            return IntentResult(
                type=IntentType(result.get("type", "UNKNOWN")),
                confidence=float(result.get("confidence", 0.0)),
            )
        except Exception:
            return IntentResult(type=IntentType.UNKNOWN, confidence=0.0)

    async def detect(self, message: str, history: list[dict]) -> IntentResult:
        """Detect intent: rules first, then LLM with confidence gate."""
        rule_result = self._rule_based_check(message)
        if rule_result is not None:
            return rule_result

        llm_result = await self._llm_classify(message, history)

        if llm_result.confidence < settings.confidence_threshold:
            return IntentResult(type=IntentType.UNKNOWN, confidence=llm_result.confidence)

        return llm_result


intent_detector = IntentDetector()
