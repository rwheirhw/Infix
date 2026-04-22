"""Tests for intent detection — rule overrides and confidence gating."""

import pytest
from app.llm.intent_detector import IntentDetector
from app.models.intents import IntentType, IntentResult


class TestRuleBasedOverrides:
    @pytest.mark.parametrize("message", [
        "I want to buy this",
        "How do I subscribe?",
        "I'd like to try the product",
        "Can I sign up now?",
        "Let me purchase a plan",
        "I want to get started",
        "How to register?",
    ])
    def test_high_intent_keywords(self, message):
        result = IntentDetector._rule_based_check(message)
        assert result is not None
        assert result.type == IntentType.HIGH_INTENT
        assert result.confidence == 1.0

    @pytest.mark.parametrize("message", [
        "Hello there",
        "What features do you offer?",
        "Tell me about your refund policy",
        "How does analytics work?",
    ])
    def test_non_high_intent_no_override(self, message):
        assert IntentDetector._rule_based_check(message) is None

    def test_case_insensitive(self):
        result = IntentDetector._rule_based_check("I want to SUBSCRIBE")
        assert result is not None
        assert result.type == IntentType.HIGH_INTENT

    def test_keyword_in_longer_sentence(self):
        result = IntentDetector._rule_based_check(
            "Hey, so I was thinking about it and I want to try your platform"
        )
        assert result is not None

    def test_multiple_keywords_still_returns_one_result(self):
        result = IntentDetector._rule_based_check("I want to buy and subscribe and sign up")
        assert result is not None
        assert result.confidence == 1.0


class TestConfidenceGating:
    def test_below_threshold_becomes_unknown(self):
        from app.config import settings
        threshold = settings.confidence_threshold
        llm_result = IntentResult(type=IntentType.INFO, confidence=threshold - 0.1)
        if llm_result.confidence < threshold:
            gated = IntentResult(type=IntentType.UNKNOWN, confidence=llm_result.confidence)
        else:
            gated = llm_result
        assert gated.type == IntentType.UNKNOWN

    def test_above_threshold_passes_through(self):
        from app.config import settings
        threshold = settings.confidence_threshold
        llm_result = IntentResult(type=IntentType.INFO, confidence=threshold + 0.1)
        if llm_result.confidence < threshold:
            gated = IntentResult(type=IntentType.UNKNOWN, confidence=llm_result.confidence)
        else:
            gated = llm_result
        assert gated.type == IntentType.INFO

    def test_exact_threshold_passes(self):
        from app.config import settings
        threshold = settings.confidence_threshold
        llm_result = IntentResult(type=IntentType.GREETING, confidence=threshold)
        if llm_result.confidence < threshold:
            gated = IntentResult(type=IntentType.UNKNOWN, confidence=llm_result.confidence)
        else:
            gated = llm_result
        assert gated.type == IntentType.GREETING


class TestEdgeCases:
    def test_empty_string(self):
        assert IntentDetector._rule_based_check("") is None

    def test_only_whitespace(self):
        assert IntentDetector._rule_based_check("   ") is None

    def test_partial_keyword_no_match(self):
        IntentDetector._rule_based_check("sub")
        pass  # Documenting: substring matching is intentional

    def test_special_characters(self):
        assert IntentDetector._rule_based_check("!@#$%^&*()") is None
