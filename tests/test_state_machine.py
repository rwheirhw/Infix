"""
Tests for the State Machine — transitions, stage locking, idempotency.
"""

import pytest
from app.models.state import AgentState, CollectedData
from app.models.intents import IntentType, IntentResult
from app.engine.state_machine import next_state, Signal


class TestHappyPathTransitions:
    """Verify every transition in the transition table."""

    def test_idle_greeting_stays_idle(self):
        intent = IntentResult(type=IntentType.GREETING, confidence=0.9)
        assert next_state(AgentState.IDLE, intent, CollectedData()) == AgentState.IDLE

    def test_idle_info_goes_to_info(self):
        intent = IntentResult(type=IntentType.INFO, confidence=0.8)
        assert next_state(AgentState.IDLE, intent, CollectedData()) == AgentState.INFO

    def test_idle_high_intent_goes_to_detected(self):
        intent = IntentResult(type=IntentType.HIGH_INTENT, confidence=1.0)
        assert next_state(AgentState.IDLE, intent, CollectedData()) == AgentState.HIGH_INTENT_DETECTED

    def test_info_high_intent_goes_to_detected(self):
        intent = IntentResult(type=IntentType.HIGH_INTENT, confidence=1.0)
        assert next_state(AgentState.INFO, intent, CollectedData()) == AgentState.HIGH_INTENT_DETECTED

    def test_high_intent_no_name_goes_to_collecting_name(self):
        intent = IntentResult(type=IntentType.UNKNOWN, confidence=0.0)
        assert next_state(AgentState.HIGH_INTENT_DETECTED, intent, CollectedData()) == AgentState.COLLECTING_NAME

    def test_high_intent_with_name_goes_to_collecting_email(self):
        intent = IntentResult(type=IntentType.UNKNOWN, confidence=0.0)
        data = CollectedData(name="Alice")
        assert next_state(AgentState.HIGH_INTENT_DETECTED, intent, data) == AgentState.COLLECTING_EMAIL

    def test_collecting_name_with_name_goes_to_email(self):
        intent = IntentResult(type=IntentType.UNKNOWN, confidence=0.0)
        data = CollectedData(name="Bob")
        assert next_state(AgentState.COLLECTING_NAME, intent, data) == AgentState.COLLECTING_EMAIL

    def test_collecting_email_with_email_goes_to_platform(self):
        intent = IntentResult(type=IntentType.UNKNOWN, confidence=0.0)
        data = CollectedData(name="Bob", email="bob@test.org")
        assert next_state(AgentState.COLLECTING_EMAIL, intent, data) == AgentState.COLLECTING_PLATFORM

    def test_collecting_platform_with_platform_goes_to_ready(self):
        intent = IntentResult(type=IntentType.UNKNOWN, confidence=0.0)
        data = CollectedData(name="Bob", email="bob@test.org", platform="youtube")
        assert next_state(AgentState.COLLECTING_PLATFORM, intent, data) == AgentState.READY_TO_EXECUTE

    def test_ready_all_valid_goes_to_completed(self):
        intent = IntentResult(type=IntentType.UNKNOWN, confidence=0.0)
        data = CollectedData(name="Bob", email="bob@test.org", platform="youtube")
        assert next_state(AgentState.READY_TO_EXECUTE, intent, data) == AgentState.COMPLETED


class TestStageLocking:
    """Collection states must not downgrade to INFO or IDLE."""

    def test_collecting_name_info_intent_stays(self):
        intent = IntentResult(type=IntentType.INFO, confidence=0.9)
        assert next_state(AgentState.COLLECTING_NAME, intent, CollectedData()) == AgentState.COLLECTING_NAME

    def test_collecting_email_greeting_stays(self):
        intent = IntentResult(type=IntentType.GREETING, confidence=0.95)
        data = CollectedData(name="Alice")
        assert next_state(AgentState.COLLECTING_EMAIL, intent, data) == AgentState.COLLECTING_EMAIL

    def test_collecting_platform_high_intent_stays(self):
        intent = IntentResult(type=IntentType.HIGH_INTENT, confidence=1.0)
        data = CollectedData(name="Alice", email="a@b.com")
        assert next_state(AgentState.COLLECTING_PLATFORM, intent, data) == AgentState.COLLECTING_PLATFORM

    def test_ready_to_execute_cannot_downgrade(self):
        intent = IntentResult(type=IntentType.INFO, confidence=0.9)
        data = CollectedData(name="A", email="a@b.com", platform="youtube")
        new = next_state(AgentState.READY_TO_EXECUTE, intent, data)
        assert new in (AgentState.READY_TO_EXECUTE, AgentState.COMPLETED)


class TestIdempotency:
    """COMPLETED state must never transition anywhere."""

    def test_completed_high_intent_stays(self):
        intent = IntentResult(type=IntentType.HIGH_INTENT, confidence=1.0)
        data = CollectedData(name="A", email="a@b.com", platform="youtube")
        assert next_state(AgentState.COMPLETED, intent, data) == AgentState.COMPLETED

    def test_completed_info_stays(self):
        intent = IntentResult(type=IntentType.INFO, confidence=0.9)
        assert next_state(AgentState.COMPLETED, intent, CollectedData()) == AgentState.COMPLETED

    def test_completed_greeting_stays(self):
        intent = IntentResult(type=IntentType.GREETING, confidence=0.95)
        assert next_state(AgentState.COMPLETED, intent, CollectedData()) == AgentState.COMPLETED


class TestMissingData:
    """Missing required field → stay in current state."""

    def test_collecting_name_no_name_stays(self):
        intent = IntentResult(type=IntentType.UNKNOWN, confidence=0.0)
        assert next_state(AgentState.COLLECTING_NAME, intent, CollectedData()) == AgentState.COLLECTING_NAME

    def test_collecting_email_no_email_stays(self):
        intent = IntentResult(type=IntentType.UNKNOWN, confidence=0.0)
        data = CollectedData(name="Alice")
        assert next_state(AgentState.COLLECTING_EMAIL, intent, data) == AgentState.COLLECTING_EMAIL

    def test_collecting_platform_no_platform_stays(self):
        intent = IntentResult(type=IntentType.UNKNOWN, confidence=0.0)
        data = CollectedData(name="Alice", email="a@b.com")
        assert next_state(AgentState.COLLECTING_PLATFORM, intent, data) == AgentState.COLLECTING_PLATFORM
