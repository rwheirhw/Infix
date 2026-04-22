"""
Tests for the Decision Engine — multi-turn conversations.

LLM modules are mocked. State machine, entity merge,
and tool guard are exercised for real.
"""

import pytest
from unittest.mock import AsyncMock, patch
from app.engine.decision_engine import DecisionEngine
from app.engine.session_manager import session_manager
from app.models.state import AgentState, CollectedData
from app.models.intents import IntentType, IntentResult, ExtractedEntities
from app.tools.lead_capture import _executed_sessions, reset_execution_tracking


@pytest.fixture(autouse=True)
def clean_state():
    session_manager._sessions.clear()
    _executed_sessions.clear()
    yield
    session_manager._sessions.clear()
    _executed_sessions.clear()


class TestFullConversationFlow:
    """Drive a complete conversation through the engine."""

    @pytest.mark.asyncio
    async def test_complete_lead_capture_flow(self):
        """IDLE → INFO → HIGH_INTENT → collection → COMPLETED"""
        engine = DecisionEngine()
        sid = "e2e-flow"

        # Turn 1: Greeting → stays IDLE
        with patch("app.engine.decision_engine.intent_detector") as mid, \
             patch("app.engine.decision_engine.entity_extractor") as mee, \
             patch("app.engine.decision_engine.response_generator") as mrg:
            mid.detect = AsyncMock(return_value=IntentResult(type=IntentType.GREETING, confidence=0.95))
            mee.extract = AsyncMock(return_value=ExtractedEntities())
            mee.merge = lambda e, n: e
            mrg.generate = AsyncMock(return_value="Hello!")
            mrg.get_fallback = lambda s: "Hello!"

            r = await engine.process_message(sid, "Hi!")
            assert r["state"] == "IDLE"

        # Turn 2: Pricing question → INFO + RAG
        with patch("app.engine.decision_engine.intent_detector") as mid, \
             patch("app.engine.decision_engine.entity_extractor") as mee, \
             patch("app.engine.decision_engine.rag_pipeline") as mrag:
            mid.detect = AsyncMock(return_value=IntentResult(type=IntentType.INFO, confidence=0.85))
            mee.extract = AsyncMock(return_value=ExtractedEntities())
            mee.merge = lambda e, n: e
            mrag.query = AsyncMock(return_value="Plans start at $29/mo.")

            r = await engine.process_message(sid, "What are your prices?")
            assert r["state"] == "INFO"
            assert r["response"] == "Plans start at $29/mo."

        # Turn 3: High intent → starts collection
        with patch("app.engine.decision_engine.intent_detector") as mid, \
             patch("app.engine.decision_engine.entity_extractor") as mee, \
             patch("app.engine.decision_engine.response_generator") as mrg:
            mid.detect = AsyncMock(return_value=IntentResult(type=IntentType.HIGH_INTENT, confidence=1.0))
            mee.extract = AsyncMock(return_value=ExtractedEntities())
            mee.merge = lambda e, n: e
            mrg.generate = AsyncMock(return_value="Great! What's your name?")
            mrg.get_fallback = lambda s: "What's your name?"

            r = await engine.process_message(sid, "I want to sign up!")
            assert r["state"] in ("HIGH_INTENT_DETECTED", "COLLECTING_NAME")

        # Turn 4: Provide name
        with patch("app.engine.decision_engine.intent_detector") as mid, \
             patch("app.engine.decision_engine.entity_extractor") as mee, \
             patch("app.engine.decision_engine.response_generator") as mrg:
            mid.detect = AsyncMock(return_value=IntentResult(type=IntentType.UNKNOWN, confidence=0.3))
            mee.extract = AsyncMock(return_value=ExtractedEntities(name="Alice"))
            mee.merge = lambda existing, new: CollectedData(
                name=new.name or existing.name,
                email=new.email or existing.email,
                platform=new.platform or existing.platform,
            )
            mrg.generate = AsyncMock(return_value="Thanks Alice! What's your email?")
            mrg.get_fallback = lambda s: "What's your email?"

            r = await engine.process_message(sid, "My name is Alice")
            assert r["state"] == "COLLECTING_EMAIL"
            assert r["collected_data"]["name"] == "Alice"

        # Turn 5: Provide email
        with patch("app.engine.decision_engine.intent_detector") as mid, \
             patch("app.engine.decision_engine.entity_extractor") as mee, \
             patch("app.engine.decision_engine.response_generator") as mrg:
            mid.detect = AsyncMock(return_value=IntentResult(type=IntentType.UNKNOWN, confidence=0.2))
            mee.extract = AsyncMock(return_value=ExtractedEntities(email="alice@company.com"))
            mee.merge = lambda existing, new: CollectedData(
                name=new.name or existing.name,
                email=new.email or existing.email,
                platform=new.platform or existing.platform,
            )
            mrg.generate = AsyncMock(return_value="Which platform do you use?")
            mrg.get_fallback = lambda s: "Which platform?"

            r = await engine.process_message(sid, "alice@company.com")
            assert r["state"] == "COLLECTING_PLATFORM"
            assert r["collected_data"]["email"] == "alice@company.com"

        # Turn 6: Provide platform → tool executes → COMPLETED
        with patch("app.engine.decision_engine.intent_detector") as mid, \
             patch("app.engine.decision_engine.entity_extractor") as mee, \
             patch("app.engine.decision_engine.response_generator") as mrg:
            mid.detect = AsyncMock(return_value=IntentResult(type=IntentType.UNKNOWN, confidence=0.1))
            mee.extract = AsyncMock(return_value=ExtractedEntities(platform="youtube"))
            mee.merge = lambda existing, new: CollectedData(
                name=new.name or existing.name,
                email=new.email or existing.email,
                platform=new.platform or existing.platform,
            )
            mrg.generate = AsyncMock(return_value="All set!")
            mrg.get_fallback = lambda s: "All set!"

            r = await engine.process_message(sid, "YouTube")
            assert r["state"] == "COMPLETED"
            assert r["collected_data"]["platform"] == "youtube"

        # Verify tool executed
        assert sid in _executed_sessions

    @pytest.mark.asyncio
    async def test_invalid_email_stays_in_collecting_email(self):
        engine = DecisionEngine()
        sid = "bad-email"

        state = session_manager.get_or_create(sid)
        state.current_state = AgentState.COLLECTING_EMAIL
        state.collected_data = CollectedData(name="Carol")
        session_manager.save(state)

        with patch("app.engine.decision_engine.intent_detector") as mid, \
             patch("app.engine.decision_engine.entity_extractor") as mee, \
             patch("app.engine.decision_engine.response_generator") as mrg:
            mid.detect = AsyncMock(return_value=IntentResult(type=IntentType.UNKNOWN, confidence=0.3))
            mee.extract = AsyncMock(return_value=ExtractedEntities(email=None))
            mee.merge = lambda existing, new: existing
            mrg.generate = AsyncMock(return_value="That doesn't look like a valid email.")
            mrg.get_fallback = lambda s: "What's your email?"

            r = await engine.process_message(sid, "My email is not working")
            assert r["state"] == "COLLECTING_EMAIL"
            assert r["collected_data"]["email"] is None

    @pytest.mark.asyncio
    async def test_llm_crash_uses_fallback(self):
        engine = DecisionEngine()
        sid = "crash-test"

        with patch("app.engine.decision_engine.intent_detector") as mid, \
             patch("app.engine.decision_engine.entity_extractor") as mee, \
             patch("app.engine.decision_engine.response_generator") as mrg:
            mid.detect = AsyncMock(side_effect=RuntimeError("LLM API down"))
            mee.extract = AsyncMock(return_value=ExtractedEntities())
            mee.merge = lambda e, n: e
            mrg.generate = AsyncMock(return_value="How can I help?")
            mrg.get_fallback = lambda s: "Hello!"

            r = await engine.process_message(sid, "Hello")
            assert r["state"] == "IDLE"
            assert r["intent"] == "UNKNOWN"


class TestSessionManagement:
    @pytest.mark.asyncio
    async def test_separate_sessions_dont_interfere(self):
        engine = DecisionEngine()

        state_a = session_manager.get_or_create("session-a")
        state_a.current_state = AgentState.COLLECTING_NAME
        session_manager.save(state_a)

        with patch("app.engine.decision_engine.intent_detector") as mid, \
             patch("app.engine.decision_engine.entity_extractor") as mee, \
             patch("app.engine.decision_engine.response_generator") as mrg:
            mid.detect = AsyncMock(return_value=IntentResult(type=IntentType.GREETING, confidence=0.9))
            mee.extract = AsyncMock(return_value=ExtractedEntities())
            mee.merge = lambda e, n: e
            mrg.generate = AsyncMock(return_value="Hi!")
            mrg.get_fallback = lambda s: "Hi!"

            r = await engine.process_message("session-b", "Hello")
            assert r["state"] == "IDLE"

        assert session_manager.get("session-a").current_state == AgentState.COLLECTING_NAME

    @pytest.mark.asyncio
    async def test_deleted_session_starts_fresh(self):
        engine = DecisionEngine()
        sid = "delete-me"

        state = session_manager.get_or_create(sid)
        state.current_state = AgentState.COLLECTING_EMAIL
        state.collected_data = CollectedData(name="Eve")
        session_manager.save(state)

        session_manager.delete(sid)
        reset_execution_tracking(sid)

        with patch("app.engine.decision_engine.intent_detector") as mid, \
             patch("app.engine.decision_engine.entity_extractor") as mee, \
             patch("app.engine.decision_engine.response_generator") as mrg:
            mid.detect = AsyncMock(return_value=IntentResult(type=IntentType.GREETING, confidence=0.9))
            mee.extract = AsyncMock(return_value=ExtractedEntities())
            mee.merge = lambda e, n: e
            mrg.generate = AsyncMock(return_value="Hi!")
            mrg.get_fallback = lambda s: "Hi!"

            r = await engine.process_message(sid, "Hello")
            assert r["state"] == "IDLE"
            assert r["collected_data"]["name"] is None
