"""
Decision Engine — Core Orchestrator.

Pipeline: intent detection → entity extraction → state transition → routing → response.
Single try/except per stage with deterministic fallback.
"""

from __future__ import annotations

import logging

from app.models.state import AgentState, StateObject, COLLECTION_STATES
from app.models.intents import IntentType, IntentResult, ExtractedEntities
from app.engine import state_machine as sm
from app.engine.session_manager import session_manager
from app.llm.intent_detector import intent_detector
from app.llm.entity_extractor import entity_extractor
from app.llm.response_generator import response_generator
from app.rag.pipeline import rag_pipeline
from app.tools.lead_capture import execute_lead_capture

logger = logging.getLogger(__name__)

FALLBACK_RESPONSE = (
    "I'm here to help! Feel free to ask about our platform "
    "or let me know if you'd like to get started."
)


class DecisionEngine:
    """Orchestrates the message processing pipeline."""

    async def process_message(self, session_id: str, user_message: str) -> dict:
        state = session_manager.get_or_create(session_id)
        prev_state = state.current_state

        # 1. Detect intent
        try:
            intent_result = await intent_detector.detect(user_message, state.history)
        except Exception:
            intent_result = IntentResult(type=IntentType.UNKNOWN, confidence=0.0)

        state.last_intent = intent_result.type.value
        state.confidence = intent_result.confidence

        # 2. Extract entities
        try:
            entities = await entity_extractor.extract(user_message)
        except Exception:
            entities = ExtractedEntities()

        # 3. Merge validated entities
        state.collected_data = entity_extractor.merge(state.collected_data, entities)

        # 4. Compute next state (deterministic)
        state.current_state = sm.next_state(
            state.current_state, intent_result, state.collected_data
        )

        # 5. Route and generate response
        response = await self._route(user_message, state, intent_result.type)

        # 6. Update history
        state.history.append({"role": "user", "content": user_message})
        state.history.append({"role": "assistant", "content": response})
        session_manager.trim_history(state)
        session_manager.save(state)

        return {
            "response": response,
            "state": state.current_state.value,
            "previous_state": prev_state.value,
            "collected_data": state.collected_data.model_dump(),
            "intent": intent_result.type.value,
            "confidence": intent_result.confidence,
        }

    async def _route(
        self, user_message: str, state: StateObject, intent_type: IntentType
    ) -> str:
        """Route to appropriate handler based on current state."""
        current = state.current_state

        # Tool execution
        if current == AgentState.READY_TO_EXECUTE:
            result = execute_lead_capture(state)
            if result is not None:
                state.current_state = AgentState.COMPLETED

        # RAG for info queries
        if current == AgentState.INFO:
            try:
                return await rag_pipeline.query(user_message)
            except Exception:
                pass

        # LLM response with fallback
        try:
            return await response_generator.generate(user_message, state)
        except Exception:
            return response_generator.get_fallback(state)


decision_engine = DecisionEngine()
