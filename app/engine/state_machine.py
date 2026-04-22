"""
State Machine — Deterministic Transition Logic.

Zero LLM dependency. Every transition is governed by
an explicit transition table lookup.

Flow: intent + entities → derive_signal() → TRANSITION_TABLE → next state
"""

from __future__ import annotations

from app.models.state import AgentState, CollectedData, COLLECTION_STATES
from app.models.intents import IntentType, IntentResult


class Signal:
    """Named signals that drive state transitions."""
    GREETING = "GREETING"
    INFO_QUERY = "INFO_QUERY"
    HIGH_INTENT_SIGNAL = "HIGH_INTENT_SIGNAL"
    NAME_PROVIDED = "NAME_PROVIDED"
    EMAIL_PROVIDED = "EMAIL_PROVIDED"
    PLATFORM_PROVIDED = "PLATFORM_PROVIDED"
    ALL_FIELDS_VALID = "ALL_FIELDS_VALID"
    NONE = "NONE"


TRANSITION_TABLE: dict[tuple[AgentState, str], AgentState] = {
    # From IDLE
    (AgentState.IDLE, Signal.GREETING):          AgentState.IDLE,
    (AgentState.IDLE, Signal.INFO_QUERY):         AgentState.INFO,
    (AgentState.IDLE, Signal.HIGH_INTENT_SIGNAL): AgentState.HIGH_INTENT_DETECTED,
    # From INFO
    (AgentState.INFO, Signal.INFO_QUERY):         AgentState.INFO,
    (AgentState.INFO, Signal.HIGH_INTENT_SIGNAL): AgentState.HIGH_INTENT_DETECTED,
    (AgentState.INFO, Signal.GREETING):           AgentState.INFO,
    # From HIGH_INTENT_DETECTED
    (AgentState.HIGH_INTENT_DETECTED, Signal.NONE):          AgentState.COLLECTING_NAME,
    (AgentState.HIGH_INTENT_DETECTED, Signal.NAME_PROVIDED): AgentState.COLLECTING_EMAIL,
    # Collection flow
    (AgentState.COLLECTING_NAME, Signal.NAME_PROVIDED):         AgentState.COLLECTING_EMAIL,
    (AgentState.COLLECTING_EMAIL, Signal.EMAIL_PROVIDED):       AgentState.COLLECTING_PLATFORM,
    (AgentState.COLLECTING_PLATFORM, Signal.PLATFORM_PROVIDED): AgentState.READY_TO_EXECUTE,
    # Execution
    (AgentState.READY_TO_EXECUTE, Signal.ALL_FIELDS_VALID): AgentState.COMPLETED,
}


def derive_signal(
    current_state: AgentState,
    intent: IntentResult,
    collected_data: CollectedData,
) -> str:
    """
    Derive a system signal from state, intent, and collected data.

    Collection states derive signals from entity data (not intent).
    Non-collection states derive signals from intent.
    COMPLETED is terminal — always returns NONE.
    """
    if current_state == AgentState.COMPLETED:
        return Signal.NONE

    # Collection states: signal depends on which field is present
    if current_state in (AgentState.HIGH_INTENT_DETECTED, AgentState.COLLECTING_NAME):
        return Signal.NAME_PROVIDED if collected_data.name else Signal.NONE

    if current_state == AgentState.COLLECTING_EMAIL:
        return Signal.EMAIL_PROVIDED if collected_data.email else Signal.NONE

    if current_state == AgentState.COLLECTING_PLATFORM:
        return Signal.PLATFORM_PROVIDED if collected_data.platform else Signal.NONE

    if current_state == AgentState.READY_TO_EXECUTE:
        return Signal.ALL_FIELDS_VALID if collected_data.all_present() else Signal.NONE

    # Non-collection states: signal depends on intent
    if intent.type == IntentType.HIGH_INTENT:
        return Signal.HIGH_INTENT_SIGNAL
    if intent.type == IntentType.INFO:
        return Signal.INFO_QUERY
    if intent.type == IntentType.GREETING:
        return Signal.GREETING

    return Signal.NONE


def next_state(
    current_state: AgentState,
    intent: IntentResult,
    collected_data: CollectedData,
) -> AgentState:
    """
    Deterministic transition function.

    Derives a signal, looks up the transition table.
    If no valid transition exists, stays in current state.
    """
    signal = derive_signal(current_state, intent, collected_data)
    return TRANSITION_TABLE.get((current_state, signal), current_state)
