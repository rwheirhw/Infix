"""
Tool Execution — Guarded lead capture.

Tool is called ONLY when state is READY_TO_EXECUTE and all fields are present.
Idempotent: tracks executed sessions to prevent duplicate execution.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from app.models.state import AgentState, StateObject

_executed_sessions: set[str] = set()


def can_execute_tool(state: StateObject) -> bool:
    """Guard: correct state + all fields present + not already executed."""
    return (
        state.current_state == AgentState.READY_TO_EXECUTE
        and state.collected_data.all_present()
        and state.session_id not in _executed_sessions
    )


def mock_lead_capture(name: str, email: str, platform: str) -> dict:
    """Simulate capturing a lead."""
    return {
        "status": "success",
        "lead_id": str(uuid.uuid4())[:8],
        "data": {"name": name, "email": email, "platform": platform},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def execute_lead_capture(state: StateObject) -> dict | None:
    """Execute lead capture only if guard passes. Idempotent."""
    if not can_execute_tool(state):
        return None

    result = mock_lead_capture(
        name=state.collected_data.name,
        email=state.collected_data.email,
        platform=state.collected_data.platform,
    )
    _executed_sessions.add(state.session_id)
    return result


def reset_execution_tracking(session_id: str) -> None:
    _executed_sessions.discard(session_id)
