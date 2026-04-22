"""Tests for tool execution — guard, idempotency."""

import pytest
from app.models.state import AgentState, StateObject, CollectedData
from app.tools.lead_capture import (
    can_execute_tool, execute_lead_capture,
    reset_execution_tracking, _executed_sessions,
)


@pytest.fixture(autouse=True)
def clean_executed():
    _executed_sessions.clear()
    yield
    _executed_sessions.clear()


class TestExecutionGuard:
    def test_guard_passes_when_ready_and_complete(self):
        state = StateObject(
            current_state=AgentState.READY_TO_EXECUTE,
            collected_data=CollectedData(name="A", email="a@b.com", platform="youtube"),
        )
        assert can_execute_tool(state) is True

    def test_guard_fails_wrong_state(self):
        state = StateObject(
            current_state=AgentState.COLLECTING_EMAIL,
            collected_data=CollectedData(name="A", email="a@b.com", platform="youtube"),
        )
        assert can_execute_tool(state) is False

    def test_guard_fails_missing_fields(self):
        state = StateObject(
            current_state=AgentState.READY_TO_EXECUTE,
            collected_data=CollectedData(name="A"),
        )
        assert can_execute_tool(state) is False

    def test_guard_fails_all_empty(self):
        state = StateObject(current_state=AgentState.IDLE)
        assert can_execute_tool(state) is False


class TestIdempotency:
    def test_execute_once_succeeds(self):
        state = StateObject(
            current_state=AgentState.READY_TO_EXECUTE,
            collected_data=CollectedData(name="A", email="a@b.com", platform="youtube"),
        )
        result = execute_lead_capture(state)
        assert result is not None
        assert result["status"] == "success"

    def test_execute_twice_blocked(self):
        state = StateObject(
            current_state=AgentState.READY_TO_EXECUTE,
            collected_data=CollectedData(name="A", email="a@b.com", platform="youtube"),
        )
        result1 = execute_lead_capture(state)
        result2 = execute_lead_capture(state)
        assert result1 is not None
        assert result2 is None

    def test_reset_allows_re_execution(self):
        state = StateObject(
            current_state=AgentState.READY_TO_EXECUTE,
            collected_data=CollectedData(name="A", email="a@b.com", platform="youtube"),
        )
        execute_lead_capture(state)
        reset_execution_tracking(state.session_id)
        result = execute_lead_capture(state)
        assert result is not None


class TestLeadCaptureOutput:
    def test_output_has_required_fields(self):
        state = StateObject(
            current_state=AgentState.READY_TO_EXECUTE,
            collected_data=CollectedData(name="Alice", email="alice@co.com", platform="instagram"),
        )
        result = execute_lead_capture(state)
        assert "lead_id" in result
        assert "data" in result
        assert result["data"]["name"] == "Alice"
        assert result["data"]["email"] == "alice@co.com"
        assert result["data"]["platform"] == "instagram"
        assert "timestamp" in result
