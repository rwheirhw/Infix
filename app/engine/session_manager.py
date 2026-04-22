"""
Session Manager — In-memory session store.
"""

from __future__ import annotations

import logging
from typing import Optional

from app.config import settings
from app.models.state import StateObject

logger = logging.getLogger(__name__)


class SessionManager:
    def __init__(self) -> None:
        self._sessions: dict[str, StateObject] = {}

    def get_or_create(self, session_id: str) -> StateObject:
        if session_id not in self._sessions:
            self._sessions[session_id] = StateObject(session_id=session_id)
        return self._sessions[session_id]

    def get(self, session_id: str) -> Optional[StateObject]:
        return self._sessions.get(session_id)

    def save(self, state: StateObject) -> None:
        self._sessions[state.session_id] = state

    def delete(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None

    def list_sessions(self) -> list[str]:
        return list(self._sessions.keys())

    def trim_history(self, state: StateObject) -> None:
        max_msgs = settings.max_history_messages
        if len(state.history) > max_msgs:
            state.history = state.history[-max_msgs:]


session_manager = SessionManager()
