"""
State models.

Defines the state enum, collected data schema, and the full state object
that serves as the single source of truth for each conversation session.
"""

from __future__ import annotations

import re
import uuid
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator

from app.config import VALID_PLATFORMS


class AgentState(str, Enum):
    """All possible states in the conversation state machine."""

    IDLE = "IDLE"
    INFO = "INFO"
    HIGH_INTENT_DETECTED = "HIGH_INTENT_DETECTED"
    COLLECTING_NAME = "COLLECTING_NAME"
    COLLECTING_EMAIL = "COLLECTING_EMAIL"
    COLLECTING_PLATFORM = "COLLECTING_PLATFORM"
    READY_TO_EXECUTE = "READY_TO_EXECUTE"
    COMPLETED = "COMPLETED"


# ── Collection states (convenience set) ──────────────────────────

COLLECTION_STATES: set[AgentState] = {
    AgentState.COLLECTING_NAME,
    AgentState.COLLECTING_EMAIL,
    AgentState.COLLECTING_PLATFORM,
}


class CollectedData(BaseModel):
    """Lead data being progressively collected."""

    name: Optional[str] = None
    email: Optional[str] = None
    platform: Optional[str] = None

    # ── Validators ────────────────────────────────────────────────

    @field_validator("email", mode="before")
    @classmethod
    def validate_email(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        v = v.strip()
        pattern = r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$"
        if not re.match(pattern, v):
            return None  # Invalid → treat as not provided
        return v

    @field_validator("platform", mode="before")
    @classmethod
    def validate_platform(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        v = v.strip().lower()
        if v not in VALID_PLATFORMS:
            return None  # Unknown platform → treat as not provided
        return v

    @field_validator("name", mode="before")
    @classmethod
    def validate_name(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        v = v.strip()
        if not v:
            return None
        return v

    def all_present(self) -> bool:
        """Check whether every required field has been collected."""
        return (
            self.name is not None
            and self.email is not None
            and self.platform is not None
        )


class StateObject(BaseModel):
    """
    The full session state — single source of truth.

    LLM output is a *signal*; this object is the *authority*.
    """

    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    current_state: AgentState = AgentState.IDLE
    collected_data: CollectedData = Field(default_factory=CollectedData)
    history: list[dict] = Field(default_factory=list)
    last_intent: str = "UNKNOWN"
    confidence: float = 0.0

    model_config = {"use_enum_values": False}
