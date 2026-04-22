"""
Intent and entity models.

Defines the output contracts for intent detection and entity extraction
as specified in §4.1 and §5.1 of the system spec.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class IntentType(str, Enum):
    """Possible intents detected from user input."""

    GREETING = "GREETING"
    INFO = "INFO"
    HIGH_INTENT = "HIGH_INTENT"
    UNKNOWN = "UNKNOWN"


class IntentResult(BaseModel):
    """
    Output contract for intent detection (§4.1).

    Attributes:
        type: Classified intent.
        confidence: Model confidence in [0, 1].
    """

    type: IntentType = IntentType.UNKNOWN
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ExtractedEntities(BaseModel):
    """
    Output contract for entity extraction (§5.1).

    All fields are optional — only present if the LLM
    could extract them from the current message.
    """

    name: Optional[str] = None
    email: Optional[str] = None
    platform: Optional[str] = None
