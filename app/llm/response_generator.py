"""
Response Generator — Deterministic fallbacks + LLM generation.
"""

from __future__ import annotations

from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from app.config import settings
from app.models.state import AgentState, StateObject

FALLBACK_RESPONSES: dict[AgentState, str] = {
    AgentState.IDLE: (
        "Hello! I can help you with our social media management platform. "
        "Ask about features, pricing, or let me know if you'd like to get started!"
    ),
    AgentState.INFO: (
        "I don't have specific information about that in my knowledge base. "
        "Is there anything else I can help with?"
    ),
    AgentState.HIGH_INTENT_DETECTED: "I'd love to help you get started! Could you share your name?",
    AgentState.COLLECTING_NAME: "What's your name?",
    AgentState.COLLECTING_EMAIL: "Thanks, {name}! What's your email address?",
    AgentState.COLLECTING_PLATFORM: (
        "Which platform do you use? We support YouTube, Instagram, TikTok, "
        "Twitter/X, Facebook, LinkedIn, and Snapchat."
    ),
    AgentState.READY_TO_EXECUTE: "I have your details — setting things up now!",
    AgentState.COMPLETED: (
        "You're all set, {name}! We've captured your details "
        "(email: {email}, platform: {platform}). "
        "Someone from our team will be in touch soon."
    ),
}

SYSTEM_PROMPT = """You are a friendly customer service assistant for a social media management platform.
Be natural and concise. Only state facts from context you've been given.

Current state: {state}
Collected data: {collected_data}
{context_section}"""


class ResponseGenerator:
    def __init__(self) -> None:
        self._llm: Optional[ChatOpenAI] = None

    def _ensure_llm(self) -> None:
        if self._llm is not None:
            return
        self._llm = ChatOpenAI(
            model=settings.llm_model, temperature=0.0,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
        )

    def get_fallback(self, state: StateObject) -> str:
        """Return a deterministic response for the current state."""
        template = FALLBACK_RESPONSES.get(state.current_state, "How can I help you?")
        return template.format(
            name=state.collected_data.name or "there",
            email=state.collected_data.email or "N/A",
            platform=state.collected_data.platform or "N/A",
        )

    async def generate(
        self, user_message: str, state: StateObject, rag_context: str = ""
    ) -> str:
        """Generate response via LLM. Falls back to deterministic on failure."""
        self._ensure_llm()

        collected = state.collected_data
        collected_str = f"name={collected.name}, email={collected.email}, platform={collected.platform}"
        context_section = f"Context:\n{rag_context}" if rag_context else ""

        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT.format(
                state=state.current_state.value,
                collected_data=collected_str,
                context_section=context_section,
            )),
            ("human", user_message),
        ])
        chain = prompt | self._llm

        try:
            result = await chain.ainvoke({})
            return result.content
        except Exception:
            return self.get_fallback(state)


response_generator = ResponseGenerator()
