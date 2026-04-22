"""
Entity Extraction — LLM extraction + strict validation + merge.
"""

from __future__ import annotations

import re
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from app.config import settings, VALID_PLATFORMS
from app.models.intents import ExtractedEntities
from app.models.state import CollectedData

EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")

NAME_BLACKLIST: set[str] = {
    "not", "none", "null", "n/a", "na", "no", "yes", "maybe",
    "idk", "unknown", "hi", "hello", "hey", "thanks", "bye", "ok", "okay",
}

PLATFORM_ALIASES: dict[str, str] = {
    "youtube": "youtube", "yt": "youtube",
    "instagram": "instagram", "insta": "instagram", "ig": "instagram",
    "tiktok": "tiktok", "tik tok": "tiktok",
    "twitter": "twitter", "x": "x", "twitter/x": "twitter",
    "facebook": "facebook", "fb": "facebook",
    "linkedin": "linkedin",
    "snapchat": "snapchat", "snap": "snapchat",
}

EXTRACT_SYSTEM_PROMPT = """You are an entity extractor. Extract ONLY explicitly stated values:
- name: User's actual personal name
- email: A valid email address explicitly provided
- platform: Social media platform (YouTube, Instagram, TikTok, Twitter, X, Facebook, LinkedIn, Snapchat)

If unsure, set to null. Respond ONLY with JSON: {{"name": null, "email": null, "platform": null}}"""

EXTRACT_USER_PROMPT = """Message: {message}\nExtract entities:"""


class EntityExtractor:
    def __init__(self) -> None:
        self._llm: Optional[ChatOpenAI] = None
        self._chain = None

    def _ensure_llm(self) -> None:
        if self._llm is not None:
            return
        self._llm = ChatOpenAI(
            model=settings.llm_model, temperature=0.0,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", EXTRACT_SYSTEM_PROMPT),
            ("human", EXTRACT_USER_PROMPT),
        ])
        self._chain = prompt | self._llm | JsonOutputParser()

    @staticmethod
    def _validate_name(raw: object) -> Optional[str]:
        if not isinstance(raw, str):
            return None
        name = raw.strip()
        if not name or len(name) < 2 or len(name) > 100:
            return None
        if name.lower() in NAME_BLACKLIST:
            return None
        if "@" in name or name.isdigit():
            return None
        return name

    @staticmethod
    def _validate_email(raw: object) -> Optional[str]:
        if not isinstance(raw, str):
            return None
        email = raw.strip().lower()
        return email if EMAIL_REGEX.match(email) else None

    @staticmethod
    def _validate_platform(raw: object) -> Optional[str]:
        if not isinstance(raw, str):
            return None
        p = raw.strip().lower()
        canonical = PLATFORM_ALIASES.get(p)
        if canonical:
            return canonical
        return p if p in VALID_PLATFORMS else None

    async def extract(self, message: str) -> ExtractedEntities:
        self._ensure_llm()
        try:
            raw = await self._chain.ainvoke({"message": message})
            return ExtractedEntities(
                name=self._validate_name(raw.get("name")),
                email=self._validate_email(raw.get("email")),
                platform=self._validate_platform(raw.get("platform")),
            )
        except Exception:
            return ExtractedEntities()

    @staticmethod
    def merge(existing: CollectedData, new_entities: ExtractedEntities) -> CollectedData:
        """Only non-None validated values overwrite existing."""
        return CollectedData(
            name=new_entities.name if new_entities.name is not None else existing.name,
            email=new_entities.email if new_entities.email is not None else existing.email,
            platform=new_entities.platform if new_entities.platform is not None else existing.platform,
        )


entity_extractor = EntityExtractor()
