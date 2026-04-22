"""
Configuration — Settings, constants, environment variables.
"""

import os
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    openrouter_base_url: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    llm_model: str = "openai/gpt-4o-mini"
    llm_temperature: float = 0.0
    confidence_threshold: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.6"))
    max_history_messages: int = int(os.getenv("MAX_HISTORY_MESSAGES", "10"))
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    knowledge_dir: str = os.getenv("KNOWLEDGE_DIR", "./knowledge")

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()

VALID_PLATFORMS: set[str] = {
    "youtube", "instagram", "tiktok", "twitter",
    "x", "facebook", "linkedin", "snapchat",
}

HIGH_INTENT_KEYWORDS: list[str] = [
    "buy", "subscribe", "try", "sign up", "signup", "purchase",
    "get started", "start", "register", "join", "enroll",
    "interested", "pricing", "demo", "trial", "free trial",
]

RAG_CHUNK_SIZE: int = 500
RAG_CHUNK_OVERLAP: int = 50
RAG_TOP_K: int = 3
