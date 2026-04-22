"""
FastAPI Application — Entry point.

Routes:
  POST /chat           — Process message through pipeline
  GET  /session/{id}   — Inspect session state
  DELETE /session/{id} — Reset session
  GET  /health         — Health check
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.config import settings
from app.engine.decision_engine import decision_engine
from app.engine.session_manager import session_manager
from app.tools.lead_capture import reset_execution_tracking

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize knowledge base on startup."""
    logger.info("Initializing knowledge base...")
    try:
        from app.rag.knowledge_base import load_and_split
        from app.rag.retriever import set_vectorstore
        from langchain_chroma import Chroma
        from langchain_community.embeddings import HuggingFaceEmbeddings

        chunks = load_and_split()
        if chunks:
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory=settings.chroma_persist_dir,
            )
            set_vectorstore(vectorstore)
            logger.info("Knowledge base ready: %d chunks", len(chunks))
    except Exception as e:
        logger.error("Knowledge base init failed: %s", e)
    yield


app = FastAPI(
    title="State Machine Agent",
    description="Deterministic state machine orchestrating LLM-based conversation",
    version="1.0.0",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    response: str
    state: str
    previous_state: str
    collected_data: dict
    intent: str
    confidence: float


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    result = await decision_engine.process_message(req.session_id, req.message)
    return ChatResponse(**result)


@app.get("/session/{session_id}")
async def get_session(session_id: str):
    state = session_manager.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return state.model_dump(mode="json")


@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    deleted = session_manager.delete(session_id)
    reset_execution_tracking(session_id)
    return {"deleted": deleted, "session_id": session_id}


@app.get("/health")
async def health():
    return {"status": "ok", "sessions": len(session_manager.list_sessions())}
