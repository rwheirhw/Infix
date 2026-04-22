"""
RAG Pipeline — Retrieval-augmented generation.

Retrieves relevant context from ChromaDB, passes to LLM.
If no documents retrieved, returns a deterministic refusal.
"""

from __future__ import annotations

from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.config import settings
from app.rag.retriever import retrieve

NO_CONTEXT_RESPONSE = (
    "I don't have specific information about that in my knowledge base. "
    "Is there anything else I can help you with?"
)

RAG_SYSTEM_PROMPT = """You are a helpful customer service assistant.
Answer the user's question using ONLY the context below. Be friendly and clear.
If the context doesn't cover their question, say so honestly.

Context:
{context}"""


class RAGPipeline:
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

    async def query(self, question: str) -> str:
        self._ensure_llm()
        docs = retrieve(question)
        if not docs:
            return NO_CONTEXT_RESPONSE

        context = "\n\n".join(d.page_content for d in docs)

        prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            ("human", "{question}"),
        ])
        chain = prompt | self._llm | StrOutputParser()

        try:
            return await chain.ainvoke({"context": context, "question": question})
        except Exception:
            return NO_CONTEXT_RESPONSE

    def get_context_for_query(self, question: str) -> str:
        docs = retrieve(question)
        return "\n\n".join(d.page_content for d in docs) if docs else ""


rag_pipeline = RAGPipeline()
