"""
Retriever (§6.2).

Wraps ChromaDB as a LangChain retriever and provides a
simple `retrieve(query)` interface.
"""

from __future__ import annotations

import logging
from typing import Optional

from langchain_core.documents import Document

from app.config import settings, RAG_TOP_K

logger = logging.getLogger(__name__)

# We'll use a late import to avoid heavy dependencies at module level
_vectorstore = None


def _get_vectorstore():
    """Return the global vector store (lazy singleton)."""
    global _vectorstore
    return _vectorstore


def set_vectorstore(vs) -> None:
    """Set the global vector store (called at app startup)."""
    global _vectorstore
    _vectorstore = vs
    logger.info("Vector store initialised.")


def retrieve(query: str, top_k: int = RAG_TOP_K) -> list[Document]:
    """
    Retrieve the top-k most relevant documents for a query.

    Args:
        query: User query string.
        top_k: Number of results to return.

    Returns:
        List of relevant Document objects.
    """
    vs = _get_vectorstore()
    if vs is None:
        logger.warning("Vector store not initialised — returning empty.")
        return []

    try:
        results = vs.similarity_search(query, k=top_k)
        logger.info("Retrieved %d docs for query: %s", len(results), query[:80])
        return results
    except Exception as e:
        logger.error("Retrieval failed: %s", e)
        return []
