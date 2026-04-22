"""
Knowledge Base (§6.1).

Loads JSON knowledge files, splits into chunks, embeds, and
stores in ChromaDB for retrieval.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings, RAG_CHUNK_SIZE, RAG_CHUNK_OVERLAP

logger = logging.getLogger(__name__)


def _load_json_documents(knowledge_dir: str) -> list[Document]:
    """
    Load all JSON files from the knowledge directory.

    Each top-level key becomes a document with metadata
    indicating the source file and section.
    """
    docs: list[Document] = []
    base = Path(knowledge_dir)

    if not base.exists():
        logger.warning("Knowledge directory not found: %s", knowledge_dir)
        return docs

    for json_file in base.glob("*.json"):
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
            source = json_file.stem  # e.g. "pricing", "features"

            if isinstance(data, dict):
                for section, content in data.items():
                    text = _flatten_to_text(content, section)
                    docs.append(Document(
                        page_content=text,
                        metadata={"source": source, "section": section},
                    ))
            elif isinstance(data, list):
                for i, item in enumerate(data):
                    text = _flatten_to_text(item, f"item_{i}")
                    docs.append(Document(
                        page_content=text,
                        metadata={"source": source, "section": f"item_{i}"},
                    ))
            else:
                docs.append(Document(
                    page_content=str(data),
                    metadata={"source": source, "section": "root"},
                ))

            logger.info("Loaded %s: %d sections", json_file.name, len(docs))
        except Exception as e:
            logger.error("Failed to load %s: %s", json_file, e)

    return docs


def _flatten_to_text(obj: object, prefix: str = "") -> str:
    """Recursively flatten a JSON object into readable text."""
    if isinstance(obj, str):
        return f"{prefix}: {obj}" if prefix else obj
    if isinstance(obj, (int, float, bool)):
        return f"{prefix}: {obj}" if prefix else str(obj)
    if isinstance(obj, list):
        items = [_flatten_to_text(item, "") for item in obj]
        body = "\n- ".join(items)
        return f"{prefix}:\n- {body}" if prefix else f"- {body}"
    if isinstance(obj, dict):
        lines = []
        for k, v in obj.items():
            full_key = f"{prefix} > {k}" if prefix else k
            lines.append(_flatten_to_text(v, full_key))
        return "\n".join(lines)
    return str(obj)


def load_and_split(
    knowledge_dir: Optional[str] = None,
) -> list[Document]:
    """
    Load knowledge base JSON files and split into chunks.

    Returns:
        List of Document chunks ready for embedding.
    """
    kdir = knowledge_dir or settings.knowledge_dir
    raw_docs = _load_json_documents(kdir)

    if not raw_docs:
        logger.warning("No knowledge documents loaded.")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=RAG_CHUNK_SIZE,
        chunk_overlap=RAG_CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(raw_docs)
    logger.info(
        "Knowledge base: %d raw docs → %d chunks", len(raw_docs), len(chunks)
    )
    return chunks
