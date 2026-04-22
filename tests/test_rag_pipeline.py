"""Tests for RAG pipeline — retrieval enforcement and knowledge loading."""

import pytest
from unittest.mock import patch
from langchain_core.documents import Document
from app.rag.pipeline import RAGPipeline, NO_CONTEXT_RESPONSE
from app.rag.knowledge_base import load_and_split, _flatten_to_text


class TestRAGEnforcement:
    @pytest.mark.asyncio
    async def test_empty_retrieval_returns_refusal(self):
        pipeline = RAGPipeline()
        with patch("app.rag.pipeline.retrieve", return_value=[]):
            result = await pipeline.query("How do I bake a cake?")
            assert result == NO_CONTEXT_RESPONSE

    def test_get_context_assembles_docs(self):
        pipeline = RAGPipeline()
        docs = [
            Document(page_content="Starter $29/mo.", metadata={}),
            Document(page_content="Pro $79/mo.", metadata={}),
        ]
        with patch("app.rag.pipeline.retrieve", return_value=docs):
            ctx = pipeline.get_context_for_query("pricing")
            assert "Starter $29/mo." in ctx
            assert "Pro $79/mo." in ctx

    def test_get_context_empty_returns_empty(self):
        pipeline = RAGPipeline()
        with patch("app.rag.pipeline.retrieve", return_value=[]):
            assert pipeline.get_context_for_query("x") == ""


class TestKnowledgeBaseLoading:
    def test_produces_chunks(self):
        chunks = load_and_split("./knowledge")
        assert len(chunks) > 0

    def test_all_sources_present(self):
        chunks = load_and_split("./knowledge")
        sources = {c.metadata["source"] for c in chunks}
        assert "pricing" in sources
        assert "features" in sources
        assert "policies" in sources

    def test_chunks_contain_real_data(self):
        chunks = load_and_split("./knowledge")
        text = " ".join(c.page_content for c in chunks)
        assert "29" in text
        assert "refund" in text.lower()

    def test_nonexistent_dir_returns_empty(self):
        assert load_and_split("./nonexistent") == []


class TestFlattenToText:
    def test_string(self):
        assert _flatten_to_text("hello", "k") == "k: hello"

    def test_dict(self):
        r = _flatten_to_text({"a": "1", "b": "2"})
        assert "a: 1" in r and "b: 2" in r

    def test_list(self):
        r = _flatten_to_text(["x", "y"], "items")
        assert "x" in r and "y" in r

    def test_nested(self):
        r = _flatten_to_text({"o": {"i": "v"}})
        assert "v" in r
