"""
Tests for AAROGYA-DHRUVA RAG Pipeline
======================================
Tests the keyword-based offline RAG retrieval.
Does NOT require sentence-transformers or FAISS (tests the API fallback).

Run:
    pytest tests/test_rag.py -v
"""

import pytest
from api.app import rag_retrieve, RAG_KB


class TestRAGRetrieval:
    """Test offline keyword-based RAG retrieval."""

    def test_returns_list(self):
        results = rag_retrieve("BP headache")
        assert isinstance(results, list)

    def test_returns_k_results(self):
        results = rag_retrieve("anemia hemoglobin", k=2)
        assert len(results) <= 2

    def test_bp_query_returns_relevant(self):
        results = rag_retrieve("high BP 150/95 headache 28 weeks")
        # Should prioritize preeclampsia-related chunks
        combined = " ".join(results).lower()
        assert "bp" in combined or "preeclampsia" in combined or "140" in combined

    def test_anemia_query_returns_relevant(self):
        results = rag_retrieve("hemoglobin 7 anemia fatigue")
        combined = " ".join(results).lower()
        assert "anemia" in combined or "hb" in combined

    def test_bleeding_query(self):
        results = rag_retrieve("vaginal bleeding 30 weeks")
        combined = " ".join(results).lower()
        assert "bleeding" in combined or "danger" in combined

    def test_empty_query(self):
        results = rag_retrieve("")
        assert isinstance(results, list)

    def test_kannada_compatible(self):
        """RAG should handle mixed-language queries gracefully."""
        results = rag_retrieve("BP 140 ತಲೆನೋವು headache")
        assert isinstance(results, list)
        assert len(results) > 0

    def test_rag_kb_has_minimum_chunks(self):
        """Knowledge base should have meaningful content."""
        assert len(RAG_KB) >= 4
        for chunk in RAG_KB:
            assert len(chunk) > 20  # Each chunk should have minimum character length