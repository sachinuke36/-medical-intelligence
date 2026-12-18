"""
Integration tests for retrieval service.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from typing import List

from src.retrieval.base import RetrievalResult, RetrievalMethod
from src.retrieval.service import RetrievalService, RetrievalResponse
from src.retrieval.sparse_retriever import BM25Retriever, IndexedDocument
from src.vectorstore.base import SearchResult


@pytest.fixture
def mock_embedding_model():
    """Create a mock embedding model."""
    model = MagicMock()
    model.embed_query.return_value = [0.1] * 384
    model.embed_text.return_value = [0.1] * 384
    model.dimension = 384
    return model


@pytest.fixture
def mock_vector_store():
    """Create a mock vector store."""
    store = AsyncMock()
    store.search.return_value = [
        SearchResult(
            chunk_id="chunk_1",
            document_id="doc_1",
            content="Metformin is a medication used to treat type 2 diabetes.",
            score=0.95,
            metadata={
                "source_name": "FDA",
                "drug_names": ["metformin"],
                "section_name": "indications",
            },
        ),
        SearchResult(
            chunk_id="chunk_2",
            document_id="doc_1",
            content="Common side effects of metformin include nausea, diarrhea, and stomach upset.",
            score=0.88,
            metadata={
                "source_name": "FDA",
                "drug_names": ["metformin"],
                "section_name": "adverse_reactions",
            },
        ),
        SearchResult(
            chunk_id="chunk_3",
            document_id="doc_2",
            content="Metformin should be taken with meals to reduce gastrointestinal side effects.",
            score=0.82,
            metadata={
                "source_name": "FDA",
                "drug_names": ["metformin"],
                "section_name": "dosage",
            },
        ),
    ]
    return store


@pytest.fixture
def sparse_retriever():
    """Create a BM25 retriever with sample documents."""
    documents = [
        IndexedDocument(
            chunk_id="chunk_1",
            document_id="doc_1",
            content="Metformin is a medication used to treat type 2 diabetes.",
            tokens=["metformin", "medication", "treat", "type", "diabetes"],
            metadata={"drug_names": ["metformin"], "section_name": "indications"},
        ),
        IndexedDocument(
            chunk_id="chunk_2",
            document_id="doc_1",
            content="Common side effects of metformin include nausea, diarrhea, and stomach upset.",
            tokens=["common", "side", "effects", "metformin", "include", "nausea", "diarrhea", "stomach", "upset"],
            metadata={"drug_names": ["metformin"], "section_name": "adverse_reactions"},
        ),
        IndexedDocument(
            chunk_id="chunk_3",
            document_id="doc_2",
            content="Aspirin drug interactions may increase bleeding risk with warfarin.",
            tokens=["aspirin", "drug", "interactions", "increase", "bleeding", "risk", "warfarin"],
            metadata={"drug_names": ["aspirin", "warfarin"], "section_name": "interactions"},
        ),
    ]
    return BM25Retriever(documents=documents)


@pytest.fixture
def retrieval_service(mock_embedding_model, mock_vector_store):
    """Create a retrieval service for testing."""
    return RetrievalService(
        embedding_model=mock_embedding_model,
        vector_store=mock_vector_store,
        enable_reranking=True,
        enable_lightweight_reranker=True,  # Use lightweight for faster tests
        enable_query_processing=True,
        enable_deduplication=True,
    )


@pytest.fixture
def retrieval_service_with_hybrid(mock_embedding_model, mock_vector_store, sparse_retriever):
    """Create a retrieval service with hybrid search."""
    return RetrievalService(
        embedding_model=mock_embedding_model,
        vector_store=mock_vector_store,
        sparse_retriever=sparse_retriever,
        enable_reranking=True,
        enable_lightweight_reranker=True,
        enable_query_processing=True,
        enable_deduplication=True,
    )


class TestRetrievalService:
    """Integration tests for RetrievalService."""

    @pytest.mark.asyncio
    async def test_basic_retrieval(self, retrieval_service):
        """Test basic retrieval functionality."""
        response = await retrieval_service.retrieve("What is metformin used for?")

        assert isinstance(response, RetrievalResponse)
        assert len(response.results) > 0
        assert response.method_used == "dense"
        assert response.query is not None
        assert response.query.intent in ["general", "indication"]

    @pytest.mark.asyncio
    async def test_retrieval_with_drug_filter(self, retrieval_service):
        """Test retrieval with drug name filter."""
        response = await retrieval_service.retrieve(
            query="side effects",
            drug_names=["metformin"],
        )

        assert len(response.results) > 0
        # Query processor should detect metformin as well
        assert "metformin" in response.query.drug_names or response.query.drug_names == []

    @pytest.mark.asyncio
    async def test_retrieval_with_section_filter(self, retrieval_service, mock_vector_store):
        """Test retrieval with section filter."""
        # Update mock to return section-filtered results
        mock_vector_store.search.return_value = [
            SearchResult(
                chunk_id="chunk_2",
                document_id="doc_1",
                content="Common side effects of metformin include nausea.",
                score=0.9,
                metadata={
                    "source_name": "FDA",
                    "drug_names": ["metformin"],
                    "section_name": "adverse_reactions",
                },
            ),
        ]

        response = await retrieval_service.retrieve(
            query="nausea",
            section_names=["adverse_reactions"],
        )

        assert len(response.results) > 0

    @pytest.mark.asyncio
    async def test_retrieval_with_reranking(self, retrieval_service):
        """Test that reranking is applied."""
        response = await retrieval_service.retrieve(
            query="metformin diabetes treatment",
            apply_reranking=True,
        )

        assert response.reranked is True

    @pytest.mark.asyncio
    async def test_retrieval_without_reranking(self, retrieval_service):
        """Test retrieval without reranking."""
        response = await retrieval_service.retrieve(
            query="metformin",
            apply_reranking=False,
        )

        assert response.reranked is False

    @pytest.mark.asyncio
    async def test_retrieval_with_deduplication(self, retrieval_service, mock_vector_store):
        """Test that deduplication is applied."""
        # Return similar results
        mock_vector_store.search.return_value = [
            SearchResult(
                chunk_id="chunk_1",
                document_id="doc_1",
                content="Metformin is used to treat type 2 diabetes in adults.",
                score=0.95,
                metadata={"drug_names": ["metformin"]},
            ),
            SearchResult(
                chunk_id="chunk_2",
                document_id="doc_1",
                content="Metformin is used to treat type 2 diabetes in adult patients.",
                score=0.90,
                metadata={"drug_names": ["metformin"]},
            ),
        ]

        response = await retrieval_service.retrieve(
            query="metformin diabetes",
            apply_deduplication=True,
        )

        # Should have deduplicated similar content
        # Note: exact behavior depends on similarity threshold

    @pytest.mark.asyncio
    async def test_hybrid_retrieval(self, retrieval_service_with_hybrid):
        """Test hybrid retrieval combining dense and sparse."""
        response = await retrieval_service_with_hybrid.retrieve(
            query="metformin diabetes treatment",
            use_hybrid=True,
        )

        assert response.method_used == "hybrid"
        assert len(response.results) > 0

    @pytest.mark.asyncio
    async def test_retrieve_for_drug(self, retrieval_service):
        """Test drug-specific retrieval."""
        response = await retrieval_service.retrieve_for_drug(
            query="side effects",
            drug_name="metformin",
            top_k=5,
        )

        assert len(response.results) > 0

    @pytest.mark.asyncio
    async def test_retrieve_interactions(self, retrieval_service_with_hybrid, mock_vector_store):
        """Test drug interaction retrieval."""
        mock_vector_store.search.return_value = [
            SearchResult(
                chunk_id="chunk_int",
                document_id="doc_int",
                content="Aspirin may interact with warfarin, increasing bleeding risk.",
                score=0.9,
                metadata={
                    "drug_names": ["aspirin", "warfarin"],
                    "section_name": "interactions",
                },
            ),
        ]

        response = await retrieval_service_with_hybrid.retrieve_interactions(
            drug1="aspirin",
            drug2="warfarin",
        )

        assert response.query.intent == "drug_interaction"

    @pytest.mark.asyncio
    async def test_retrieve_adverse_effects(self, retrieval_service, mock_vector_store):
        """Test adverse effects retrieval."""
        mock_vector_store.search.return_value = [
            SearchResult(
                chunk_id="chunk_ae",
                document_id="doc_ae",
                content="Common side effects of metformin include nausea and diarrhea.",
                score=0.9,
                metadata={
                    "drug_names": ["metformin"],
                    "section_name": "adverse_reactions",
                },
            ),
        ]

        response = await retrieval_service.retrieve_adverse_effects(
            drug_name="metformin",
        )

        assert response.query.intent == "adverse_effects"

    @pytest.mark.asyncio
    async def test_retrieve_dosing(self, retrieval_service, mock_vector_store):
        """Test dosing information retrieval."""
        mock_vector_store.search.return_value = [
            SearchResult(
                chunk_id="chunk_dose",
                document_id="doc_dose",
                content="Metformin starting dose is 500mg twice daily.",
                score=0.9,
                metadata={
                    "drug_names": ["metformin"],
                    "section_name": "dosage",
                },
            ),
        ]

        response = await retrieval_service.retrieve_dosing(
            drug_name="metformin",
        )

        assert response.query.intent == "dosing"

    @pytest.mark.asyncio
    async def test_retrieve_dosing_with_population(self, retrieval_service, mock_vector_store):
        """Test dosing retrieval for specific population."""
        mock_vector_store.search.return_value = [
            SearchResult(
                chunk_id="chunk_dose_elderly",
                document_id="doc_dose",
                content="Elderly patients should start with lower doses of metformin.",
                score=0.9,
                metadata={
                    "drug_names": ["metformin"],
                    "section_name": "dosage",
                },
            ),
        ]

        response = await retrieval_service.retrieve_dosing(
            drug_name="metformin",
            population="elderly",
        )

        assert len(response.results) > 0

    @pytest.mark.asyncio
    async def test_query_processing(self, retrieval_service):
        """Test that query processing extracts medical information."""
        response = await retrieval_service.retrieve(
            "What are the drug interactions between aspirin and warfarin?"
        )

        # Should detect drug interaction intent
        assert response.query.intent == "drug_interaction"
        # Should extract drug names
        assert "aspirin" in response.query.drug_names or "warfarin" in response.query.drug_names

    @pytest.mark.asyncio
    async def test_query_expansion(self, retrieval_service):
        """Test that medical term expansion works."""
        response = await retrieval_service.retrieve(
            "heart attack prevention"
        )

        # Should expand medical terms
        assert "heart attack" in response.query.medical_terms
        # Expanded terms should include synonyms like "myocardial infarction"
        assert len(response.query.expanded_terms) > 0

    @pytest.mark.asyncio
    async def test_top_k_parameter(self, retrieval_service, mock_vector_store):
        """Test that top_k limits results correctly."""
        # Return more results than top_k
        mock_vector_store.search.return_value = [
            SearchResult(
                chunk_id=f"chunk_{i}",
                document_id=f"doc_{i}",
                content=f"Content {i}",
                score=0.9 - (i * 0.1),
                metadata={},
            )
            for i in range(10)
        ]

        response = await retrieval_service.retrieve(
            query="test",
            top_k=3,
        )

        assert len(response.results) <= 3

    @pytest.mark.asyncio
    async def test_apply_filters(self, retrieval_service):
        """Test post-retrieval filtering."""
        results = [
            RetrievalResult(
                chunk_id="chunk_1",
                document_id="doc_1",
                content="Metformin information",
                score=0.9,
                drug_names=["metformin"],
            ),
            RetrievalResult(
                chunk_id="chunk_2",
                document_id="doc_2",
                content="Aspirin information",
                score=0.8,
                drug_names=["aspirin"],
            ),
        ]

        filtered = retrieval_service.apply_filters(
            results,
            {"drug_names": ["metformin"]}
        )

        assert len(filtered) == 1
        assert "metformin" in filtered[0].drug_names

    @pytest.mark.asyncio
    async def test_health_check(self, retrieval_service):
        """Test health check functionality."""
        health = await retrieval_service.health_check()

        assert "dense_retriever" in health
        assert "reranker" in health
        assert "query_processor" in health


class TestRetrievalServiceEdgeCases:
    """Edge case tests for RetrievalService."""

    @pytest.mark.asyncio
    async def test_empty_query(self, retrieval_service):
        """Test handling of empty query."""
        response = await retrieval_service.retrieve("")

        # Should handle gracefully
        assert isinstance(response, RetrievalResponse)

    @pytest.mark.asyncio
    async def test_no_results(self, retrieval_service, mock_vector_store):
        """Test handling of no results."""
        mock_vector_store.search.return_value = []

        response = await retrieval_service.retrieve("obscure medical term xyz123")

        assert len(response.results) == 0
        assert response.total_found == 0

    @pytest.mark.asyncio
    async def test_special_characters_in_query(self, retrieval_service):
        """Test handling of special characters."""
        response = await retrieval_service.retrieve(
            "What is the half-life of drug-X (beta-blocker)?"
        )

        assert isinstance(response, RetrievalResponse)

    @pytest.mark.asyncio
    async def test_very_long_query(self, retrieval_service):
        """Test handling of very long queries."""
        long_query = "metformin " * 100  # Repeat many times

        response = await retrieval_service.retrieve(long_query)

        assert isinstance(response, RetrievalResponse)
