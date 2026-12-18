"""
Tests for retrieval components.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from typing import List

from src.retrieval.base import (
    RetrievalMethod,
    RetrievalQuery,
    RetrievalResult,
    RetrieverConfig,
)
from src.retrieval.query_processor import QueryProcessor, ProcessedQuery
from src.retrieval.filters import (
    FilterOperator,
    MetadataFilter,
    FilterGroup,
    ResultFilter,
    ResultDeduplicator,
    ResultGrouper,
)
from src.retrieval.sparse_retriever import BM25Retriever, IndexedDocument
from src.retrieval.reranker import LightweightReranker


# Fixtures
@pytest.fixture
def sample_results() -> List[RetrievalResult]:
    """Create sample retrieval results for testing."""
    return [
        RetrievalResult(
            chunk_id="chunk_1",
            document_id="doc_1",
            content="Metformin is used to treat type 2 diabetes. It helps control blood sugar levels.",
            score=0.95,
            method=RetrievalMethod.DENSE,
            source_name="FDA",
            section_name="indications",
            drug_names=["metformin"],
            category="indications",
        ),
        RetrievalResult(
            chunk_id="chunk_2",
            document_id="doc_1",
            content="Common side effects of metformin include nausea, diarrhea, and stomach upset.",
            score=0.88,
            method=RetrievalMethod.DENSE,
            source_name="FDA",
            section_name="adverse_reactions",
            drug_names=["metformin"],
            category="adverse_effects",
        ),
        RetrievalResult(
            chunk_id="chunk_3",
            document_id="doc_2",
            content="Aspirin may interact with warfarin, increasing bleeding risk.",
            score=0.82,
            method=RetrievalMethod.DENSE,
            source_name="DailyMed",
            section_name="interactions",
            drug_names=["aspirin", "warfarin"],
            category="interactions",
        ),
        RetrievalResult(
            chunk_id="chunk_4",
            document_id="doc_3",
            content="Metformin dosage should be adjusted in patients with renal impairment.",
            score=0.75,
            method=RetrievalMethod.DENSE,
            source_name="FDA",
            section_name="dosage",
            drug_names=["metformin"],
            category="dosing",
        ),
    ]


@pytest.fixture
def query_processor() -> QueryProcessor:
    """Create a query processor for testing."""
    return QueryProcessor(
        enable_expansion=True,
        max_expansions=3,
        known_drugs={"metformin", "aspirin", "warfarin", "lisinopril"},
    )


@pytest.fixture
def bm25_retriever() -> BM25Retriever:
    """Create a BM25 retriever with sample documents."""
    documents = [
        IndexedDocument(
            chunk_id="chunk_1",
            document_id="doc_1",
            content="Metformin is used for diabetes treatment.",
            tokens=["metformin", "diabetes", "treatment"],
            metadata={"drug_names": ["metformin"], "section_name": "indications"},
        ),
        IndexedDocument(
            chunk_id="chunk_2",
            document_id="doc_1",
            content="Metformin side effects include nausea.",
            tokens=["metformin", "side", "effects", "nausea"],
            metadata={"drug_names": ["metformin"], "section_name": "adverse_reactions"},
        ),
        IndexedDocument(
            chunk_id="chunk_3",
            document_id="doc_2",
            content="Aspirin drug interactions with warfarin.",
            tokens=["aspirin", "drug", "interactions", "warfarin"],
            metadata={"drug_names": ["aspirin", "warfarin"], "section_name": "interactions"},
        ),
    ]
    return BM25Retriever(documents=documents)


# RetrievalQuery Tests
class TestRetrievalQuery:
    """Tests for RetrievalQuery."""

    def test_basic_query(self):
        """Test basic query creation."""
        query = RetrievalQuery(text="What is metformin used for?", top_k=10)
        assert query.text == "What is metformin used for?"
        assert query.top_k == 10
        assert query.has_filters() is False

    def test_query_with_filters(self):
        """Test query with filters."""
        query = RetrievalQuery(
            text="side effects",
            top_k=5,
            drug_names=["metformin"],
            categories=["adverse_effects"],
        )
        assert query.has_filters() is True
        assert query.drug_names == ["metformin"]
        assert query.categories == ["adverse_effects"]

    def test_get_search_text(self):
        """Test search text retrieval."""
        query = RetrievalQuery(
            text="original query",
            processed_text="processed expanded query",
        )
        assert query.get_search_text() == "processed expanded query"

        query_no_processed = RetrievalQuery(text="original query")
        assert query_no_processed.get_search_text() == "original query"


# RetrievalResult Tests
class TestRetrievalResult:
    """Tests for RetrievalResult."""

    def test_basic_result(self):
        """Test basic result creation."""
        result = RetrievalResult(
            chunk_id="chunk_1",
            document_id="doc_1",
            content="Test content",
            score=0.95,
        )
        assert result.chunk_id == "chunk_1"
        assert result.score == 0.95
        assert result.method == RetrievalMethod.DENSE

    def test_result_from_metadata(self):
        """Test that metadata is extracted into fields."""
        result = RetrievalResult(
            chunk_id="chunk_1",
            document_id="doc_1",
            content="Test content",
            score=0.95,
            metadata={
                "source_name": "FDA",
                "drug_names": ["metformin"],
                "section_name": "indications",
            },
        )
        assert result.source_name == "FDA"
        assert result.drug_names == ["metformin"]
        assert result.section_name == "indications"


# QueryProcessor Tests
class TestQueryProcessor:
    """Tests for QueryProcessor."""

    def test_process_basic_query(self, query_processor):
        """Test processing a basic query."""
        result = query_processor.process("What is metformin used for?")

        assert isinstance(result, ProcessedQuery)
        assert result.original == "What is metformin used for?"
        assert "metformin" in result.processed.lower()

    def test_drug_extraction(self, query_processor):
        """Test drug name extraction."""
        result = query_processor.process("Can I take aspirin with warfarin?")

        assert "aspirin" in result.drug_names
        assert "warfarin" in result.drug_names

    def test_intent_classification_interaction(self, query_processor):
        """Test intent classification for drug interactions."""
        result = query_processor.process("drug interaction between aspirin and warfarin")

        assert result.intent == "drug_interaction"

    def test_intent_classification_adverse_effects(self, query_processor):
        """Test intent classification for adverse effects."""
        result = query_processor.process("what are the side effects of metformin")

        assert result.intent == "adverse_effects"

    def test_intent_classification_dosing(self, query_processor):
        """Test intent classification for dosing."""
        result = query_processor.process("what is the maximum dose of aspirin")

        assert result.intent == "dosing"

    def test_intent_classification_contraindications(self, query_processor):
        """Test intent classification for contraindications."""
        result = query_processor.process("who should not take warfarin")

        assert result.intent == "contraindications"

    def test_query_expansion(self, query_processor):
        """Test query expansion with medical synonyms."""
        result = query_processor.process("heart attack prevention with aspirin")

        # Should expand "heart attack" to include "myocardial infarction"
        assert "heart attack" in result.medical_terms
        assert len(result.expanded_terms) > 0

    def test_to_retrieval_query(self, query_processor):
        """Test conversion to RetrievalQuery."""
        retrieval_query = query_processor.to_retrieval_query(
            "What is metformin used for?",
            top_k=5,
        )

        assert isinstance(retrieval_query, RetrievalQuery)
        assert retrieval_query.top_k == 5
        assert retrieval_query.text == "What is metformin used for?"


# MetadataFilter Tests
class TestMetadataFilter:
    """Tests for MetadataFilter."""

    def test_equals_operator(self):
        """Test EQUALS operator."""
        filter_ = MetadataFilter(
            field="source_name",
            operator=FilterOperator.EQUALS,
            value="FDA",
        )

        assert filter_.matches({"source_name": "FDA"}) is True
        assert filter_.matches({"source_name": "DailyMed"}) is False
        assert filter_.matches({}) is False

    def test_not_equals_operator(self):
        """Test NOT_EQUALS operator."""
        filter_ = MetadataFilter(
            field="category",
            operator=FilterOperator.NOT_EQUALS,
            value="interactions",
        )

        assert filter_.matches({"category": "indications"}) is True
        assert filter_.matches({"category": "interactions"}) is False

    def test_in_operator(self):
        """Test IN operator."""
        filter_ = MetadataFilter(
            field="source_name",
            operator=FilterOperator.IN,
            value=["FDA", "DailyMed"],
        )

        assert filter_.matches({"source_name": "FDA"}) is True
        assert filter_.matches({"source_name": "DailyMed"}) is True
        assert filter_.matches({"source_name": "Other"}) is False

    def test_contains_operator_array(self):
        """Test CONTAINS operator with array field."""
        filter_ = MetadataFilter(
            field="drug_names",
            operator=FilterOperator.CONTAINS,
            value="metformin",
        )

        assert filter_.matches({"drug_names": ["metformin", "aspirin"]}) is True
        assert filter_.matches({"drug_names": ["aspirin"]}) is False

    def test_contains_operator_string(self):
        """Test CONTAINS operator with string field."""
        filter_ = MetadataFilter(
            field="content",
            operator=FilterOperator.CONTAINS,
            value="diabetes",
        )

        assert filter_.matches({"content": "Treatment for diabetes"}) is True
        assert filter_.matches({"content": "Blood pressure medication"}) is False

    def test_exists_operator(self):
        """Test EXISTS operator."""
        filter_ = MetadataFilter(
            field="page_number",
            operator=FilterOperator.EXISTS,
            value=None,
        )

        assert filter_.matches({"page_number": 5}) is True
        assert filter_.matches({"page_number": None}) is False
        assert filter_.matches({}) is False

    def test_greater_than_operator(self):
        """Test GREATER_THAN operator."""
        filter_ = MetadataFilter(
            field="score",
            operator=FilterOperator.GREATER_THAN,
            value=0.5,
        )

        assert filter_.matches({"score": 0.8}) is True
        assert filter_.matches({"score": 0.5}) is False
        assert filter_.matches({"score": 0.3}) is False


# FilterGroup Tests
class TestFilterGroup:
    """Tests for FilterGroup."""

    def test_and_group(self):
        """Test AND filter group."""
        group = FilterGroup(operator="AND")
        group.add_filter("source_name", FilterOperator.EQUALS, "FDA")
        group.add_filter("category", FilterOperator.EQUALS, "indications")

        assert group.matches({"source_name": "FDA", "category": "indications"}) is True
        assert group.matches({"source_name": "FDA", "category": "warnings"}) is False
        assert group.matches({"source_name": "DailyMed", "category": "indications"}) is False

    def test_or_group(self):
        """Test OR filter group."""
        group = FilterGroup(operator="OR")
        group.add_filter("category", FilterOperator.EQUALS, "interactions")
        group.add_filter("category", FilterOperator.EQUALS, "warnings")

        assert group.matches({"category": "interactions"}) is True
        assert group.matches({"category": "warnings"}) is True
        assert group.matches({"category": "indications"}) is False

    def test_empty_group(self):
        """Test empty filter group matches everything."""
        group = FilterGroup()
        assert group.matches({"any": "value"}) is True


# ResultFilter Tests
class TestResultFilter:
    """Tests for ResultFilter."""

    def test_score_threshold(self, sample_results):
        """Test score threshold filtering."""
        filter_ = ResultFilter()
        filter_.add_score_threshold(0.85)

        filtered = filter_.apply(sample_results)

        assert len(filtered) == 2
        assert all(r.score >= 0.85 for r in filtered)

    def test_drug_filter(self, sample_results):
        """Test drug name filtering."""
        filter_ = ResultFilter()
        filter_.add_drug_filter(["aspirin"])

        filtered = filter_.apply(sample_results)

        assert len(filtered) == 1
        assert "aspirin" in filtered[0].drug_names

    def test_source_filter(self, sample_results):
        """Test source name filtering."""
        filter_ = ResultFilter()
        filter_.add_source_filter(["FDA"])

        filtered = filter_.apply(sample_results)

        assert len(filtered) == 3
        assert all(r.source_name == "FDA" for r in filtered)

    def test_section_filter(self, sample_results):
        """Test section name filtering."""
        filter_ = ResultFilter()
        filter_.add_section_filter(["adverse"])  # Partial match

        filtered = filter_.apply(sample_results)

        assert len(filtered) == 1
        assert "adverse" in filtered[0].section_name.lower()

    def test_combined_filters(self, sample_results):
        """Test multiple filters combined."""
        filter_ = ResultFilter()
        filter_.add_drug_filter(["metformin"])
        filter_.add_score_threshold(0.8)

        filtered = filter_.apply(sample_results)

        assert len(filtered) == 2
        assert all("metformin" in r.drug_names for r in filtered)
        assert all(r.score >= 0.8 for r in filtered)


# ResultDeduplicator Tests
class TestResultDeduplicator:
    """Tests for ResultDeduplicator."""

    def test_deduplicate_similar(self):
        """Test deduplication of similar content."""
        results = [
            RetrievalResult(
                chunk_id="chunk_1",
                document_id="doc_1",
                content="Metformin is used to treat type 2 diabetes in adults.",
                score=0.95,
            ),
            RetrievalResult(
                chunk_id="chunk_2",
                document_id="doc_1",
                content="Metformin is used to treat type 2 diabetes in adult patients.",
                score=0.90,
            ),
            RetrievalResult(
                chunk_id="chunk_3",
                document_id="doc_2",
                content="Aspirin is used for pain relief.",
                score=0.85,
            ),
        ]

        deduplicator = ResultDeduplicator(similarity_threshold=0.8)
        deduplicated = deduplicator.deduplicate(results)

        # First two are similar, should keep higher scored one
        assert len(deduplicated) == 2
        assert deduplicated[0].chunk_id == "chunk_1"  # Higher score
        assert deduplicated[1].chunk_id == "chunk_3"

    def test_deduplicate_different(self):
        """Test that different content is not deduplicated."""
        results = [
            RetrievalResult(
                chunk_id="chunk_1",
                document_id="doc_1",
                content="Metformin treats diabetes.",
                score=0.95,
            ),
            RetrievalResult(
                chunk_id="chunk_2",
                document_id="doc_2",
                content="Aspirin reduces pain and inflammation.",
                score=0.90,
            ),
        ]

        deduplicator = ResultDeduplicator(similarity_threshold=0.9)
        deduplicated = deduplicator.deduplicate(results)

        assert len(deduplicated) == 2


# ResultGrouper Tests
class TestResultGrouper:
    """Tests for ResultGrouper."""

    def test_group_by_document(self, sample_results):
        """Test grouping by document ID."""
        groups = ResultGrouper.group_by_document(sample_results)

        assert "doc_1" in groups
        assert "doc_2" in groups
        assert "doc_3" in groups
        assert len(groups["doc_1"]) == 2
        assert len(groups["doc_2"]) == 1

    def test_group_by_drug(self, sample_results):
        """Test grouping by drug name."""
        groups = ResultGrouper.group_by_drug(sample_results)

        assert "metformin" in groups
        assert "aspirin" in groups
        assert "warfarin" in groups
        assert len(groups["metformin"]) == 3

    def test_group_by_section(self, sample_results):
        """Test grouping by section name."""
        groups = ResultGrouper.group_by_section(sample_results)

        assert "indications" in groups
        assert "adverse_reactions" in groups
        assert "interactions" in groups

    def test_group_by_source(self, sample_results):
        """Test grouping by source name."""
        groups = ResultGrouper.group_by_source(sample_results)

        assert "FDA" in groups
        assert "DailyMed" in groups
        assert len(groups["FDA"]) == 3


# BM25Retriever Tests
class TestBM25Retriever:
    """Tests for BM25Retriever."""

    def test_tokenize(self, bm25_retriever):
        """Test text tokenization."""
        tokens = bm25_retriever.tokenize("What is metformin used for?")

        assert "metformin" in tokens
        # Stopwords should be removed
        assert "what" not in tokens
        assert "for" not in tokens

    def test_tokenize_medical_stopwords(self, bm25_retriever):
        """Test that medical stopwords are removed."""
        tokens = bm25_retriever.tokenize("The patient takes metformin tablets daily")

        assert "metformin" in tokens
        # Medical stopwords removed
        assert "patient" not in tokens
        assert "tablets" not in tokens
        assert "daily" not in tokens

    @pytest.mark.asyncio
    async def test_retrieve(self, bm25_retriever):
        """Test BM25 retrieval."""
        query = RetrievalQuery(text="metformin diabetes", top_k=5)
        results = await bm25_retriever.retrieve(query)

        assert len(results) > 0
        assert results[0].method == RetrievalMethod.SPARSE
        # Should find metformin-related documents
        assert any("metformin" in r.content.lower() for r in results)

    def test_get_document_frequency(self, bm25_retriever):
        """Test document frequency calculation."""
        df = bm25_retriever.get_document_frequency("metformin")
        assert df == 2  # Present in 2 documents

        df = bm25_retriever.get_document_frequency("warfarin")
        assert df == 1  # Present in 1 document

    def test_get_term_importance(self, bm25_retriever):
        """Test term importance (IDF) calculation."""
        # Rare term should have higher importance
        importance_rare = bm25_retriever.get_term_importance("warfarin")
        importance_common = bm25_retriever.get_term_importance("metformin")

        assert importance_rare > importance_common


# LightweightReranker Tests
class TestLightweightReranker:
    """Tests for LightweightReranker."""

    def test_rerank_exact_match_boost(self, sample_results):
        """Test that exact phrase matches get boosted."""
        reranker = LightweightReranker()

        # Create results where one has exact match
        results = [
            RetrievalResult(
                chunk_id="chunk_1",
                document_id="doc_1",
                content="Information about medications",
                score=0.9,
            ),
            RetrievalResult(
                chunk_id="chunk_2",
                document_id="doc_2",
                content="metformin side effects include nausea",
                score=0.85,
            ),
        ]

        reranked = reranker.rerank("metformin side effects", results)

        # Result with exact match should be first
        assert reranked[0].chunk_id == "chunk_2"

    def test_rerank_drug_match_boost(self):
        """Test that drug name matches get boosted."""
        reranker = LightweightReranker()

        results = [
            RetrievalResult(
                chunk_id="chunk_1",
                document_id="doc_1",
                content="General medication information",
                score=0.9,
                drug_names=[],
            ),
            RetrievalResult(
                chunk_id="chunk_2",
                document_id="doc_2",
                content="Drug details",
                score=0.85,
                drug_names=["metformin"],
            ),
        ]

        reranked = reranker.rerank("metformin dosage", results)

        # Result with drug match should be boosted
        assert reranked[0].chunk_id == "chunk_2"

    def test_rerank_top_k(self, sample_results):
        """Test top_k limiting in reranking."""
        reranker = LightweightReranker()

        reranked = reranker.rerank("metformin", sample_results, top_k=2)

        assert len(reranked) == 2


# RetrieverConfig Tests
class TestRetrieverConfig:
    """Tests for RetrieverConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = RetrieverConfig()

        assert config.top_k == 10
        assert config.enable_reranking is True
        assert config.rerank_top_k == 5
        assert config.hybrid_alpha == 0.5

    def test_custom_config(self):
        """Test custom configuration."""
        config = RetrieverConfig(
            top_k=20,
            score_threshold=0.5,
            enable_reranking=False,
            rerank_top_k=10,
            hybrid_alpha=0.7,
        )

        assert config.top_k == 20
        assert config.score_threshold == 0.5
        assert config.enable_reranking is False
        assert config.rerank_top_k == 10
        assert config.hybrid_alpha == 0.7
