"""
Tests for agent components.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime

from src.agents.base import (
    AgentType,
    Citation,
    AgentState,
    AgentResponse,
    AgentConfig,
)
from src.agents.medical_literature import (
    MedicalLiteratureAgent,
    LiteratureQuery,
    LiteratureResponse,
)
from src.llm.base import LLMResponse, Message
from src.retrieval.base import RetrievalResult, RetrievalMethod
from src.retrieval.service import RetrievalResponse
from src.retrieval.query_processor import ProcessedQuery


# Fixtures
@pytest.fixture
def mock_llm():
    """Create a mock LLM."""
    llm = AsyncMock()
    llm.generate.return_value = LLMResponse(
        content="Metformin is a medication used to treat type 2 diabetes. It works by decreasing glucose production in the liver. [Source: FDA, Section: indications]",
        model="llama-3.3-70b-versatile",
        usage={"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
    )
    return llm


@pytest.fixture
def mock_retrieval_service():
    """Create a mock retrieval service."""
    service = AsyncMock()
    service.retrieve.return_value = RetrievalResponse(
        results=[
            RetrievalResult(
                chunk_id="chunk_1",
                document_id="doc_1",
                content="Metformin is indicated for the treatment of type 2 diabetes mellitus.",
                score=0.95,
                method=RetrievalMethod.HYBRID,
                source_name="FDA",
                section_name="indications",
                drug_names=["metformin"],
            ),
            RetrievalResult(
                chunk_id="chunk_2",
                document_id="doc_1",
                content="Common side effects include nausea, diarrhea, and stomach upset.",
                score=0.88,
                method=RetrievalMethod.HYBRID,
                source_name="FDA",
                section_name="adverse_reactions",
                drug_names=["metformin"],
            ),
        ],
        query=ProcessedQuery(
            original="What is metformin?",
            processed="metformin",
            drug_names=["metformin"],
            medical_terms=[],
            intent="indication",
            expanded_terms=[],
            filters={},
        ),
        total_found=2,
        method_used="hybrid",
        reranked=True,
        deduplicated=False,
    )
    service.health_check.return_value = {"dense_retriever": True}
    return service


@pytest.fixture
def mock_query_processor():
    """Create a mock query processor."""
    processor = MagicMock()
    processor.process.return_value = ProcessedQuery(
        original="What is metformin used for?",
        processed="metformin indications",
        drug_names=["metformin"],
        medical_terms=["diabetes"],
        intent="indication",
        expanded_terms=["type 2 diabetes", "hyperglycemia"],
        filters={"categories": ["indications"]},
    )
    return processor


@pytest.fixture
def literature_agent(mock_llm, mock_retrieval_service, mock_query_processor):
    """Create a literature agent for testing."""
    return MedicalLiteratureAgent(
        llm=mock_llm,
        retrieval_service=mock_retrieval_service,
        query_processor=mock_query_processor,
        config=AgentConfig(include_disclaimer=False),
    )


# Citation Tests
class TestCitation:
    """Tests for Citation class."""

    def test_basic_citation(self):
        """Test creating a basic citation."""
        citation = Citation(
            source_name="FDA",
            section_name="indications",
            drug_names=["metformin"],
        )

        assert citation.source_name == "FDA"
        assert citation.section_name == "indications"
        assert "metformin" in citation.drug_names

    def test_format_citation(self):
        """Test formatting citation as string."""
        citation = Citation(
            source_name="FDA",
            section_name="warnings",
            drug_names=["aspirin", "warfarin"],
        )

        formatted = citation.format()

        assert "FDA" in formatted
        assert "warnings" in formatted
        assert "aspirin" in formatted

    def test_to_dict(self):
        """Test converting citation to dictionary."""
        citation = Citation(
            source_name="DailyMed",
            section_name="dosage",
            document_id="doc_123",
            relevance_score=0.95,
        )

        result = citation.to_dict()

        assert result["source_name"] == "DailyMed"
        assert result["section_name"] == "dosage"
        assert result["document_id"] == "doc_123"
        assert result["relevance_score"] == 0.95


# AgentState Tests
class TestAgentState:
    """Tests for AgentState class."""

    def test_create_state(self):
        """Test creating an agent state."""
        state = AgentState(query="What is metformin?")

        assert state.query == "What is metformin?"
        assert state.session_id is not None
        assert state.request_id is not None
        assert isinstance(state.timestamp, datetime)

    def test_add_step(self):
        """Test adding intermediate steps."""
        state = AgentState(query="test")
        state.add_step("retrieval", {"documents": 5})
        state.add_step("generation", {"tokens": 100})

        assert len(state.intermediate_steps) == 2
        assert state.intermediate_steps[0]["step"] == "retrieval"
        assert state.intermediate_steps[1]["step"] == "generation"

    def test_add_citation(self):
        """Test adding citations."""
        state = AgentState(query="test")
        citation = Citation(source_name="FDA", section_name="indications")
        state.add_citation(citation)

        assert len(state.citations) == 1
        assert state.citations[0].source_name == "FDA"

    def test_add_warning(self):
        """Test adding warnings."""
        state = AgentState(query="test")
        state.add_warning("Black box warning detected")

        assert len(state.warnings) == 1
        assert "Black box warning" in state.warnings[0]

    def test_to_dict(self):
        """Test converting state to dictionary."""
        state = AgentState(
            query="test query",
            response="test response",
            agent_type=AgentType.MEDICAL_LITERATURE,
            drug_names=["metformin"],
            intent="indication",
        )

        result = state.to_dict()

        assert result["query"] == "test query"
        assert result["response"] == "test response"
        assert result["agent_type"] == "medical_literature"
        assert "metformin" in result["drug_names"]


# AgentResponse Tests
class TestAgentResponse:
    """Tests for AgentResponse class."""

    def test_basic_response(self):
        """Test creating a basic response."""
        response = AgentResponse(
            content="Metformin is a diabetes medication.",
            confidence=0.9,
            agent_type=AgentType.MEDICAL_LITERATURE,
        )

        assert "Metformin" in response.content
        assert response.confidence == 0.9
        assert response.agent_type == AgentType.MEDICAL_LITERATURE

    def test_has_citations(self):
        """Test checking for citations."""
        response_no_citations = AgentResponse(content="Test")
        assert response_no_citations.has_citations is False

        response_with_citations = AgentResponse(
            content="Test",
            citations=[Citation(source_name="FDA")],
        )
        assert response_with_citations.has_citations is True

    def test_format_with_citations(self):
        """Test formatting response with citations."""
        response = AgentResponse(
            content="Metformin treats diabetes.",
            citations=[
                Citation(source_name="FDA", section_name="indications"),
                Citation(source_name="DailyMed", section_name="dosage"),
            ],
        )

        formatted = response.format_with_citations()

        assert "Metformin treats diabetes" in formatted
        assert "Sources:" in formatted
        assert "FDA" in formatted
        assert "DailyMed" in formatted

    def test_to_dict(self):
        """Test converting response to dictionary."""
        response = AgentResponse(
            content="Test content",
            confidence=0.85,
            execution_time_ms=250.0,
            warnings=["Test warning"],
            suggested_queries=["Follow-up query"],
        )

        result = response.to_dict()

        assert result["content"] == "Test content"
        assert result["confidence"] == 0.85
        assert result["execution_time_ms"] == 250.0
        assert "Test warning" in result["warnings"]


# AgentConfig Tests
class TestAgentConfig:
    """Tests for AgentConfig class."""

    def test_default_config(self):
        """Test default configuration."""
        config = AgentConfig()

        assert config.model == "llama-3.3-70b-versatile"
        assert config.temperature == 0.1
        assert config.top_k == 10
        assert config.include_citations is True
        assert config.include_disclaimer is True

    def test_custom_config(self):
        """Test custom configuration."""
        config = AgentConfig(
            model="llama-3.1-8b-instant",
            temperature=0.5,
            top_k=20,
            include_disclaimer=False,
        )

        assert config.model == "llama-3.1-8b-instant"
        assert config.temperature == 0.5
        assert config.top_k == 20
        assert config.include_disclaimer is False


# LiteratureQuery Tests
class TestLiteratureQuery:
    """Tests for LiteratureQuery class."""

    def test_basic_query(self):
        """Test creating a basic literature query."""
        query = LiteratureQuery(query="What is metformin?")

        assert query.query == "What is metformin?"
        assert query.drug_names == []
        assert query.max_sources == 10

    def test_query_with_filters(self):
        """Test query with filters."""
        query = LiteratureQuery(
            query="metformin side effects",
            drug_names=["metformin"],
            categories=["adverse_effects"],
            section_names=["adverse_reactions"],
        )

        assert "metformin" in query.drug_names
        assert "adverse_effects" in query.categories
        assert query.is_adverse_effect_query is False  # Not auto-detected

    def test_query_type_flags(self):
        """Test query type flags."""
        query = LiteratureQuery(
            query="drug interactions",
            is_interaction_query=True,
        )

        assert query.is_interaction_query is True
        assert query.is_comparison is False


# LiteratureResponse Tests
class TestLiteratureResponse:
    """Tests for LiteratureResponse class."""

    def test_basic_response(self):
        """Test creating a basic literature response."""
        response = LiteratureResponse(
            content="Metformin is a medication used for diabetes.",
            summary="Summary of metformin information.",
            drug_names=["metformin"],
            sources_used=3,
        )

        assert "Metformin" in response.content
        assert "metformin" in response.drug_names
        assert response.sources_used == 3

    def test_to_agent_response(self):
        """Test converting to AgentResponse."""
        response = LiteratureResponse(
            content="Test content",
            citations=[Citation(source_name="FDA")],
            confidence=0.9,
            execution_time_ms=200.0,
            warnings=["Warning"],
            related_queries=["Follow-up"],
        )

        agent_response = response.to_agent_response()

        assert agent_response.content == "Test content"
        assert agent_response.confidence == 0.9
        assert agent_response.agent_type == AgentType.MEDICAL_LITERATURE


# MedicalLiteratureAgent Tests
class TestMedicalLiteratureAgent:
    """Tests for MedicalLiteratureAgent."""

    def test_agent_initialization(self, literature_agent):
        """Test agent initialization."""
        assert literature_agent.name == "MedicalLiteratureAgent"
        assert literature_agent.agent_type == AgentType.MEDICAL_LITERATURE

    @pytest.mark.asyncio
    async def test_process_basic_query(self, literature_agent):
        """Test processing a basic query."""
        query = LiteratureQuery(query="What is metformin used for?")

        response = await literature_agent.process(query)

        assert isinstance(response, LiteratureResponse)
        assert len(response.content) > 0
        assert response.sources_used > 0

    @pytest.mark.asyncio
    async def test_process_with_drug_filter(self, literature_agent):
        """Test processing with drug name filter."""
        query = LiteratureQuery(
            query="side effects",
            drug_names=["metformin"],
        )

        response = await literature_agent.process(query)

        assert "metformin" in response.drug_names

    @pytest.mark.asyncio
    async def test_process_extracts_citations(self, literature_agent):
        """Test that citations are extracted."""
        query = LiteratureQuery(query="What is metformin?")

        response = await literature_agent.process(query)

        assert len(response.citations) > 0
        assert any(c.source_name == "FDA" for c in response.citations)

    @pytest.mark.asyncio
    async def test_process_with_state(self, literature_agent):
        """Test processing with provided state."""
        state = AgentState(
            query="test",
            session_id="test-session",
        )
        query = LiteratureQuery(query="What is metformin?")

        response = await literature_agent.process(query, state=state)

        assert state.session_id == "test-session"
        assert state.response is not None

    @pytest.mark.asyncio
    async def test_process_no_results(self, literature_agent, mock_retrieval_service):
        """Test handling of no retrieval results."""
        # Set up mock to return no results
        mock_retrieval_service.retrieve.return_value = RetrievalResponse(
            results=[],
            query=ProcessedQuery(
                original="obscure query",
                processed="obscure query",
                drug_names=[],
                medical_terms=[],
                intent="general",
                expanded_terms=[],
                filters={},
            ),
            total_found=0,
            method_used="dense",
            reranked=False,
            deduplicated=False,
        )

        query = LiteratureQuery(query="obscure medical term xyz123")
        response = await literature_agent.process(query)

        assert response.sources_used == 0
        assert response.confidence == 0.0
        assert "unable to find" in response.content.lower()

    @pytest.mark.asyncio
    async def test_health_check(self, literature_agent, mock_llm):
        """Test health check."""
        is_healthy = await literature_agent.health_check()

        assert is_healthy is True

    def test_create_state(self, literature_agent):
        """Test state creation."""
        state = literature_agent.create_state("test query")

        assert state.query == "test query"
        assert state.agent_type == AgentType.MEDICAL_LITERATURE

    @pytest.mark.asyncio
    async def test_callable(self, literature_agent):
        """Test agent is callable."""
        query = LiteratureQuery(query="What is metformin?")

        # Call agent directly
        response = await literature_agent(query)

        assert isinstance(response, LiteratureResponse)


class TestMedicalLiteratureAgentHelpers:
    """Tests for helper methods in MedicalLiteratureAgent."""

    def test_extract_key_points(self, literature_agent):
        """Test key point extraction."""
        content = """
        Key findings:
        - Metformin reduces blood glucose levels
        - It is first-line therapy for type 2 diabetes
        * Common side effects include nausea
        1. Take with food to reduce GI effects
        """

        key_points = literature_agent._extract_key_points(content)

        assert len(key_points) >= 3
        assert any("glucose" in p.lower() for p in key_points)

    def test_extract_warnings(self, literature_agent):
        """Test warning extraction."""
        results = [
            RetrievalResult(
                chunk_id="1",
                document_id="1",
                content="BLACK BOX WARNING: Lactic acidosis can occur with metformin use.",
                score=0.9,
            ),
            RetrievalResult(
                chunk_id="2",
                document_id="1",
                content="Normal prescribing information.",
                score=0.8,
            ),
        ]

        warnings = literature_agent._extract_warnings(results)

        assert len(warnings) >= 1
        assert any("lactic acidosis" in w.lower() for w in warnings)

    def test_generate_summary(self, literature_agent):
        """Test summary generation."""
        content = """Metformin is a biguanide medication used primarily for the treatment of type 2 diabetes.

        It works by decreasing hepatic glucose production and improving insulin sensitivity.

        Additional details follow in subsequent paragraphs."""

        summary = literature_agent._generate_summary(content)

        assert "Metformin" in summary
        assert len(summary) <= 250

    def test_suggest_related_queries(self, literature_agent):
        """Test related query suggestions."""
        query = LiteratureQuery(query="What is metformin?")
        state = AgentState(
            query="What is metformin?",
            drug_names=["metformin"],
        )

        suggestions = literature_agent._suggest_related_queries(query, state)

        assert len(suggestions) > 0
        assert any("side effect" in s.lower() for s in suggestions)
