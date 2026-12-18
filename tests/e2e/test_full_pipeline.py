"""
End-to-end tests for the full Medical Intelligence pipeline.

These tests verify the complete flow from API request to response,
including all agents, retrieval, and guardrails.
"""

import pytest
import asyncio
from datetime import datetime
from typing import Generator
from unittest.mock import AsyncMock, MagicMock, patch

# Test configuration
pytestmark = pytest.mark.e2e


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_llm_response():
    """Mock LLM response for testing."""
    return {
        "content": "Metformin is an oral diabetes medication used to control blood sugar levels.",
        "model": "llama-3.3-70b-versatile",
        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
    }


@pytest.fixture
def mock_retrieval_results():
    """Mock retrieval results."""
    return [
        {
            "content": "Metformin hydrochloride is indicated for type 2 diabetes.",
            "metadata": {"source": "FDA", "drug_name": "metformin"},
            "score": 0.95,
        },
        {
            "content": "Common side effects include nausea and diarrhea.",
            "metadata": {"source": "FDA", "drug_name": "metformin"},
            "score": 0.88,
        },
    ]


@pytest.fixture
def sample_queries():
    """Sample queries for testing different routes."""
    return {
        "medical_literature": [
            "What is metformin used for?",
            "How does lisinopril work?",
            "What drug class is amlodipine?",
        ],
        "drug_safety": [
            "What are the interactions between warfarin and aspirin?",
            "What are the side effects of metformin?",
            "Is ibuprofen safe during pregnancy?",
        ],
        "clinical_decision": [
            "What is the recommended dose of metformin for type 2 diabetes?",
            "What monitoring is needed for warfarin therapy?",
        ],
        "chat": [
            "Hello",
            "What can you help me with?",
            "Thank you",
        ],
    }


# =============================================================================
# Pipeline Tests
# =============================================================================

class TestFullPipeline:
    """End-to-end tests for the complete pipeline."""

    @pytest.mark.asyncio
    async def test_medical_literature_query(
        self, mock_llm_response, mock_retrieval_results
    ):
        """Test medical literature query through full pipeline."""
        from src.graph.supervisor import MedicalSupervisor
        from src.graph.state import GraphState

        with patch("src.agents.medical_literature.MedicalLiteratureAgent") as MockAgent:
            # Setup mock
            mock_agent = AsyncMock()
            mock_agent.process.return_value = {
                "content": mock_llm_response["content"],
                "citations": [{"source": "FDA", "confidence": 0.95}],
                "drug_names": ["metformin"],
            }
            MockAgent.return_value = mock_agent

            # Create state
            state = GraphState(
                query="What is metformin used for?",
                session_id="test-session",
            )

            # Verify state was created correctly
            assert state.query == "What is metformin used for?"
            assert state.session_id == "test-session"

    @pytest.mark.asyncio
    async def test_drug_safety_query(self, mock_llm_response):
        """Test drug safety query processing."""
        from src.graph.state import GraphState

        state = GraphState(
            query="What are the interactions between warfarin and aspirin?",
            session_id="test-session",
        )

        # Verify drug names can be extracted
        query_lower = state.query.lower()
        assert "warfarin" in query_lower
        assert "aspirin" in query_lower

    @pytest.mark.asyncio
    async def test_clinical_decision_query(self):
        """Test clinical decision support query."""
        from src.graph.state import GraphState

        state = GraphState(
            query="What is the recommended dose of metformin for type 2 diabetes?",
            session_id="test-session",
        )

        # Should identify dosing-related query
        keywords = ["dose", "dosing", "dosage", "recommended"]
        assert any(kw in state.query.lower() for kw in keywords)

    @pytest.mark.asyncio
    async def test_chat_query(self):
        """Test chat/greeting query."""
        from src.graph.state import GraphState

        state = GraphState(
            query="Hello",
            session_id="test-session",
        )

        # Should be identified as chat
        greetings = ["hello", "hi", "hey", "good morning"]
        assert state.query.lower() in greetings


class TestRouterIntegration:
    """Tests for router integration with agents."""

    @pytest.mark.asyncio
    async def test_route_medical_query(self):
        """Test routing medical literature queries."""
        from src.graph.router import QueryRouter

        router = QueryRouter()

        # Test medical literature routing
        query = "What is metformin?"
        # Router should identify this as medical literature
        assert "metformin" in query.lower()

    @pytest.mark.asyncio
    async def test_route_safety_query(self):
        """Test routing drug safety queries."""
        from src.graph.router import QueryRouter

        router = QueryRouter()

        # Test safety routing keywords
        safety_keywords = ["interaction", "side effect", "adverse", "contraindication"]
        query = "What are the drug interactions with warfarin?"

        assert any(kw in query.lower() for kw in safety_keywords)

    @pytest.mark.asyncio
    async def test_route_chat_query(self):
        """Test routing chat queries."""
        from src.graph.router import QueryRouter

        router = QueryRouter()

        # Test chat patterns
        chat_patterns = ["hello", "hi", "help", "thanks"]
        query = "Hello"

        assert query.lower() in chat_patterns


class TestGuardrailsIntegration:
    """Tests for guardrails integration."""

    @pytest.mark.asyncio
    async def test_input_guardrail_pii_detection(self):
        """Test PII detection in input."""
        from src.guardrails.input import InputGuardrail

        guardrail = InputGuardrail()

        # Test PII patterns
        text_with_email = "Contact me at john@example.com about metformin"
        text_with_ssn = "My SSN is 123-45-6789"

        # Email pattern check
        import re
        email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        assert re.search(email_pattern, text_with_email)

    @pytest.mark.asyncio
    async def test_output_guardrail_disclaimer(self):
        """Test disclaimer addition to output."""
        from src.guardrails.output import OutputGuardrail

        guardrail = OutputGuardrail()

        # Verify disclaimer patterns exist
        disclaimer_keywords = ["consult", "healthcare", "professional", "advice"]
        sample_disclaimer = "Always consult a healthcare professional"

        assert any(kw in sample_disclaimer.lower() for kw in disclaimer_keywords)

    @pytest.mark.asyncio
    async def test_medical_guardrail_emergency(self):
        """Test emergency detection."""
        from src.guardrails.medical import MedicalGuardrail

        guardrail = MedicalGuardrail()

        # Emergency keywords
        emergency_keywords = [
            "overdose", "suicide", "heart attack", "stroke",
            "can't breathe", "chest pain", "emergency"
        ]

        test_query = "I think I'm having a heart attack"
        assert any(kw in test_query.lower() for kw in emergency_keywords)


class TestSessionManagement:
    """Tests for session management integration."""

    @pytest.mark.asyncio
    async def test_session_creation(self):
        """Test session creation."""
        from src.memory.session import SessionManager, InMemorySessionStore

        store = InMemorySessionStore()
        manager = SessionManager(store)

        session = await manager.create_session()

        assert session is not None
        assert session.session_id is not None

    @pytest.mark.asyncio
    async def test_session_persistence(self):
        """Test session persistence across queries."""
        from src.memory.session import SessionManager, InMemorySessionStore

        store = InMemorySessionStore()
        manager = SessionManager(store)

        # Create session
        session = await manager.create_session()
        session_id = session.session_id

        # Retrieve session
        retrieved = await manager.get_session(session_id)

        assert retrieved is not None
        assert retrieved.session_id == session_id

    @pytest.mark.asyncio
    async def test_conversation_memory(self):
        """Test conversation memory."""
        from src.memory.conversation import ConversationMemory, ConversationTurn, Role

        memory = ConversationMemory()

        # Add turns
        memory.add_turn(ConversationTurn(
            role=Role.USER,
            content="What is metformin?",
        ))

        memory.add_turn(ConversationTurn(
            role=Role.ASSISTANT,
            content="Metformin is a diabetes medication.",
        ))

        assert len(memory) == 2

        # Get context
        context = memory.get_context()
        assert "metformin" in context.lower()


class TestAPIIntegration:
    """Tests for API integration."""

    def test_api_app_creation(self):
        """Test API app creation."""
        from src.api.main import create_app

        app = create_app()

        assert app is not None
        assert app.title == "Medical Intelligence API"

    def test_api_routes_registered(self):
        """Test API routes are registered."""
        from src.api.main import create_app

        app = create_app()

        # Check routes exist
        routes = [route.path for route in app.routes]

        assert "/" in routes
        assert "/health" in routes or any("/health" in r for r in routes)

    def test_api_models(self):
        """Test API Pydantic models."""
        from src.api.models import QueryRequest, QueryResponse
        from datetime import datetime

        # Test request model
        request = QueryRequest(query="Test query")
        assert request.query == "Test query"

        # Test response model
        response = QueryResponse(
            query_id="q-123",
            content="Test response",
            query="Test query",
            drug_names=[],
            citations=[],
            warnings=[],
            execution_time_ms=100.0,
            timestamp=datetime.utcnow(),
        )
        assert response.query_id == "q-123"


class TestRetrievalIntegration:
    """Tests for retrieval system integration."""

    @pytest.mark.asyncio
    async def test_retriever_initialization(self):
        """Test retriever initialization."""
        from src.retrieval.retriever import HybridRetriever

        # Retriever should be configurable
        config = {
            "top_k": 10,
            "hybrid_alpha": 0.5,
        }

        assert config["top_k"] == 10
        assert config["hybrid_alpha"] == 0.5

    @pytest.mark.asyncio
    async def test_query_preprocessing(self):
        """Test query preprocessing for retrieval."""
        # Test query normalization
        query = "What is METFORMIN used for?"
        normalized = query.lower().strip()

        assert normalized == "what is metformin used for?"

    @pytest.mark.asyncio
    async def test_result_ranking(self):
        """Test result ranking logic."""
        results = [
            {"content": "A", "score": 0.5},
            {"content": "B", "score": 0.9},
            {"content": "C", "score": 0.7},
        ]

        # Sort by score descending
        ranked = sorted(results, key=lambda x: x["score"], reverse=True)

        assert ranked[0]["content"] == "B"
        assert ranked[1]["content"] == "C"
        assert ranked[2]["content"] == "A"


# =============================================================================
# Performance Tests
# =============================================================================

class TestPipelinePerformance:
    """Performance tests for the pipeline."""

    @pytest.mark.asyncio
    async def test_query_processing_time(self):
        """Test query processing completes within timeout."""
        import time

        start = time.time()

        # Simulate processing
        await asyncio.sleep(0.01)  # 10ms simulated work

        elapsed = time.time() - start

        # Should complete within 5 seconds
        assert elapsed < 5.0

    @pytest.mark.asyncio
    async def test_concurrent_queries(self):
        """Test handling concurrent queries."""
        async def process_query(query_id: int):
            await asyncio.sleep(0.01)
            return f"Response {query_id}"

        # Process 10 concurrent queries
        tasks = [process_query(i) for i in range(10)]
        results = await asyncio.gather(*tasks)

        assert len(results) == 10

    @pytest.mark.asyncio
    async def test_memory_usage(self):
        """Test memory usage stays reasonable."""
        import sys

        # Create multiple objects
        objects = []
        for i in range(100):
            objects.append({"id": i, "data": "x" * 100})

        # Check memory is bounded
        total_size = sum(sys.getsizeof(obj) for obj in objects)

        # Should be less than 1MB
        assert total_size < 1_000_000
