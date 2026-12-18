"""
Tests for LangGraph orchestration components.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.graph.state import (
    GraphState,
    RouteDecision,
    AgentResult,
    create_initial_state,
)
from src.graph.router import IntentRouter, RouterConfig
from src.retrieval.query_processor import ProcessedQuery


# Fixtures
@pytest.fixture
def mock_llm():
    """Create a mock LLM."""
    llm = AsyncMock()
    llm.generate.return_value = MagicMock(
        content="DRUG_SAFETY",
        latency_ms=100,
    )
    return llm


@pytest.fixture
def mock_query_processor():
    """Create a mock query processor."""
    processor = MagicMock()
    processor.process.return_value = ProcessedQuery(
        original="test query",
        processed="test query",
        drug_names=["metformin"],
        medical_terms=[],
        intent="general",
        expanded_terms=[],
        filters={},
    )
    return processor


@pytest.fixture
def router(mock_llm, mock_query_processor):
    """Create a router for testing."""
    return IntentRouter(
        llm=mock_llm,
        query_processor=mock_query_processor,
        config=RouterConfig(use_llm_routing=True),
    )


# RouteDecision Tests
class TestRouteDecision:
    """Tests for RouteDecision enum."""

    def test_route_values(self):
        """Test route decision values."""
        assert RouteDecision.MEDICAL_LITERATURE.value == "medical_literature"
        assert RouteDecision.DRUG_SAFETY.value == "drug_safety"
        assert RouteDecision.CLINICAL_DECISION.value == "clinical_decision"
        assert RouteDecision.CHAT.value == "chat"
        assert RouteDecision.MULTI_AGENT.value == "multi_agent"


# AgentResult Tests
class TestAgentResult:
    """Tests for AgentResult class."""

    def test_create_result(self):
        """Test creating an agent result."""
        result = AgentResult(
            agent_type="medical_literature",
            content="Test response",
            confidence=0.9,
        )

        assert result.agent_type == "medical_literature"
        assert result.content == "Test response"
        assert result.confidence == 0.9


# GraphState Tests
class TestGraphState:
    """Tests for GraphState class."""

    def test_create_state(self):
        """Test creating a graph state."""
        state = GraphState(
            query="What is metformin?",
            drug_names=["metformin"],
        )

        assert state.query == "What is metformin?"
        assert "metformin" in state.drug_names

    def test_add_agent_result(self):
        """Test adding agent results."""
        state = GraphState(query="test")
        result = AgentResult(
            agent_type="drug_safety",
            content="Safety info",
            citations=[{"source": "FDA"}],
            metadata={"warnings": ["Test warning"]},
        )

        state.add_agent_result(result)

        assert len(state.agent_results) == 1
        assert len(state.citations) == 1
        assert len(state.warnings) == 1

    def test_get_agent_result(self):
        """Test retrieving specific agent result."""
        state = GraphState(query="test")
        state.add_agent_result(AgentResult(
            agent_type="medical_literature",
            content="Lit response",
        ))
        state.add_agent_result(AgentResult(
            agent_type="drug_safety",
            content="Safety response",
        ))

        lit_result = state.get_agent_result("medical_literature")
        safety_result = state.get_agent_result("drug_safety")
        none_result = state.get_agent_result("nonexistent")

        assert lit_result.content == "Lit response"
        assert safety_result.content == "Safety response"
        assert none_result is None

    def test_has_major_warnings(self):
        """Test checking for major warnings."""
        state = GraphState(query="test")

        # No warnings
        assert state.has_major_warnings() is False

        # Minor warning
        state.warnings.append("Monitor blood pressure")
        assert state.has_major_warnings() is False

        # Major warning
        state.warnings.append("BLACK BOX WARNING: Risk of death")
        assert state.has_major_warnings() is True

    def test_to_dict(self):
        """Test state serialization."""
        state = GraphState(
            query="test query",
            route=RouteDecision.DRUG_SAFETY,
            drug_names=["aspirin"],
        )

        result = state.to_dict()

        assert result["query"] == "test query"
        assert result["route"] == "drug_safety"
        assert "aspirin" in result["drug_names"]


# create_initial_state Tests
class TestCreateInitialState:
    """Tests for create_initial_state function."""

    def test_create_basic_state(self):
        """Test creating basic initial state."""
        state = create_initial_state(query="What is metformin?")

        assert state["query"] == "What is metformin?"
        assert state["session_id"] is not None
        assert state["turn_count"] == 1
        assert len(state["messages"]) == 1

    def test_create_state_with_session(self):
        """Test creating state with session ID."""
        state = create_initial_state(
            query="test",
            session_id="test-session-123",
        )

        assert state["session_id"] == "test-session-123"


# IntentRouter Tests
class TestIntentRouter:
    """Tests for IntentRouter."""

    def test_router_initialization(self, router):
        """Test router initialization."""
        assert router.llm is not None
        assert router.query_processor is not None

    @pytest.mark.asyncio
    async def test_route_safety_query(self, router, mock_query_processor):
        """Test routing a safety query."""
        mock_query_processor.process.return_value = ProcessedQuery(
            original="drug interactions",
            processed="drug interactions",
            drug_names=["warfarin", "aspirin"],
            medical_terms=[],
            intent="drug_interaction",
            expanded_terms=[],
            filters={},
        )

        route, drugs, confidence = await router.route(
            "What are the interactions between warfarin and aspirin?"
        )

        assert route == RouteDecision.DRUG_SAFETY
        assert confidence >= 0.7

    @pytest.mark.asyncio
    async def test_route_clinical_query(self, router, mock_query_processor):
        """Test routing a clinical query."""
        mock_query_processor.process.return_value = ProcessedQuery(
            original="metformin dosing",
            processed="metformin dosing",
            drug_names=["metformin"],
            medical_terms=[],
            intent="dosing",
            expanded_terms=[],
            filters={},
        )

        route, drugs, confidence = await router.route(
            "What is the recommended dose of metformin?"
        )

        assert route == RouteDecision.CLINICAL_DECISION

    @pytest.mark.asyncio
    async def test_route_literature_query(self, router, mock_query_processor):
        """Test routing a literature query."""
        mock_query_processor.process.return_value = ProcessedQuery(
            original="metformin mechanism",
            processed="metformin mechanism",
            drug_names=["metformin"],
            medical_terms=[],
            intent="mechanism",
            expanded_terms=[],
            filters={},
        )

        route, drugs, confidence = await router.route(
            "How does metformin work?"
        )

        assert route == RouteDecision.MEDICAL_LITERATURE

    @pytest.mark.asyncio
    async def test_route_chat_query(self, router, mock_query_processor):
        """Test routing a chat query."""
        mock_query_processor.process.return_value = ProcessedQuery(
            original="hello",
            processed="hello",
            drug_names=[],
            medical_terms=[],
            intent="general",
            expanded_terms=[],
            filters={},
        )

        route, drugs, confidence = await router.route("Hello!")

        assert route == RouteDecision.CHAT

    @pytest.mark.asyncio
    async def test_route_multi(self, router, mock_query_processor):
        """Test multi-agent routing."""
        mock_query_processor.process.return_value = ProcessedQuery(
            original="metformin dosing and interactions",
            processed="metformin dosing interactions",
            drug_names=["metformin"],
            medical_terms=[],
            intent="general",
            expanded_terms=[],
            filters={},
        )

        routes, drugs = await router.route_multi(
            "What is the dosing for metformin and what are the drug interactions?"
        )

        assert len(routes) >= 1

    def test_should_use_multi_agent(self, router):
        """Test multi-agent detection."""
        # Single topic
        assert router.should_use_multi_agent("What is metformin?") is False

        # Multi-topic
        assert router.should_use_multi_agent(
            "Tell me everything about metformin including dosing and side effects"
        ) is True

    def test_rule_based_route_safety(self, router, mock_query_processor):
        """Test rule-based routing for safety queries."""
        mock_query_processor.process.return_value = ProcessedQuery(
            original="test",
            processed="test",
            drug_names=[],
            medical_terms=[],
            intent="general",
            expanded_terms=[],
            filters={},
        )

        # Interaction query
        route, conf = router._rule_based_route(
            "drug interactions between aspirin and warfarin",
            "general"
        )
        assert route == RouteDecision.DRUG_SAFETY

        # Adverse effect query
        route, conf = router._rule_based_route(
            "side effects of metformin",
            "general"
        )
        assert route == RouteDecision.DRUG_SAFETY

    def test_rule_based_route_clinical(self, router, mock_query_processor):
        """Test rule-based routing for clinical queries."""
        mock_query_processor.process.return_value = ProcessedQuery(
            original="test",
            processed="test",
            drug_names=[],
            medical_terms=[],
            intent="general",
            expanded_terms=[],
            filters={},
        )

        # Dosing query
        route, conf = router._rule_based_route(
            "what is the recommended dosage",
            "general"
        )
        assert route == RouteDecision.CLINICAL_DECISION

        # Treatment query
        route, conf = router._rule_based_route(
            "first line treatment for diabetes",
            "general"
        )
        assert route == RouteDecision.CLINICAL_DECISION

    def test_rule_based_route_chat(self, router, mock_query_processor):
        """Test rule-based routing for chat queries."""
        mock_query_processor.process.return_value = ProcessedQuery(
            original="test",
            processed="test",
            drug_names=[],
            medical_terms=[],
            intent="general",
            expanded_terms=[],
            filters={},
        )

        route, conf = router._rule_based_route("hello", "general")
        assert route == RouteDecision.CHAT

        route, conf = router._rule_based_route("thank you", "general")
        assert route == RouteDecision.CHAT


class TestRouterPatterns:
    """Tests for router pattern matching."""

    @pytest.fixture
    def router(self, mock_llm, mock_query_processor):
        return IntentRouter(
            llm=mock_llm,
            query_processor=mock_query_processor,
        )

    def test_safety_patterns(self, router):
        """Test safety pattern detection."""
        safety_queries = [
            "drug interactions",
            "adverse effects",
            "side effects of aspirin",
            "is it safe to take with alcohol",
            "contraindications for warfarin",
            "black box warning",
        ]

        for query in safety_queries:
            matches = any(p.search(query) for p in router._safety_patterns)
            assert matches, f"Failed to match safety pattern: {query}"

    def test_clinical_patterns(self, router):
        """Test clinical pattern detection."""
        clinical_queries = [
            "recommended dose",
            "how much should I take",
            "first-line treatment",
            "compare metformin vs glipizide",
            "therapeutic alternatives",
            "monitoring parameters",
        ]

        for query in clinical_queries:
            matches = any(p.search(query) for p in router._clinical_patterns)
            assert matches, f"Failed to match clinical pattern: {query}"

    def test_literature_patterns(self, router):
        """Test literature pattern detection."""
        literature_queries = [
            "what is metformin",
            "how does aspirin work",
            "mechanism of action",
            "pharmacology of warfarin",
            "indications for lisinopril",
            "half-life of drug",
        ]

        for query in literature_queries:
            matches = any(p.search(query) for p in router._literature_patterns)
            assert matches, f"Failed to match literature pattern: {query}"

    def test_chat_patterns(self, router):
        """Test chat pattern detection."""
        chat_queries = [
            "hello",
            "hi there",
            "good morning",
            "thank you",
            "bye",
            "help",
        ]

        for query in chat_queries:
            matches = any(p.search(query) for p in router._chat_patterns)
            assert matches, f"Failed to match chat pattern: {query}"
