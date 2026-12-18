"""
Tests for Chat Agent.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from src.agents.chat import ChatAgent, ChatQuery, ChatResponse, ConversationalAgent
from src.agents.base import AgentConfig
from src.memory.conversation import ConversationMemory, ConversationTurn, MessageRole


# Fixtures
@pytest.fixture
def mock_llm():
    """Create a mock LLM."""
    llm = AsyncMock()
    llm.generate.return_value = MagicMock(
        content="Hello! I'm here to help with medical information.",
        latency_ms=50,
    )
    return llm


@pytest.fixture
def chat_agent(mock_llm):
    """Create a chat agent."""
    return ChatAgent(llm=mock_llm)


# ChatAgent Tests
class TestChatAgent:
    """Tests for ChatAgent."""

    def test_initialization(self, chat_agent):
        """Test agent initialization."""
        assert chat_agent.llm is not None
        assert chat_agent.name == "ChatAgent"

    @pytest.mark.asyncio
    async def test_process_greeting(self, chat_agent):
        """Test processing greeting query."""
        query = ChatQuery(query="Hello!")
        response = await chat_agent.process(query)

        assert response.intent == "greeting"
        assert len(response.content) > 0
        assert len(response.suggested_queries) > 0

    @pytest.mark.asyncio
    async def test_process_hi_greeting(self, chat_agent):
        """Test processing 'hi' greeting."""
        query = ChatQuery(query="Hi there")
        response = await chat_agent.process(query)

        assert response.intent == "greeting"

    @pytest.mark.asyncio
    async def test_process_good_morning(self, chat_agent):
        """Test processing time-based greeting."""
        query = ChatQuery(query="Good morning")
        response = await chat_agent.process(query)

        assert response.intent == "greeting"

    @pytest.mark.asyncio
    async def test_process_farewell(self, chat_agent):
        """Test processing farewell."""
        query = ChatQuery(query="Goodbye!")
        response = await chat_agent.process(query)

        assert response.intent == "farewell"
        assert "healthcare provider" in response.content.lower()

    @pytest.mark.asyncio
    async def test_process_bye(self, chat_agent):
        """Test processing 'bye'."""
        query = ChatQuery(query="Bye")
        response = await chat_agent.process(query)

        assert response.intent == "farewell"

    @pytest.mark.asyncio
    async def test_process_help(self, chat_agent):
        """Test processing help request."""
        query = ChatQuery(query="help")
        response = await chat_agent.process(query)

        assert response.intent == "help"
        assert "Drug Information" in response.content
        assert "Drug Safety" in response.content

    @pytest.mark.asyncio
    async def test_process_what_can_you_do(self, chat_agent):
        """Test processing capability question."""
        query = ChatQuery(query="What can you do?")
        response = await chat_agent.process(query)

        assert response.intent == "help"

    @pytest.mark.asyncio
    async def test_process_medical_redirect(self, chat_agent, mock_llm):
        """Test processing medical query redirect."""
        mock_llm.generate.return_value = MagicMock(
            content="I see you're asking about metformin. Try asking: 'What is metformin used for?'",
        )

        query = ChatQuery(query="Tell me about metformin medication")
        response = await chat_agent.process(query)

        assert response.intent == "medical_redirect"
        assert response.should_redirect is True
        assert len(response.suggested_queries) > 0

    @pytest.mark.asyncio
    async def test_process_drug_interaction_redirect(self, chat_agent, mock_llm):
        """Test drug interaction query triggers redirect."""
        mock_llm.generate.return_value = MagicMock(
            content="For drug interactions, please specify the drugs.",
        )

        query = ChatQuery(query="What are the drug interactions?")
        response = await chat_agent.process(query)

        assert response.should_redirect is True

    @pytest.mark.asyncio
    async def test_process_general_query(self, chat_agent, mock_llm):
        """Test processing general query."""
        mock_llm.generate.return_value = MagicMock(
            content="I can help with that.",
        )

        query = ChatQuery(query="How's the weather today?")
        response = await chat_agent.process(query)

        assert response.intent == "general"
        assert response.should_redirect is False

    @pytest.mark.asyncio
    async def test_process_with_history(self, chat_agent, mock_llm):
        """Test processing with conversation history."""
        history = [
            ConversationTurn(role=MessageRole.USER, content="Hello"),
            ConversationTurn(role=MessageRole.ASSISTANT, content="Hi there!"),
        ]

        query = ChatQuery(
            query="Can you help me?",
            conversation_history=history,
        )
        response = await chat_agent.process(query)

        assert response is not None

    def test_detect_intent_greeting(self, chat_agent):
        """Test intent detection for greeting."""
        assert chat_agent._detect_intent("Hello") == "greeting"
        assert chat_agent._detect_intent("Hi") == "greeting"
        assert chat_agent._detect_intent("Hey there") == "greeting"

    def test_detect_intent_farewell(self, chat_agent):
        """Test intent detection for farewell."""
        assert chat_agent._detect_intent("Goodbye") == "farewell"
        assert chat_agent._detect_intent("Bye") == "farewell"

    def test_detect_intent_help(self, chat_agent):
        """Test intent detection for help."""
        assert chat_agent._detect_intent("help") == "help"
        assert chat_agent._detect_intent("What can you help with?") == "help"

    def test_detect_intent_medical(self, chat_agent):
        """Test intent detection for medical redirect."""
        assert chat_agent._detect_intent("What is this medication?") == "medical_redirect"
        assert chat_agent._detect_intent("Drug interactions") == "medical_redirect"
        assert chat_agent._detect_intent("Side effects") == "medical_redirect"

    def test_generate_suggested_queries(self, chat_agent):
        """Test generating suggested queries."""
        suggestions = chat_agent._generate_suggested_queries("drug interactions")

        assert len(suggestions) > 0
        assert any("interaction" in s.lower() for s in suggestions)

    def test_generate_suggested_queries_dosing(self, chat_agent):
        """Test suggested queries for dosing."""
        suggestions = chat_agent._generate_suggested_queries("how much should I take")

        assert len(suggestions) > 0
        assert any("dose" in s.lower() or "dosage" in s.lower() for s in suggestions)

    @pytest.mark.asyncio
    async def test_generate_clarification(self, chat_agent, mock_llm):
        """Test generating clarification request."""
        mock_llm.generate.return_value = MagicMock(
            content="Could you please specify which drug you're asking about?",
        )

        clarification = await chat_agent.generate_clarification(
            "What are the side effects?",
            ["drug name"],
        )

        assert len(clarification) > 0

    @pytest.mark.asyncio
    async def test_summarize_conversation(self, chat_agent, mock_llm):
        """Test conversation summarization."""
        mock_llm.generate.return_value = MagicMock(
            content="User asked about metformin dosing.",
        )

        memory = ConversationMemory()
        for i in range(15):
            memory.add_turn(MessageRole.USER, f"Question {i}")
            memory.add_turn(MessageRole.ASSISTANT, f"Answer {i}")

        summary = await chat_agent.summarize_conversation(memory)

        assert len(summary) > 0

    @pytest.mark.asyncio
    async def test_health_check(self, chat_agent):
        """Test health check."""
        result = await chat_agent.health_check()
        assert result is True

    @pytest.mark.asyncio
    async def test_execution_time_tracked(self, chat_agent):
        """Test that execution time is tracked."""
        query = ChatQuery(query="Hello!")
        response = await chat_agent.process(query)

        assert response.execution_time_ms >= 0


# ConversationalAgent Tests
class TestConversationalAgent:
    """Tests for ConversationalAgent."""

    @pytest.fixture
    def mock_session_manager(self):
        """Create mock session manager."""
        from src.memory.session import SessionManager, Session
        from src.memory.conversation import ConversationMemory

        manager = AsyncMock(spec=SessionManager)
        session = Session(
            session_id="test-session",
            memory=ConversationMemory(),
        )
        manager.get_or_create.return_value = session
        manager.store = AsyncMock()

        return manager

    @pytest.fixture
    def conversational_agent(self, mock_llm, mock_session_manager):
        """Create conversational agent."""
        return ConversationalAgent(
            llm=mock_llm,
            session_manager=mock_session_manager,
        )

    @pytest.mark.asyncio
    async def test_chat_basic(self, conversational_agent):
        """Test basic chat."""
        response = await conversational_agent.chat("Hello!", session_id="test-123")

        assert "content" in response
        assert "intent" in response

    @pytest.mark.asyncio
    async def test_chat_returns_session_id(self, conversational_agent):
        """Test chat returns session ID."""
        response = await conversational_agent.chat("Hi", session_id="test-123")

        assert response["session_id"] == "test-session"

    @pytest.mark.asyncio
    async def test_chat_without_session(self, mock_llm):
        """Test chat without session manager."""
        agent = ConversationalAgent(llm=mock_llm)
        response = await agent.chat("Hello!")

        assert response["content"] is not None
        assert response["session_id"] is None


# ChatResponse Tests
class TestChatResponse:
    """Tests for ChatResponse."""

    def test_create_response(self):
        """Test creating chat response."""
        response = ChatResponse(
            content="Hello!",
            intent="greeting",
        )

        assert response.content == "Hello!"
        assert response.intent == "greeting"

    def test_response_defaults(self):
        """Test response default values."""
        response = ChatResponse(content="Test")

        assert response.intent == "general"
        assert response.should_redirect is False
        assert response.suggested_queries == []

    def test_response_with_redirect(self):
        """Test response with redirect."""
        response = ChatResponse(
            content="Please rephrase",
            intent="medical_redirect",
            should_redirect=True,
            redirect_reason="Contains drug name",
        )

        assert response.should_redirect is True
        assert response.redirect_reason == "Contains drug name"


# Integration Tests
class TestChatIntegration:
    """Integration tests for chat functionality."""

    @pytest.fixture
    def full_setup(self, mock_llm):
        """Create full chat setup with memory."""
        from src.memory.session import SessionManager

        manager = SessionManager()
        agent = ConversationalAgent(llm=mock_llm, session_manager=manager)
        return agent, manager

    @pytest.mark.asyncio
    async def test_conversation_flow(self, full_setup):
        """Test full conversation flow."""
        agent, manager = full_setup

        # First message
        response1 = await agent.chat("Hello!", session_id=None)
        session_id = response1.get("session_id")

        # Follow-up (uses same session via get_or_create)
        response2 = await agent.chat("What can you do?", session_id=session_id)

        assert response1["intent"] == "greeting"
        assert response2["intent"] == "help"

    @pytest.mark.asyncio
    async def test_session_persistence(self, full_setup):
        """Test that session persists across messages."""
        agent, manager = full_setup

        # Create session
        session = await manager.create_session()

        # Add messages
        await agent.chat("Hello", session_id=session.session_id)
        await agent.chat("Help", session_id=session.session_id)

        # Check session has history
        retrieved = await manager.get_session(session.session_id)
        assert len(retrieved.memory) >= 2  # At least user messages
