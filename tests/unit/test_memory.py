"""
Tests for conversation memory and session management.
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

from src.memory.conversation import (
    ConversationMemory,
    ConversationTurn,
    MemoryConfig,
    MessageRole,
)
from src.memory.session import (
    Session,
    SessionManager,
    InMemorySessionStore,
)


# ConversationTurn Tests
class TestConversationTurn:
    """Tests for ConversationTurn."""

    def test_create_turn(self):
        """Test creating a conversation turn."""
        turn = ConversationTurn(
            role=MessageRole.USER,
            content="What is metformin?",
        )

        assert turn.role == MessageRole.USER
        assert turn.content == "What is metformin?"
        assert turn.timestamp is not None

    def test_turn_to_dict(self):
        """Test serializing turn to dict."""
        turn = ConversationTurn(
            role=MessageRole.ASSISTANT,
            content="Metformin is a medication...",
            metadata={"drug_names": ["metformin"]},
        )

        data = turn.to_dict()

        assert data["role"] == "assistant"
        assert data["content"] == "Metformin is a medication..."
        assert data["metadata"]["drug_names"] == ["metformin"]

    def test_turn_from_dict(self):
        """Test deserializing turn from dict."""
        data = {
            "role": "user",
            "content": "Hello",
            "timestamp": "2024-01-15T10:30:00",
            "metadata": {},
        }

        turn = ConversationTurn.from_dict(data)

        assert turn.role == MessageRole.USER
        assert turn.content == "Hello"

    def test_turn_to_langchain_message(self):
        """Test converting to LangChain message."""
        from langchain_core.messages import HumanMessage, AIMessage

        user_turn = ConversationTurn(role=MessageRole.USER, content="Hi")
        assistant_turn = ConversationTurn(role=MessageRole.ASSISTANT, content="Hello")

        user_msg = user_turn.to_langchain_message()
        assistant_msg = assistant_turn.to_langchain_message()

        assert isinstance(user_msg, HumanMessage)
        assert isinstance(assistant_msg, AIMessage)


# ConversationMemory Tests
class TestConversationMemory:
    """Tests for ConversationMemory."""

    @pytest.fixture
    def memory(self):
        """Create a conversation memory instance."""
        return ConversationMemory()

    def test_add_turn(self, memory):
        """Test adding turns to memory."""
        memory.add_turn(MessageRole.USER, "Hello")
        memory.add_turn(MessageRole.ASSISTANT, "Hi there!")

        assert len(memory) == 2

    def test_add_user_message(self, memory):
        """Test adding user message."""
        memory.add_user_message("What is aspirin?")

        turns = memory.get_turns()
        assert len(turns) == 1
        assert turns[0].role == MessageRole.USER

    def test_add_assistant_message(self, memory):
        """Test adding assistant message."""
        memory.add_assistant_message("Aspirin is...")

        turns = memory.get_turns()
        assert len(turns) == 1
        assert turns[0].role == MessageRole.ASSISTANT

    def test_get_turns_limit(self, memory):
        """Test getting limited turns."""
        for i in range(10):
            memory.add_turn(MessageRole.USER, f"Message {i}")

        recent = memory.get_turns(3)

        assert len(recent) == 3
        assert recent[0].content == "Message 7"

    def test_get_context_messages(self, memory):
        """Test getting LangChain messages."""
        memory.add_user_message("Hello")
        memory.add_assistant_message("Hi!")

        messages = memory.get_context_messages()

        assert len(messages) == 2

    def test_get_context_string(self, memory):
        """Test getting context as string."""
        memory.add_user_message("Hello")
        memory.add_assistant_message("Hi there!")

        context = memory.get_context_string()

        assert "User: Hello" in context
        assert "Assistant: Hi there!" in context

    def test_drug_tracking(self, memory):
        """Test tracking drug mentions."""
        memory.add_turn(
            MessageRole.USER,
            "Tell me about metformin",
            metadata={"drug_names": ["metformin"]},
        )
        memory.add_turn(
            MessageRole.USER,
            "And aspirin",
            metadata={"drug_names": ["aspirin"]},
        )
        memory.add_turn(
            MessageRole.USER,
            "More about metformin",
            metadata={"drug_names": ["metformin"]},
        )

        assert memory.drug_mentions["metformin"] == 2
        assert memory.drug_mentions["aspirin"] == 1

    def test_max_turns_trimming(self):
        """Test trimming when exceeding max turns."""
        config = MemoryConfig(max_turns=5)
        memory = ConversationMemory(config=config)

        for i in range(10):
            memory.add_turn(MessageRole.USER, f"Message {i}")

        assert len(memory) == 5
        # Should keep most recent
        assert memory.turns[0].content == "Message 5"

    def test_get_relevant_context(self, memory):
        """Test getting relevant context."""
        memory.add_turn(MessageRole.USER, "What is metformin?")
        memory.add_turn(MessageRole.ASSISTANT, "Metformin is a diabetes drug.")
        memory.add_turn(MessageRole.USER, "What about aspirin?")
        memory.add_turn(MessageRole.ASSISTANT, "Aspirin is an NSAID.")
        memory.add_turn(MessageRole.USER, "Tell me more about metformin dosing")

        relevant = memory.get_relevant_context("metformin side effects", max_turns=2)

        # Should prioritize turns mentioning metformin
        contents = [t.content for t in relevant]
        assert any("metformin" in c.lower() for c in contents)

    def test_get_drug_context(self, memory):
        """Test getting drug-specific context."""
        memory.add_turn(
            MessageRole.USER,
            "Tell me about aspirin",
            metadata={"drug_names": ["aspirin"]},
        )
        memory.add_turn(MessageRole.ASSISTANT, "Aspirin is an NSAID...")
        memory.add_turn(
            MessageRole.USER,
            "What about metformin?",
            metadata={"drug_names": ["metformin"]},
        )

        aspirin_context = memory.get_drug_context("aspirin")

        assert len(aspirin_context) == 2  # Question and answer

    def test_clear_memory(self, memory):
        """Test clearing memory."""
        memory.add_turn(MessageRole.USER, "Hello")
        memory.add_turn(MessageRole.ASSISTANT, "Hi!")
        memory.drug_mentions["aspirin"] = 1

        memory.clear()

        assert len(memory) == 0
        assert len(memory.drug_mentions) == 0

    def test_serialize_deserialize(self, memory):
        """Test serialization and deserialization."""
        memory.add_turn(MessageRole.USER, "Hello")
        memory.add_turn(MessageRole.ASSISTANT, "Hi!")
        memory.summary = "Previous conversation about drugs"

        data = memory.to_dict()
        restored = ConversationMemory.from_dict(data)

        assert len(restored) == 2
        assert restored.summary == "Previous conversation about drugs"


# Session Tests
class TestSession:
    """Tests for Session."""

    @pytest.fixture
    def session(self):
        """Create a session instance."""
        return Session(
            session_id="test-session-123",
            memory=ConversationMemory(),
        )

    def test_create_session(self, session):
        """Test creating a session."""
        assert session.session_id == "test-session-123"
        assert session.memory is not None

    def test_session_touch(self, session):
        """Test updating last accessed time."""
        old_time = session.last_accessed
        session.touch()

        assert session.last_accessed >= old_time

    def test_session_expired(self):
        """Test session expiration check."""
        session = Session(
            session_id="test",
            memory=ConversationMemory(),
            last_accessed=datetime.utcnow() - timedelta(hours=25),
        )

        assert session.is_expired(ttl_hours=24) is True

    def test_session_not_expired(self):
        """Test session not expired."""
        session = Session(
            session_id="test",
            memory=ConversationMemory(),
        )

        assert session.is_expired(ttl_hours=24) is False

    def test_session_serialize(self, session):
        """Test session serialization."""
        session.memory.add_turn(MessageRole.USER, "Hello")

        data = session.to_dict()

        assert data["session_id"] == "test-session-123"
        assert len(data["memory"]["turns"]) == 1

    def test_session_deserialize(self, session):
        """Test session deserialization."""
        session.memory.add_turn(MessageRole.USER, "Hello")
        data = session.to_dict()

        restored = Session.from_dict(data)

        assert restored.session_id == session.session_id
        assert len(restored.memory) == 1


# InMemorySessionStore Tests
class TestInMemorySessionStore:
    """Tests for InMemorySessionStore."""

    @pytest.fixture
    def store(self):
        """Create a session store."""
        return InMemorySessionStore()

    @pytest.mark.asyncio
    async def test_set_and_get(self, store):
        """Test storing and retrieving session."""
        session = Session(
            session_id="test-123",
            memory=ConversationMemory(),
        )

        await store.set(session)
        retrieved = await store.get("test-123")

        assert retrieved is not None
        assert retrieved.session_id == "test-123"

    @pytest.mark.asyncio
    async def test_get_nonexistent(self, store):
        """Test getting nonexistent session."""
        result = await store.get("nonexistent")
        assert result is None

    @pytest.mark.asyncio
    async def test_delete(self, store):
        """Test deleting session."""
        session = Session(
            session_id="test-123",
            memory=ConversationMemory(),
        )
        await store.set(session)

        result = await store.delete("test-123")

        assert result is True
        assert await store.get("test-123") is None

    @pytest.mark.asyncio
    async def test_exists(self, store):
        """Test checking session existence."""
        session = Session(
            session_id="test-123",
            memory=ConversationMemory(),
        )
        await store.set(session)

        assert await store.exists("test-123") is True
        assert await store.exists("nonexistent") is False

    @pytest.mark.asyncio
    async def test_cleanup_expired(self, store):
        """Test cleaning up expired sessions."""
        # Add expired session
        expired = Session(
            session_id="expired",
            memory=ConversationMemory(),
            last_accessed=datetime.utcnow() - timedelta(hours=25),
        )
        await store.set(expired)

        # Add valid session
        valid = Session(
            session_id="valid",
            memory=ConversationMemory(),
        )
        await store.set(valid)

        cleaned = await store.cleanup_expired(ttl_hours=24)

        assert cleaned == 1
        assert await store.exists("expired") is False
        assert await store.exists("valid") is True


# SessionManager Tests
class TestSessionManager:
    """Tests for SessionManager."""

    @pytest.fixture
    def manager(self):
        """Create a session manager."""
        return SessionManager()

    @pytest.mark.asyncio
    async def test_create_session(self, manager):
        """Test creating a new session."""
        session = await manager.create_session()

        assert session is not None
        assert session.session_id is not None

    @pytest.mark.asyncio
    async def test_create_session_with_user(self, manager):
        """Test creating session with user ID."""
        session = await manager.create_session(user_id="user-123")

        assert session.user_id == "user-123"

    @pytest.mark.asyncio
    async def test_get_session(self, manager):
        """Test getting existing session."""
        created = await manager.create_session()
        retrieved = await manager.get_session(created.session_id)

        assert retrieved is not None
        assert retrieved.session_id == created.session_id

    @pytest.mark.asyncio
    async def test_get_or_create_existing(self, manager):
        """Test get_or_create with existing session."""
        created = await manager.create_session()
        retrieved = await manager.get_or_create(created.session_id)

        assert retrieved.session_id == created.session_id

    @pytest.mark.asyncio
    async def test_get_or_create_new(self, manager):
        """Test get_or_create creates new session."""
        session = await manager.get_or_create(session_id=None)

        assert session is not None

    @pytest.mark.asyncio
    async def test_add_message(self, manager):
        """Test adding message to session."""
        session = await manager.create_session()

        result = await manager.add_message(
            session.session_id,
            "user",
            "Hello!",
        )

        assert result is True

        history = await manager.get_conversation_history(session.session_id)
        assert len(history) == 1

    @pytest.mark.asyncio
    async def test_clear_session(self, manager):
        """Test clearing session memory."""
        session = await manager.create_session()
        await manager.add_message(session.session_id, "user", "Hello")

        result = await manager.clear_session(session.session_id)

        assert result is True
        history = await manager.get_conversation_history(session.session_id)
        assert len(history) == 0

    @pytest.mark.asyncio
    async def test_delete_session(self, manager):
        """Test deleting session."""
        session = await manager.create_session()

        result = await manager.delete_session(session.session_id)

        assert result is True
        assert await manager.get_session(session.session_id) is None

    @pytest.mark.asyncio
    async def test_get_session_stats(self, manager):
        """Test getting session statistics."""
        session = await manager.create_session()
        await manager.add_message(
            session.session_id,
            "user",
            "What is metformin?",
            metadata={"drug_names": ["metformin"]},
        )

        stats = await manager.get_session_stats(session.session_id)

        assert stats["session_id"] == session.session_id
        assert stats["turn_count"] == 1
        assert "metformin" in stats["drug_mentions"]
