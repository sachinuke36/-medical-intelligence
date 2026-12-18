"""
Session management for persistent conversation state.
"""

from typing import Optional, Dict, Any, List, Protocol
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from abc import ABC, abstractmethod
import json
import uuid

from config.logging_config import get_logger
from src.memory.conversation import ConversationMemory, MemoryConfig

logger = get_logger(__name__)


@dataclass
class Session:
    """
    User session containing conversation state.

    Attributes:
        session_id: Unique session identifier
        user_id: Optional user identifier
        memory: Conversation memory
        created_at: Session creation time
        last_accessed: Last access time
        metadata: Additional session data
    """

    session_id: str
    memory: ConversationMemory
    user_id: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    last_accessed: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def touch(self) -> None:
        """Update last accessed time."""
        self.last_accessed = datetime.utcnow()

    def is_expired(self, ttl_hours: int = 24) -> bool:
        """Check if session has expired."""
        expiry = self.last_accessed + timedelta(hours=ttl_hours)
        return datetime.utcnow() > expiry

    def to_dict(self) -> Dict[str, Any]:
        """Serialize session to dictionary."""
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "memory": self.memory.to_dict(),
            "created_at": self.created_at.isoformat(),
            "last_accessed": self.last_accessed.isoformat(),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Session":
        """Deserialize session from dictionary."""
        return cls(
            session_id=data["session_id"],
            user_id=data.get("user_id"),
            memory=ConversationMemory.from_dict(data.get("memory", {})),
            created_at=datetime.fromisoformat(data["created_at"]),
            last_accessed=datetime.fromisoformat(data["last_accessed"]),
            metadata=data.get("metadata", {}),
        )


class SessionStore(ABC):
    """Abstract base class for session storage backends."""

    @abstractmethod
    async def get(self, session_id: str) -> Optional[Session]:
        """Get session by ID."""
        pass

    @abstractmethod
    async def set(self, session: Session) -> None:
        """Store session."""
        pass

    @abstractmethod
    async def delete(self, session_id: str) -> bool:
        """Delete session."""
        pass

    @abstractmethod
    async def exists(self, session_id: str) -> bool:
        """Check if session exists."""
        pass

    @abstractmethod
    async def cleanup_expired(self, ttl_hours: int = 24) -> int:
        """Remove expired sessions."""
        pass


class InMemorySessionStore(SessionStore):
    """
    In-memory session storage.

    Suitable for development and single-instance deployments.
    Sessions are lost on restart.
    """

    def __init__(self):
        self._sessions: Dict[str, Session] = {}
        logger.info("Initialized InMemorySessionStore")

    async def get(self, session_id: str) -> Optional[Session]:
        """Get session by ID."""
        session = self._sessions.get(session_id)
        if session:
            session.touch()
        return session

    async def set(self, session: Session) -> None:
        """Store session."""
        self._sessions[session.session_id] = session

    async def delete(self, session_id: str) -> bool:
        """Delete session."""
        if session_id in self._sessions:
            del self._sessions[session_id]
            return True
        return False

    async def exists(self, session_id: str) -> bool:
        """Check if session exists."""
        return session_id in self._sessions

    async def cleanup_expired(self, ttl_hours: int = 24) -> int:
        """Remove expired sessions."""
        expired = [
            sid for sid, session in self._sessions.items()
            if session.is_expired(ttl_hours)
        ]
        for sid in expired:
            del self._sessions[sid]

        if expired:
            logger.info(f"Cleaned up {len(expired)} expired sessions")

        return len(expired)

    def get_all_session_ids(self) -> List[str]:
        """Get all session IDs (for debugging)."""
        return list(self._sessions.keys())


class RedisSessionStore(SessionStore):
    """
    Redis-backed session storage.

    Suitable for production multi-instance deployments.
    Requires redis-py async client.
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        prefix: str = "medical_session:",
        ttl_hours: int = 24,
    ):
        """
        Initialize Redis session store.

        Args:
            redis_url: Redis connection URL
            prefix: Key prefix for sessions
            ttl_hours: Default TTL for sessions
        """
        self.redis_url = redis_url
        self.prefix = prefix
        self.ttl_hours = ttl_hours
        self._redis = None

        logger.info(f"Initialized RedisSessionStore with prefix: {prefix}")

    async def _get_redis(self):
        """Get or create Redis connection."""
        if self._redis is None:
            try:
                import redis.asyncio as redis
                self._redis = redis.from_url(self.redis_url)
            except ImportError:
                raise ImportError(
                    "redis package required for RedisSessionStore. "
                    "Install with: pip install redis"
                )
        return self._redis

    def _key(self, session_id: str) -> str:
        """Generate Redis key for session."""
        return f"{self.prefix}{session_id}"

    async def get(self, session_id: str) -> Optional[Session]:
        """Get session by ID."""
        redis = await self._get_redis()
        data = await redis.get(self._key(session_id))

        if data:
            session = Session.from_dict(json.loads(data))
            session.touch()
            await self.set(session)  # Update last_accessed
            return session

        return None

    async def set(self, session: Session) -> None:
        """Store session."""
        redis = await self._get_redis()
        await redis.setex(
            self._key(session.session_id),
            timedelta(hours=self.ttl_hours),
            json.dumps(session.to_dict()),
        )

    async def delete(self, session_id: str) -> bool:
        """Delete session."""
        redis = await self._get_redis()
        result = await redis.delete(self._key(session_id))
        return result > 0

    async def exists(self, session_id: str) -> bool:
        """Check if session exists."""
        redis = await self._get_redis()
        return await redis.exists(self._key(session_id)) > 0

    async def cleanup_expired(self, ttl_hours: int = 24) -> int:
        """
        Remove expired sessions.

        Note: Redis handles expiry automatically via TTL,
        but this can be used for explicit cleanup.
        """
        # Redis TTL handles this automatically
        return 0

    async def close(self) -> None:
        """Close Redis connection."""
        if self._redis:
            await self._redis.close()
            self._redis = None


class SessionManager:
    """
    High-level session management interface.

    Usage:
        manager = SessionManager()

        # Create new session
        session = await manager.create_session()

        # Get or create session
        session = await manager.get_or_create(session_id)

        # Add message to session
        await manager.add_message(session_id, "user", "What is metformin?")
    """

    def __init__(
        self,
        store: Optional[SessionStore] = None,
        memory_config: Optional[MemoryConfig] = None,
        session_ttl_hours: int = 24,
    ):
        """
        Initialize session manager.

        Args:
            store: Session storage backend (default: InMemorySessionStore)
            memory_config: Configuration for conversation memory
            session_ttl_hours: Session TTL in hours
        """
        self.store = store or InMemorySessionStore()
        self.memory_config = memory_config or MemoryConfig()
        self.session_ttl_hours = session_ttl_hours

        logger.info("Initialized SessionManager")

    async def create_session(
        self,
        user_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Session:
        """
        Create a new session.

        Args:
            user_id: Optional user identifier
            metadata: Optional session metadata

        Returns:
            New session
        """
        session = Session(
            session_id=str(uuid.uuid4()),
            user_id=user_id,
            memory=ConversationMemory(config=self.memory_config),
            metadata=metadata or {},
        )

        await self.store.set(session)
        logger.info(f"Created session: {session.session_id}")

        return session

    async def get_session(self, session_id: str) -> Optional[Session]:
        """
        Get existing session.

        Args:
            session_id: Session identifier

        Returns:
            Session if found, None otherwise
        """
        return await self.store.get(session_id)

    async def get_or_create(
        self,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Session:
        """
        Get existing session or create new one.

        Args:
            session_id: Optional session ID to retrieve
            user_id: Optional user ID for new session

        Returns:
            Session (existing or new)
        """
        if session_id:
            session = await self.store.get(session_id)
            if session:
                return session

        return await self.create_session(user_id=user_id)

    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Add message to session.

        Args:
            session_id: Session identifier
            role: Message role (user/assistant)
            content: Message content
            metadata: Optional metadata

        Returns:
            True if successful
        """
        from src.memory.conversation import MessageRole

        session = await self.store.get(session_id)
        if not session:
            logger.warning(f"Session not found: {session_id}")
            return False

        role_enum = MessageRole(role)
        session.memory.add_turn(role_enum, content, metadata)

        await self.store.set(session)
        return True

    async def get_conversation_history(
        self,
        session_id: str,
        max_turns: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get conversation history for session.

        Args:
            session_id: Session identifier
            max_turns: Maximum turns to return

        Returns:
            List of message dictionaries
        """
        session = await self.store.get(session_id)
        if not session:
            return []

        turns = session.memory.get_turns(max_turns)
        return [t.to_dict() for t in turns]

    async def clear_session(self, session_id: str) -> bool:
        """
        Clear conversation history in session.

        Args:
            session_id: Session identifier

        Returns:
            True if successful
        """
        session = await self.store.get(session_id)
        if not session:
            return False

        session.memory.clear()
        await self.store.set(session)
        return True

    async def delete_session(self, session_id: str) -> bool:
        """
        Delete session.

        Args:
            session_id: Session identifier

        Returns:
            True if deleted
        """
        result = await self.store.delete(session_id)
        if result:
            logger.info(f"Deleted session: {session_id}")
        return result

    async def cleanup_expired(self) -> int:
        """
        Clean up expired sessions.

        Returns:
            Number of sessions cleaned up
        """
        return await self.store.cleanup_expired(self.session_ttl_hours)

    async def get_session_stats(self, session_id: str) -> Dict[str, Any]:
        """
        Get statistics for a session.

        Args:
            session_id: Session identifier

        Returns:
            Session statistics
        """
        session = await self.store.get(session_id)
        if not session:
            return {}

        return {
            "session_id": session.session_id,
            "user_id": session.user_id,
            "turn_count": len(session.memory),
            "created_at": session.created_at.isoformat(),
            "last_accessed": session.last_accessed.isoformat(),
            "drug_mentions": session.memory.drug_mentions,
            "has_summary": session.memory.summary is not None,
        }
