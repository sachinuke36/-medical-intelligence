"""
Conversation memory management for maintaining context across turns.
"""

from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from config.logging_config import get_logger

logger = get_logger(__name__)


class MessageRole(str, Enum):
    """Role of message sender."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


@dataclass
class ConversationTurn:
    """
    Single turn in a conversation.

    Attributes:
        role: Who sent the message
        content: Message content
        timestamp: When the message was sent
        metadata: Additional data (citations, warnings, etc.)
    """

    role: MessageRole
    content: str
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "role": self.role.value,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConversationTurn":
        """Create from dictionary."""
        return cls(
            role=MessageRole(data["role"]),
            content=data["content"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            metadata=data.get("metadata", {}),
        )

    def to_langchain_message(self) -> BaseMessage:
        """Convert to LangChain message format."""
        if self.role == MessageRole.USER:
            return HumanMessage(content=self.content)
        elif self.role == MessageRole.ASSISTANT:
            return AIMessage(content=self.content)
        else:
            return SystemMessage(content=self.content)


@dataclass
class MemoryConfig:
    """Configuration for conversation memory."""

    max_turns: int = 20  # Maximum turns to keep in memory
    max_tokens: int = 4000  # Approximate max tokens for context
    summarize_after: int = 10  # Summarize after this many turns
    include_system_context: bool = True  # Include system context in memory
    decay_factor: float = 0.9  # Relevance decay for older messages


class ConversationMemory:
    """
    Manages conversation history with intelligent context management.

    Features:
    - Sliding window for recent messages
    - Automatic summarization of older context
    - Relevance-based message selection
    - Token budget management

    Usage:
        memory = ConversationMemory()
        memory.add_turn(MessageRole.USER, "What is metformin?")
        memory.add_turn(MessageRole.ASSISTANT, "Metformin is...")

        # Get context for next query
        context = memory.get_context_messages()
    """

    def __init__(self, config: Optional[MemoryConfig] = None):
        """
        Initialize conversation memory.

        Args:
            config: Memory configuration
        """
        self.config = config or MemoryConfig()
        self.turns: List[ConversationTurn] = []
        self.summary: Optional[str] = None
        self.summarized_turn_count: int = 0
        self.drug_mentions: Dict[str, int] = {}  # Track drug mentions
        self.topics: List[str] = []  # Track conversation topics

        logger.debug("Initialized ConversationMemory")

    def add_turn(
        self,
        role: MessageRole,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Add a turn to the conversation.

        Args:
            role: Message role (user/assistant/system)
            content: Message content
            metadata: Optional metadata
        """
        turn = ConversationTurn(
            role=role,
            content=content,
            metadata=metadata or {},
        )
        self.turns.append(turn)

        # Track drug mentions from metadata
        if metadata and "drug_names" in metadata:
            for drug in metadata["drug_names"]:
                self.drug_mentions[drug.lower()] = (
                    self.drug_mentions.get(drug.lower(), 0) + 1
                )

        # Trim if exceeding max turns
        if len(self.turns) > self.config.max_turns:
            self._trim_history()

        logger.debug(f"Added turn: {role.value}, total turns: {len(self.turns)}")

    def add_user_message(self, content: str, **metadata) -> None:
        """Add a user message."""
        self.add_turn(MessageRole.USER, content, metadata)

    def add_assistant_message(self, content: str, **metadata) -> None:
        """Add an assistant message."""
        self.add_turn(MessageRole.ASSISTANT, content, metadata)

    def get_turns(self, n: Optional[int] = None) -> List[ConversationTurn]:
        """
        Get conversation turns.

        Args:
            n: Number of recent turns (None for all)

        Returns:
            List of conversation turns
        """
        if n is None:
            return self.turns.copy()
        return self.turns[-n:]

    def get_context_messages(
        self,
        max_turns: Optional[int] = None,
        include_summary: bool = True,
    ) -> List[BaseMessage]:
        """
        Get messages formatted for LLM context.

        Args:
            max_turns: Maximum turns to include
            include_summary: Whether to include conversation summary

        Returns:
            List of LangChain messages
        """
        messages = []

        # Add summary of older context if available
        if include_summary and self.summary:
            messages.append(SystemMessage(
                content=f"Previous conversation summary: {self.summary}"
            ))

        # Get recent turns
        turns = self.get_turns(max_turns or self.config.max_turns)

        for turn in turns:
            messages.append(turn.to_langchain_message())

        return messages

    def get_context_string(
        self,
        max_turns: Optional[int] = None,
        include_summary: bool = True,
    ) -> str:
        """
        Get conversation context as a formatted string.

        Args:
            max_turns: Maximum turns to include
            include_summary: Whether to include conversation summary

        Returns:
            Formatted conversation string
        """
        parts = []

        if include_summary and self.summary:
            parts.append(f"[Previous context: {self.summary}]")
            parts.append("")

        turns = self.get_turns(max_turns or self.config.max_turns)

        for turn in turns:
            role_label = "User" if turn.role == MessageRole.USER else "Assistant"
            parts.append(f"{role_label}: {turn.content}")

        return "\n".join(parts)

    def get_relevant_context(
        self,
        query: str,
        max_turns: int = 5,
    ) -> List[ConversationTurn]:
        """
        Get context most relevant to the current query.

        Uses simple keyword matching and recency for relevance.

        Args:
            query: Current user query
            max_turns: Maximum turns to return

        Returns:
            Relevant conversation turns
        """
        if not self.turns:
            return []

        query_lower = query.lower()
        query_words = set(query_lower.split())

        # Score each turn by relevance
        scored_turns: List[Tuple[float, int, ConversationTurn]] = []

        for i, turn in enumerate(self.turns):
            # Recency score (more recent = higher)
            recency = (i + 1) / len(self.turns)

            # Keyword overlap score
            turn_words = set(turn.content.lower().split())
            overlap = len(query_words & turn_words) / max(len(query_words), 1)

            # Drug mention bonus
            drug_bonus = 0
            if turn.metadata.get("drug_names"):
                for drug in turn.metadata["drug_names"]:
                    if drug.lower() in query_lower:
                        drug_bonus += 0.3

            # Combined score
            score = (recency * 0.4) + (overlap * 0.4) + (drug_bonus * 0.2)
            scored_turns.append((score, i, turn))

        # Sort by score descending
        scored_turns.sort(key=lambda x: x[0], reverse=True)

        # Return top turns, maintaining original order
        selected = sorted(scored_turns[:max_turns], key=lambda x: x[1])
        return [turn for _, _, turn in selected]

    def get_drug_context(self, drug_name: str) -> List[ConversationTurn]:
        """
        Get all turns mentioning a specific drug.

        Args:
            drug_name: Drug to search for

        Returns:
            Turns mentioning the drug
        """
        drug_lower = drug_name.lower()
        relevant = []

        for turn in self.turns:
            # Check content
            if drug_lower in turn.content.lower():
                relevant.append(turn)
                continue

            # Check metadata
            if turn.metadata.get("drug_names"):
                if any(d.lower() == drug_lower for d in turn.metadata["drug_names"]):
                    relevant.append(turn)

        return relevant

    def _trim_history(self) -> None:
        """Trim history when exceeding max turns."""
        excess = len(self.turns) - self.config.max_turns

        if excess <= 0:
            return

        # Remove oldest turns
        removed = self.turns[:excess]
        self.turns = self.turns[excess:]

        logger.debug(f"Trimmed {excess} turns from history")

    async def summarize_history(self, llm) -> str:
        """
        Summarize older conversation history.

        Args:
            llm: LLM instance for summarization

        Returns:
            Summary of conversation
        """
        from src.llm.base import Message

        if len(self.turns) < self.config.summarize_after:
            return ""

        # Get turns to summarize (older half)
        cutoff = len(self.turns) // 2
        turns_to_summarize = self.turns[:cutoff]

        # Format for summarization
        conversation = "\n".join(
            f"{t.role.value}: {t.content[:200]}"
            for t in turns_to_summarize
        )

        prompt = f"""Summarize this medical conversation concisely, noting:
- Key drugs discussed
- Main questions asked
- Important information provided
- Any safety concerns mentioned

Conversation:
{conversation}

Summary (2-3 sentences):"""

        messages = [
            Message.system("You summarize medical conversations concisely."),
            Message.user(prompt),
        ]

        try:
            response = await llm.generate(messages, max_tokens=200)
            self.summary = response.content
            self.summarized_turn_count = cutoff

            # Remove summarized turns
            self.turns = self.turns[cutoff:]

            logger.info(f"Summarized {cutoff} turns")
            return self.summary

        except Exception as e:
            logger.warning(f"Failed to summarize: {e}")
            return ""

    def clear(self) -> None:
        """Clear all conversation history."""
        self.turns = []
        self.summary = None
        self.summarized_turn_count = 0
        self.drug_mentions = {}
        self.topics = []
        logger.debug("Cleared conversation memory")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize memory to dictionary."""
        return {
            "turns": [t.to_dict() for t in self.turns],
            "summary": self.summary,
            "summarized_turn_count": self.summarized_turn_count,
            "drug_mentions": self.drug_mentions,
            "topics": self.topics,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], config: Optional[MemoryConfig] = None) -> "ConversationMemory":
        """Deserialize memory from dictionary."""
        memory = cls(config=config)
        memory.turns = [ConversationTurn.from_dict(t) for t in data.get("turns", [])]
        memory.summary = data.get("summary")
        memory.summarized_turn_count = data.get("summarized_turn_count", 0)
        memory.drug_mentions = data.get("drug_mentions", {})
        memory.topics = data.get("topics", [])
        return memory

    def __len__(self) -> int:
        """Return number of turns."""
        return len(self.turns)

    def __bool__(self) -> bool:
        """Return True if memory has turns."""
        return len(self.turns) > 0
