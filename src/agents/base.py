"""
Base agent interfaces and types.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any, TypeVar, Generic
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import uuid


class AgentType(str, Enum):
    """Types of specialized agents."""

    MEDICAL_LITERATURE = "medical_literature"
    DRUG_SAFETY = "drug_safety"
    CLINICAL_DECISION = "clinical_decision"
    CHAT = "chat"
    ROUTER = "router"


@dataclass
class Citation:
    """Citation for a piece of information."""

    source_name: str
    section_name: Optional[str] = None
    document_id: Optional[str] = None
    chunk_id: Optional[str] = None
    drug_names: List[str] = field(default_factory=list)
    url: Optional[str] = None
    relevance_score: float = 0.0

    def format(self) -> str:
        """Format citation as string."""
        parts = [f"Source: {self.source_name}"]
        if self.section_name:
            parts.append(f"Section: {self.section_name}")
        if self.drug_names:
            parts.append(f"Drug(s): {', '.join(self.drug_names)}")
        return f"[{', '.join(parts)}]"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "source_name": self.source_name,
            "section_name": self.section_name,
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "drug_names": self.drug_names,
            "url": self.url,
            "relevance_score": self.relevance_score,
        }


@dataclass
class AgentState:
    """
    State maintained by an agent during execution.

    Used for tracking context, intermediate results, and conversation history.
    """

    # Unique identifiers
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    # Input
    query: str = ""
    processed_query: Optional[str] = None

    # Retrieved context
    retrieved_documents: List[Dict[str, Any]] = field(default_factory=list)
    citations: List[Citation] = field(default_factory=list)

    # Generation
    response: str = ""
    intermediate_steps: List[Dict[str, Any]] = field(default_factory=list)

    # Metadata
    agent_type: Optional[AgentType] = None
    timestamp: datetime = field(default_factory=datetime.utcnow)
    execution_time_ms: float = 0.0

    # Conversation history (for chat agents)
    messages: List[Dict[str, str]] = field(default_factory=list)

    # Extracted entities
    drug_names: List[str] = field(default_factory=list)
    medical_terms: List[str] = field(default_factory=list)
    intent: str = "general"

    # Error handling
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)

    def add_step(self, step_name: str, data: Dict[str, Any]) -> None:
        """Add an intermediate step."""
        self.intermediate_steps.append({
            "step": step_name,
            "timestamp": datetime.utcnow().isoformat(),
            "data": data,
        })

    def add_citation(self, citation: Citation) -> None:
        """Add a citation."""
        self.citations.append(citation)

    def add_warning(self, warning: str) -> None:
        """Add a warning message."""
        self.warnings.append(warning)

    def to_dict(self) -> Dict[str, Any]:
        """Convert state to dictionary."""
        return {
            "session_id": self.session_id,
            "request_id": self.request_id,
            "query": self.query,
            "response": self.response,
            "agent_type": self.agent_type.value if self.agent_type else None,
            "citations": [c.to_dict() for c in self.citations],
            "drug_names": self.drug_names,
            "intent": self.intent,
            "execution_time_ms": self.execution_time_ms,
            "timestamp": self.timestamp.isoformat(),
            "error": self.error,
            "warnings": self.warnings,
        }


@dataclass
class AgentResponse:
    """Response from an agent."""

    content: str
    citations: List[Citation] = field(default_factory=list)
    confidence: float = 0.0
    agent_type: Optional[AgentType] = None

    # Metadata
    execution_time_ms: float = 0.0
    token_usage: Dict[str, int] = field(default_factory=dict)

    # Additional data
    metadata: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    # For follow-up
    suggested_queries: List[str] = field(default_factory=list)

    @property
    def has_citations(self) -> bool:
        """Check if response has citations."""
        return len(self.citations) > 0

    def format_with_citations(self) -> str:
        """Format response with inline citations."""
        if not self.citations:
            return self.content

        # Add citation list at end
        citation_list = "\n\n**Sources:**\n"
        for i, citation in enumerate(self.citations, 1):
            citation_list += f"{i}. {citation.format()}\n"

        return self.content + citation_list

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "content": self.content,
            "citations": [c.to_dict() for c in self.citations],
            "confidence": self.confidence,
            "agent_type": self.agent_type.value if self.agent_type else None,
            "execution_time_ms": self.execution_time_ms,
            "token_usage": self.token_usage,
            "metadata": self.metadata,
            "warnings": self.warnings,
            "suggested_queries": self.suggested_queries,
        }


@dataclass
class AgentConfig:
    """Configuration for agents."""

    # LLM settings
    model: str = "llama-3.3-70b-versatile"
    temperature: float = 0.1
    max_tokens: int = 4096

    # Retrieval settings
    top_k: int = 10
    rerank: bool = True
    score_threshold: float = 0.0

    # Response settings
    include_citations: bool = True
    include_disclaimer: bool = True
    max_response_length: int = 4000

    # Behavior
    verbose: bool = False
    stream: bool = False


# Type variable for agent input/output
InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class BaseAgent(ABC, Generic[InputT, OutputT]):
    """
    Abstract base class for all agents.

    Agents are specialized components that handle specific types
    of medical information queries using retrieval and LLM generation.
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        name: Optional[str] = None,
    ):
        """
        Initialize agent.

        Args:
            config: Agent configuration
            name: Agent name for logging
        """
        self.config = config or AgentConfig()
        self.name = name or self.__class__.__name__

    @property
    @abstractmethod
    def agent_type(self) -> AgentType:
        """Get the agent type."""
        pass

    @abstractmethod
    async def process(
        self,
        input_data: InputT,
        state: Optional[AgentState] = None,
    ) -> OutputT:
        """
        Process input and generate response.

        Args:
            input_data: Input data (query, etc.)
            state: Optional agent state

        Returns:
            Agent output
        """
        pass

    async def __call__(
        self,
        input_data: InputT,
        state: Optional[AgentState] = None,
    ) -> OutputT:
        """
        Call the agent.

        Args:
            input_data: Input data
            state: Optional state

        Returns:
            Agent output
        """
        return await self.process(input_data, state)

    def create_state(self, query: str) -> AgentState:
        """
        Create a new agent state.

        Args:
            query: User query

        Returns:
            New AgentState
        """
        return AgentState(
            query=query,
            agent_type=self.agent_type,
        )

    @abstractmethod
    async def health_check(self) -> bool:
        """
        Check if agent is healthy.

        Returns:
            True if healthy
        """
        pass
