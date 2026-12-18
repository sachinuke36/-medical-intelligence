"""
LangGraph state definitions for multi-agent orchestration.
"""

from typing import List, Optional, Dict, Any, Annotated, Sequence
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import operator

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph import add_messages


class MessageType(str, Enum):
    """Types of messages in the conversation."""

    HUMAN = "human"
    AI = "ai"
    SYSTEM = "system"
    TOOL = "tool"


class RouteDecision(str, Enum):
    """Routing decisions for query handling."""

    MEDICAL_LITERATURE = "medical_literature"
    DRUG_SAFETY = "drug_safety"
    CLINICAL_DECISION = "clinical_decision"
    CHAT = "chat"
    MULTI_AGENT = "multi_agent"  # Requires multiple agents
    CLARIFY = "clarify"  # Need more information


@dataclass
class AgentResult:
    """Result from an individual agent."""

    agent_type: str
    content: str
    citations: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    execution_time_ms: float = 0.0


@dataclass
class GraphState:
    """
    State maintained throughout the graph execution.

    This state flows through all nodes in the LangGraph workflow,
    accumulating information as each agent processes the query.

    Attributes:
        messages: Conversation history (uses LangGraph's add_messages reducer)
        query: Current user query
        route: Routing decision for the query
        drug_names: Extracted drug names
        intent: Classified intent
        agent_results: Results from each agent that processed the query
        final_response: Synthesized final response
        citations: Aggregated citations from all agents
        warnings: Safety warnings to include
        requires_disclaimer: Whether medical disclaimer is needed
        session_id: Unique session identifier
        turn_count: Number of conversation turns
        error: Error message if any
    """

    # Conversation messages - uses LangGraph reducer for accumulation
    messages: Annotated[Sequence[BaseMessage], add_messages] = field(default_factory=list)

    # Current query information
    query: str = ""
    processed_query: str = ""

    # Routing
    route: Optional[RouteDecision] = None
    routes_needed: List[RouteDecision] = field(default_factory=list)

    # Extracted entities
    drug_names: List[str] = field(default_factory=list)
    medical_terms: List[str] = field(default_factory=list)
    intent: str = "general"

    # Agent results
    agent_results: List[AgentResult] = field(default_factory=list)

    # Final output
    final_response: str = ""
    citations: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    requires_disclaimer: bool = True

    # Session management
    session_id: str = ""
    turn_count: int = 0
    timestamp: datetime = field(default_factory=datetime.utcnow)

    # Error handling
    error: Optional[str] = None

    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_agent_result(self, result: AgentResult) -> None:
        """Add result from an agent."""
        self.agent_results.append(result)
        # Accumulate citations
        self.citations.extend(result.citations)
        # Accumulate warnings from metadata
        if "warnings" in result.metadata:
            self.warnings.extend(result.metadata["warnings"])

    def get_agent_result(self, agent_type: str) -> Optional[AgentResult]:
        """Get result from a specific agent."""
        for result in self.agent_results:
            if result.agent_type == agent_type:
                return result
        return None

    def has_major_warnings(self) -> bool:
        """Check if there are major safety warnings."""
        major_keywords = ["black box", "contraindicated", "fatal", "life-threatening"]
        for warning in self.warnings:
            if any(kw in warning.lower() for kw in major_keywords):
                return True
        return False

    def to_dict(self) -> Dict[str, Any]:
        """Convert state to dictionary for serialization."""
        return {
            "query": self.query,
            "route": self.route.value if self.route else None,
            "drug_names": self.drug_names,
            "intent": self.intent,
            "final_response": self.final_response,
            "citations": self.citations,
            "warnings": self.warnings,
            "session_id": self.session_id,
            "turn_count": self.turn_count,
            "error": self.error,
        }


# Type alias for LangGraph compatibility
# LangGraph uses TypedDict, but we'll use our dataclass and convert as needed
from typing import TypedDict


class GraphStateDict(TypedDict, total=False):
    """TypedDict version for LangGraph compatibility."""

    messages: Annotated[Sequence[BaseMessage], add_messages]
    query: str
    processed_query: str
    route: Optional[str]
    routes_needed: List[str]
    drug_names: List[str]
    medical_terms: List[str]
    intent: str
    agent_results: List[Dict[str, Any]]
    final_response: str
    citations: List[Dict[str, Any]]
    warnings: List[str]
    requires_disclaimer: bool
    session_id: str
    turn_count: int
    error: Optional[str]
    metadata: Dict[str, Any]


def create_initial_state(
    query: str,
    session_id: str = "",
    messages: Optional[List[BaseMessage]] = None,
) -> Dict[str, Any]:
    """
    Create initial state for a new query.

    Args:
        query: User query
        session_id: Session identifier
        messages: Optional conversation history

    Returns:
        Initial state dictionary
    """
    import uuid

    return {
        "messages": messages or [HumanMessage(content=query)],
        "query": query,
        "processed_query": "",
        "route": None,
        "routes_needed": [],
        "drug_names": [],
        "medical_terms": [],
        "intent": "general",
        "agent_results": [],
        "final_response": "",
        "citations": [],
        "warnings": [],
        "requires_disclaimer": True,
        "session_id": session_id or str(uuid.uuid4()),
        "turn_count": 1,
        "error": None,
        "metadata": {},
    }
