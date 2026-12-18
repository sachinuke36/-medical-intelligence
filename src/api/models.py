"""
Pydantic models for API request/response schemas.
"""

from typing import List, Optional, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field
from enum import Enum


# Enums
class RouteType(str, Enum):
    """Query route types."""
    MEDICAL_LITERATURE = "medical_literature"
    DRUG_SAFETY = "drug_safety"
    CLINICAL_DECISION = "clinical_decision"
    CHAT = "chat"
    MULTI_AGENT = "multi_agent"


class RiskLevel(str, Enum):
    """Medical risk levels."""
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


# Request Models
class QueryRequest(BaseModel):
    """Request model for query endpoint."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="User query text",
        examples=["What is metformin used for?"],
    )
    session_id: Optional[str] = Field(
        None,
        description="Session ID for conversation continuity",
    )
    include_citations: bool = Field(
        True,
        description="Whether to include citations in response",
    )
    include_debug: bool = Field(
        False,
        description="Whether to include debug information",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What are the drug interactions for warfarin?",
                "session_id": "abc123",
                "include_citations": True,
            }
        }


class FeedbackRequest(BaseModel):
    """Request model for feedback endpoint."""

    query_id: str = Field(..., description="ID of the query to provide feedback for")
    rating: int = Field(..., ge=1, le=5, description="Rating from 1-5")
    feedback_text: Optional[str] = Field(None, description="Optional feedback text")
    helpful: Optional[bool] = Field(None, description="Was the response helpful?")


class SessionCreateRequest(BaseModel):
    """Request model for session creation."""

    user_id: Optional[str] = Field(None, description="Optional user identifier")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Session metadata")


# Response Models
class Citation(BaseModel):
    """Citation model."""

    source: str = Field(..., description="Source name")
    title: Optional[str] = Field(None, description="Document title")
    content: Optional[str] = Field(None, description="Relevant content snippet")
    url: Optional[str] = Field(None, description="Source URL if available")
    confidence: float = Field(0.0, description="Citation confidence score")


class AgentResultResponse(BaseModel):
    """Agent result in response."""

    agent_type: str = Field(..., description="Type of agent that produced this result")
    content: str = Field(..., description="Agent response content")
    confidence: float = Field(0.0, description="Confidence score")
    execution_time_ms: float = Field(0.0, description="Execution time in milliseconds")


class QueryResponse(BaseModel):
    """Response model for query endpoint."""

    query_id: str = Field(..., description="Unique query identifier")
    content: str = Field(..., description="Response content")
    query: str = Field(..., description="Original query")
    route: Optional[RouteType] = Field(None, description="Query routing decision")
    drug_names: List[str] = Field(default_factory=list, description="Detected drug names")
    citations: List[Citation] = Field(default_factory=list, description="Source citations")
    warnings: List[str] = Field(default_factory=list, description="Medical warnings")
    session_id: Optional[str] = Field(None, description="Session ID")
    agent_results: Optional[List[AgentResultResponse]] = Field(
        None,
        description="Results from individual agents (if debug enabled)",
    )
    execution_time_ms: float = Field(0.0, description="Total execution time")
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    class Config:
        json_schema_extra = {
            "example": {
                "query_id": "q-12345",
                "content": "Metformin is a medication used to treat type 2 diabetes...",
                "query": "What is metformin?",
                "route": "medical_literature",
                "drug_names": ["metformin"],
                "citations": [{"source": "FDA", "title": "Metformin Label"}],
                "warnings": [],
                "session_id": "abc123",
                "execution_time_ms": 1250.5,
            }
        }


class StreamChunk(BaseModel):
    """Streaming response chunk."""

    type: str = Field(..., description="Chunk type: 'content', 'citation', 'done'")
    content: Optional[str] = Field(None, description="Content chunk")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")


class SessionResponse(BaseModel):
    """Response model for session endpoints."""

    session_id: str = Field(..., description="Session identifier")
    created_at: datetime = Field(..., description="Session creation time")
    last_accessed: datetime = Field(..., description="Last access time")
    turn_count: int = Field(0, description="Number of conversation turns")
    drug_mentions: Dict[str, int] = Field(
        default_factory=dict,
        description="Drugs mentioned in conversation",
    )


class ConversationTurnResponse(BaseModel):
    """Single conversation turn."""

    role: str = Field(..., description="Message role (user/assistant)")
    content: str = Field(..., description="Message content")
    timestamp: datetime = Field(..., description="Message timestamp")


class ConversationHistoryResponse(BaseModel):
    """Response model for conversation history."""

    session_id: str
    turns: List[ConversationTurnResponse]
    total_turns: int


class HealthResponse(BaseModel):
    """Response model for health check."""

    status: str = Field(..., description="Overall status")
    version: str = Field(..., description="API version")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    components: Dict[str, bool] = Field(
        default_factory=dict,
        description="Component health status",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "version": "1.0.0",
                "components": {
                    "llm": True,
                    "retrieval": True,
                    "database": True,
                },
            }
        }


class ErrorResponse(BaseModel):
    """Error response model."""

    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional details")
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    class Config:
        json_schema_extra = {
            "example": {
                "error": "ValidationError",
                "message": "Query cannot be empty",
                "details": {"field": "query"},
            }
        }


class MetricsResponse(BaseModel):
    """Response model for metrics endpoint."""

    total_queries: int = Field(0, description="Total queries processed")
    active_sessions: int = Field(0, description="Active sessions")
    average_latency_ms: float = Field(0.0, description="Average response latency")
    queries_by_route: Dict[str, int] = Field(
        default_factory=dict,
        description="Query count by route",
    )
    uptime_seconds: float = Field(0.0, description="Server uptime")
