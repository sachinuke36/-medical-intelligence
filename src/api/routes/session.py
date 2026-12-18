"""
Session management endpoints.
"""

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException

from config.logging_config import get_logger
from src.api.models import (
    SessionResponse,
    SessionCreateRequest,
    ConversationHistoryResponse,
    ConversationTurnResponse,
    ErrorResponse,
)
from src.api.dependencies import get_session_manager

logger = get_logger(__name__)

router = APIRouter(prefix="/sessions", tags=["Sessions"])


@router.post(
    "",
    response_model=SessionResponse,
    summary="Create Session",
    description="Create a new conversation session",
)
async def create_session(
    request: Optional[SessionCreateRequest] = None,
    session_manager=Depends(get_session_manager),
) -> SessionResponse:
    """
    Create a new conversation session.

    Sessions maintain conversation history across multiple queries.

    Args:
        request: Optional session creation parameters

    Returns:
        New session details
    """
    user_id = request.user_id if request else None
    metadata = request.metadata if request else None

    session = await session_manager.create_session(
        user_id=user_id,
        metadata=metadata,
    )

    logger.info(f"Created session: {session.session_id}")

    return SessionResponse(
        session_id=session.session_id,
        created_at=session.created_at,
        last_accessed=session.last_accessed,
        turn_count=len(session.memory),
        drug_mentions=session.memory.drug_mentions,
    )


@router.get(
    "/{session_id}",
    response_model=SessionResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Session not found"},
    },
    summary="Get Session",
    description="Get session details",
)
async def get_session(
    session_id: str,
    session_manager=Depends(get_session_manager),
) -> SessionResponse:
    """
    Get details of an existing session.

    Args:
        session_id: Session identifier

    Returns:
        Session details
    """
    session = await session_manager.get_session(session_id)

    if not session:
        raise HTTPException(
            status_code=404,
            detail=f"Session not found: {session_id}",
        )

    return SessionResponse(
        session_id=session.session_id,
        created_at=session.created_at,
        last_accessed=session.last_accessed,
        turn_count=len(session.memory),
        drug_mentions=session.memory.drug_mentions,
    )


@router.get(
    "/{session_id}/history",
    response_model=ConversationHistoryResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Session not found"},
    },
    summary="Get Conversation History",
    description="Get conversation history for a session",
)
async def get_history(
    session_id: str,
    max_turns: Optional[int] = None,
    session_manager=Depends(get_session_manager),
) -> ConversationHistoryResponse:
    """
    Get conversation history for a session.

    Args:
        session_id: Session identifier
        max_turns: Maximum number of turns to return

    Returns:
        Conversation history
    """
    session = await session_manager.get_session(session_id)

    if not session:
        raise HTTPException(
            status_code=404,
            detail=f"Session not found: {session_id}",
        )

    turns = session.memory.get_turns(max_turns)

    turn_responses = [
        ConversationTurnResponse(
            role=turn.role.value,
            content=turn.content,
            timestamp=turn.timestamp,
        )
        for turn in turns
    ]

    return ConversationHistoryResponse(
        session_id=session_id,
        turns=turn_responses,
        total_turns=len(session.memory),
    )


@router.delete(
    "/{session_id}",
    summary="Delete Session",
    description="Delete a session and its conversation history",
)
async def delete_session(
    session_id: str,
    session_manager=Depends(get_session_manager),
) -> dict:
    """
    Delete a session.

    This permanently removes the session and its conversation history.

    Args:
        session_id: Session identifier

    Returns:
        Deletion confirmation
    """
    deleted = await session_manager.delete_session(session_id)

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Session not found: {session_id}",
        )

    logger.info(f"Deleted session: {session_id}")

    return {
        "status": "deleted",
        "session_id": session_id,
    }


@router.post(
    "/{session_id}/clear",
    summary="Clear Session History",
    description="Clear conversation history while keeping the session",
)
async def clear_session(
    session_id: str,
    session_manager=Depends(get_session_manager),
) -> dict:
    """
    Clear conversation history for a session.

    The session remains active but history is cleared.

    Args:
        session_id: Session identifier

    Returns:
        Confirmation
    """
    cleared = await session_manager.clear_session(session_id)

    if not cleared:
        raise HTTPException(
            status_code=404,
            detail=f"Session not found: {session_id}",
        )

    logger.info(f"Cleared session history: {session_id}")

    return {
        "status": "cleared",
        "session_id": session_id,
    }


@router.get(
    "/{session_id}/stats",
    summary="Get Session Statistics",
    description="Get detailed statistics for a session",
)
async def get_session_stats(
    session_id: str,
    session_manager=Depends(get_session_manager),
) -> dict:
    """
    Get detailed statistics for a session.

    Includes drug mentions, turn counts, and other analytics.

    Args:
        session_id: Session identifier

    Returns:
        Session statistics
    """
    stats = await session_manager.get_session_stats(session_id)

    if not stats:
        raise HTTPException(
            status_code=404,
            detail=f"Session not found: {session_id}",
        )

    return stats
