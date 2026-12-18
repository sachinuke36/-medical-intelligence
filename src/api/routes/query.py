"""
Query processing endpoints.
"""

import uuid
import json
import asyncio
from datetime import datetime
from typing import Optional, AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse

from config.logging_config import get_logger
from src.api.models import (
    QueryRequest,
    QueryResponse,
    Citation,
    AgentResultResponse,
    FeedbackRequest,
    ErrorResponse,
    RouteType,
)
from src.api.dependencies import (
    get_supervisor,
    check_rate_limit,
    get_request_id,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/query", tags=["Query"])


@router.post(
    "",
    response_model=QueryResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
    summary="Process Query",
    description="Process a medical intelligence query through the multi-agent system",
)
async def process_query(
    request: QueryRequest,
    background_tasks: BackgroundTasks,
    supervisor=Depends(get_supervisor),
    _rate_limit=Depends(check_rate_limit),
    request_id: str = Depends(get_request_id),
) -> QueryResponse:
    """
    Process a user query through the medical intelligence system.

    The query is routed to appropriate specialized agents:
    - Medical Literature Agent: Drug information and research
    - Drug Safety Agent: Interactions and adverse effects
    - Clinical Decision Agent: Dosing and treatment guidance
    - Chat Agent: General conversation

    Args:
        request: Query request with text and options

    Returns:
        Processed response with content, citations, and warnings
    """
    start_time = datetime.utcnow()
    query_id = f"q-{uuid.uuid4().hex[:12]}"

    logger.info(
        "Processing query",
        query_id=query_id,
        request_id=request_id,
        query_length=len(request.query),
    )

    try:
        # Process through supervisor
        result = await supervisor.process(
            query=request.query,
            session_id=request.session_id,
        )

        # Check for errors
        if result.get("error") and not result.get("content"):
            raise HTTPException(
                status_code=500,
                detail=result["error"],
            )

        # Build citations
        citations = []
        if request.include_citations:
            for cite in result.get("citations", []):
                citations.append(Citation(
                    source=cite.get("source", "Unknown"),
                    title=cite.get("title"),
                    content=cite.get("content"),
                    url=cite.get("url"),
                    confidence=cite.get("confidence", 0.0),
                ))

        # Build agent results if debug enabled
        agent_results = None
        if request.include_debug:
            agent_results = []
            for ar in result.get("agent_results", []):
                agent_results.append(AgentResultResponse(
                    agent_type=ar.get("agent_type", "unknown"),
                    content=ar.get("content", ""),
                    confidence=ar.get("confidence", 0.0),
                    execution_time_ms=ar.get("execution_time_ms", 0.0),
                ))

        # Calculate execution time
        execution_time_ms = (datetime.utcnow() - start_time).total_seconds() * 1000

        # Parse route
        route = None
        route_str = result.get("route")
        if route_str:
            try:
                route = RouteType(route_str)
            except ValueError:
                route = None

        response = QueryResponse(
            query_id=query_id,
            content=result.get("content", ""),
            query=request.query,
            route=route,
            drug_names=result.get("drug_names", []),
            citations=citations,
            warnings=result.get("warnings", []),
            session_id=result.get("session_id"),
            agent_results=agent_results,
            execution_time_ms=execution_time_ms,
            timestamp=datetime.utcnow(),
        )

        logger.info(
            "Query processed successfully",
            query_id=query_id,
            route=route_str,
            execution_time_ms=execution_time_ms,
        )

        return response

    except HTTPException:
        raise

    except Exception as e:
        logger.exception(
            "Query processing failed",
            query_id=query_id,
            error=str(e),
        )
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process query: {str(e)}",
        )


@router.post(
    "/feedback",
    summary="Submit Feedback",
    description="Submit feedback for a query response",
)
async def submit_feedback(
    feedback: FeedbackRequest,
    request_id: str = Depends(get_request_id),
) -> dict:
    """
    Submit feedback for a query response.

    This helps improve the system over time.

    Args:
        feedback: Feedback data

    Returns:
        Confirmation
    """
    logger.info(
        "Feedback received",
        query_id=feedback.query_id,
        rating=feedback.rating,
        helpful=feedback.helpful,
    )

    # In production, this would store feedback for analysis
    return {
        "status": "received",
        "query_id": feedback.query_id,
        "message": "Thank you for your feedback",
    }


@router.get(
    "/routes",
    summary="List Routes",
    description="List available query routing options",
)
async def list_routes() -> dict:
    """
    List available query routes and their descriptions.

    Returns:
        Dictionary of routes and descriptions
    """
    return {
        "routes": {
            "medical_literature": "Drug information, indications, mechanism of action",
            "drug_safety": "Drug interactions, adverse effects, contraindications",
            "clinical_decision": "Dosing recommendations, treatment guidance",
            "chat": "General conversation and help",
            "multi_agent": "Complex queries requiring multiple agents",
        }
    }


@router.get(
    "/examples",
    summary="Query Examples",
    description="Get example queries for each route type",
)
async def get_examples() -> dict:
    """
    Get example queries for each route type.

    Useful for demonstrating system capabilities.

    Returns:
        Example queries by category
    """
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
            "What are the first-line treatments for hypertension?",
            "What monitoring is needed for warfarin therapy?",
        ],
        "chat": [
            "Hello",
            "What can you help me with?",
            "Thank you",
        ],
    }


@router.post(
    "/stream",
    summary="Process Query with Status Stream",
    description="Process a query with real-time status updates via Server-Sent Events",
)
async def process_query_stream(
    request: QueryRequest,
    supervisor=Depends(get_supervisor),
    _rate_limit=Depends(check_rate_limit),
    request_id: str = Depends(get_request_id),
):
    """
    Process a query with streaming status updates.

    Returns Server-Sent Events with:
    - status: Current processing stage
    - progress: Percentage complete
    - result: Final response (when complete)
    """
    query_id = f"q-{uuid.uuid4().hex[:12]}"

    async def generate_events() -> AsyncGenerator[str, None]:
        start_time = datetime.utcnow()

        try:
            # Initial status
            yield f"data: {json.dumps({'type': 'status', 'stage': 'started', 'message': 'Processing query...', 'progress': 5})}\n\n"

            # Clinical safety analysis
            yield f"data: {json.dumps({'type': 'status', 'stage': 'safety_analysis', 'message': 'Running clinical safety analysis...', 'progress': 10})}\n\n"
            await asyncio.sleep(0.1)

            # Entity extraction
            yield f"data: {json.dumps({'type': 'status', 'stage': 'entity_extraction', 'message': 'Extracting medications and conditions...', 'progress': 15})}\n\n"
            await asyncio.sleep(0.1)

            # Routing
            yield f"data: {json.dumps({'type': 'status', 'stage': 'routing', 'message': 'Determining query route...', 'progress': 20})}\n\n"
            await asyncio.sleep(0.1)

            # Start actual processing
            yield f"data: {json.dumps({'type': 'status', 'stage': 'retrieval', 'message': 'Retrieving relevant medical literature...', 'progress': 30})}\n\n"

            # Process through supervisor with status callback
            processing_task = asyncio.create_task(
                supervisor.process(
                    query=request.query,
                    session_id=request.session_id,
                )
            )

            # Send periodic status updates while processing
            progress = 30
            stages = [
                (40, 'drug_safety', 'Analyzing drug interactions...'),
                (55, 'clinical_decision', 'Processing clinical recommendations...'),
                (70, 'synthesis', 'Synthesizing response...'),
                (85, 'formatting', 'Formatting final response...'),
            ]
            stage_idx = 0

            while not processing_task.done():
                await asyncio.sleep(2)  # Check every 2 seconds
                if stage_idx < len(stages):
                    progress, stage, message = stages[stage_idx]
                    yield f"data: {json.dumps({'type': 'status', 'stage': stage, 'message': message, 'progress': progress})}\n\n"
                    stage_idx += 1

            result = await processing_task

            # Calculate execution time
            execution_time_ms = (datetime.utcnow() - start_time).total_seconds() * 1000

            # Build response
            response_data = {
                'type': 'result',
                'query_id': query_id,
                'content': result.get('content', ''),
                'route': result.get('route'),
                'drug_names': result.get('drug_names', []),
                'warnings': result.get('warnings', []),
                'execution_time_ms': execution_time_ms,
                'progress': 100,
            }

            yield f"data: {json.dumps({'type': 'status', 'stage': 'complete', 'message': 'Complete!', 'progress': 100})}\n\n"
            yield f"data: {json.dumps(response_data)}\n\n"

            logger.info(
                "Stream query processed",
                query_id=query_id,
                execution_time_ms=execution_time_ms,
            )

        except Exception as e:
            logger.exception("Stream processing failed", error=str(e))
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(
        generate_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Query-ID": query_id,
        },
    )
