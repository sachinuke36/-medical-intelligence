"""
Tests for FastAPI application and endpoints.
"""

import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
from fastapi.websockets import WebSocket

from src.api.main import create_app, app
from src.api.models import (
    QueryRequest,
    QueryResponse,
    SessionResponse,
    HealthResponse,
    RouteType,
)
from src.api.dependencies import ServiceContainer, get_container
from src.api.middleware import RequestLoggingMiddleware, MetricsMiddleware
from src.api.websocket import ConnectionManager, StreamingResponse


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_supervisor():
    """Create mock supervisor."""
    supervisor = AsyncMock()
    supervisor.process = AsyncMock(return_value={
        "content": "Metformin is an oral diabetes medication.",
        "route": "medical_literature",
        "drug_names": ["metformin"],
        "citations": [
            {
                "source": "FDA",
                "title": "Metformin Label",
                "content": "Drug information",
                "confidence": 0.95,
            }
        ],
        "warnings": [],
        "session_id": "test-session-123",
    })
    return supervisor


@pytest.fixture
def mock_session_manager():
    """Create mock session manager."""
    manager = AsyncMock()

    # Mock session object
    mock_session = MagicMock()
    mock_session.session_id = "test-session-123"
    mock_session.created_at = datetime.utcnow()
    mock_session.last_accessed = datetime.utcnow()
    mock_session.memory = MagicMock()
    mock_session.memory.__len__ = MagicMock(return_value=5)
    mock_session.memory.drug_mentions = ["metformin", "aspirin"]
    mock_session.memory.get_turns = MagicMock(return_value=[])

    manager.create_session = AsyncMock(return_value=mock_session)
    manager.get_session = AsyncMock(return_value=mock_session)
    manager.delete_session = AsyncMock(return_value=True)
    manager.clear_session = AsyncMock(return_value=True)
    manager.get_session_stats = AsyncMock(return_value={
        "total_turns": 5,
        "drug_mentions": 2,
        "duration_minutes": 10,
    })

    return manager


@pytest.fixture
def mock_container(mock_supervisor, mock_session_manager):
    """Create mock service container."""
    container = MagicMock(spec=ServiceContainer)
    container.supervisor = mock_supervisor
    container.session_manager = mock_session_manager
    container.health_check = AsyncMock(return_value={
        "supervisor": True,
        "llm": True,
        "retriever": True,
        "session_store": True,
    })
    return container


@pytest.fixture
def test_client(mock_container):
    """Create test client with mocked dependencies."""
    test_app = create_app()

    # Override dependencies
    def override_get_container():
        return mock_container

    def override_get_supervisor():
        return mock_container.supervisor

    def override_get_session_manager():
        return mock_container.session_manager

    from src.api.dependencies import get_supervisor, get_session_manager

    test_app.dependency_overrides[get_container] = override_get_container
    test_app.dependency_overrides[get_supervisor] = override_get_supervisor
    test_app.dependency_overrides[get_session_manager] = override_get_session_manager

    return TestClient(test_app)


# =============================================================================
# Root Endpoint Tests
# =============================================================================

class TestRootEndpoint:
    """Tests for root endpoint."""

    def test_root_returns_api_info(self, test_client):
        """Test root endpoint returns API information."""
        response = test_client.get("/")

        assert response.status_code == 200
        data = response.json()

        assert "name" in data
        assert "version" in data
        assert "docs" in data
        assert "health" in data
        assert data["docs"] == "/docs"
        assert data["health"] == "/health"

    def test_docs_endpoint_accessible(self, test_client):
        """Test OpenAPI docs are accessible."""
        response = test_client.get("/docs")
        assert response.status_code == 200

    def test_openapi_json_accessible(self, test_client):
        """Test OpenAPI JSON schema is accessible."""
        response = test_client.get("/openapi.json")
        assert response.status_code == 200

        data = response.json()
        assert "openapi" in data
        assert "paths" in data


# =============================================================================
# Health Endpoint Tests
# =============================================================================

class TestHealthEndpoints:
    """Tests for health check endpoints."""

    def test_health_check_healthy(self, test_client):
        """Test health check returns healthy status."""
        response = test_client.get("/health")

        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "healthy"
        assert "version" in data
        assert "timestamp" in data
        assert "components" in data

    def test_health_check_degraded(self, test_client, mock_container):
        """Test health check returns degraded when component unhealthy."""
        mock_container.health_check = AsyncMock(return_value={
            "supervisor": True,
            "llm": False,  # LLM unhealthy
            "retriever": True,
        })

        response = test_client.get("/health")

        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "degraded"

    def test_liveness_probe(self, test_client):
        """Test liveness probe returns OK."""
        response = test_client.get("/health/live")

        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "ok"

    def test_readiness_probe_ready(self, test_client):
        """Test readiness probe when ready."""
        response = test_client.get("/health/ready")

        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "ready"

    def test_readiness_probe_not_ready(self, test_client, mock_container):
        """Test readiness probe when not ready."""
        mock_container.health_check = AsyncMock(return_value={
            "supervisor": False,  # Critical component down
            "llm": True,
            "retriever": True,
        })

        response = test_client.get("/health/ready")

        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "not_ready"

    def test_metrics_endpoint(self, test_client):
        """Test metrics endpoint returns data."""
        response = test_client.get("/health/metrics")

        assert response.status_code == 200
        data = response.json()

        assert "total_queries" in data
        assert "average_latency_ms" in data


# =============================================================================
# Query Endpoint Tests
# =============================================================================

class TestQueryEndpoints:
    """Tests for query processing endpoints."""

    def test_process_query_success(self, test_client, mock_supervisor):
        """Test successful query processing."""
        response = test_client.post(
            "/query",
            json={
                "query": "What is metformin used for?",
                "include_citations": True,
            }
        )

        assert response.status_code == 200
        data = response.json()

        assert "query_id" in data
        assert "content" in data
        assert "query" in data
        assert data["query"] == "What is metformin used for?"
        assert "Metformin" in data["content"]

    def test_process_query_with_session(self, test_client, mock_supervisor):
        """Test query processing with session ID."""
        response = test_client.post(
            "/query",
            json={
                "query": "What are the side effects?",
                "session_id": "test-session-123",
            }
        )

        assert response.status_code == 200
        data = response.json()

        assert data["session_id"] == "test-session-123"

    def test_process_query_with_debug(self, test_client, mock_supervisor):
        """Test query processing with debug info."""
        mock_supervisor.process = AsyncMock(return_value={
            "content": "Test response",
            "route": "medical_literature",
            "drug_names": [],
            "citations": [],
            "warnings": [],
            "agent_results": [
                {
                    "agent_type": "medical_literature",
                    "content": "Agent response",
                    "confidence": 0.9,
                    "execution_time_ms": 150,
                }
            ],
        })

        response = test_client.post(
            "/query",
            json={
                "query": "Test query",
                "include_debug": True,
            }
        )

        assert response.status_code == 200
        data = response.json()

        assert "agent_results" in data
        assert len(data["agent_results"]) > 0

    def test_process_query_error(self, test_client, mock_supervisor):
        """Test query processing error handling."""
        mock_supervisor.process = AsyncMock(
            side_effect=Exception("Processing failed")
        )

        response = test_client.post(
            "/query",
            json={"query": "Test query"}
        )

        assert response.status_code == 500

    def test_query_routes_endpoint(self, test_client):
        """Test query routes listing."""
        response = test_client.get("/query/routes")

        assert response.status_code == 200
        data = response.json()

        assert "routes" in data
        routes = data["routes"]

        assert "medical_literature" in routes
        assert "drug_safety" in routes
        assert "clinical_decision" in routes
        assert "chat" in routes

    def test_query_examples_endpoint(self, test_client):
        """Test query examples endpoint."""
        response = test_client.get("/query/examples")

        assert response.status_code == 200
        data = response.json()

        assert "medical_literature" in data
        assert "drug_safety" in data
        assert "clinical_decision" in data
        assert "chat" in data

        # Check examples are lists
        assert isinstance(data["medical_literature"], list)
        assert len(data["medical_literature"]) > 0

    def test_submit_feedback(self, test_client):
        """Test feedback submission."""
        response = test_client.post(
            "/query/feedback",
            json={
                "query_id": "q-123456789012",
                "rating": 5,
                "helpful": True,
                "comment": "Very helpful response!",
            }
        )

        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "received"
        assert data["query_id"] == "q-123456789012"


# =============================================================================
# Session Endpoint Tests
# =============================================================================

class TestSessionEndpoints:
    """Tests for session management endpoints."""

    def test_create_session(self, test_client):
        """Test session creation."""
        response = test_client.post("/sessions")

        assert response.status_code == 200
        data = response.json()

        assert "session_id" in data
        assert "created_at" in data
        assert "turn_count" in data

    def test_create_session_with_user(self, test_client):
        """Test session creation with user ID."""
        response = test_client.post(
            "/sessions",
            json={
                "user_id": "user-123",
                "metadata": {"department": "cardiology"},
            }
        )

        assert response.status_code == 200
        data = response.json()

        assert "session_id" in data

    def test_get_session(self, test_client):
        """Test getting session details."""
        response = test_client.get("/sessions/test-session-123")

        assert response.status_code == 200
        data = response.json()

        assert data["session_id"] == "test-session-123"
        assert "turn_count" in data
        assert "drug_mentions" in data

    def test_get_session_not_found(self, test_client, mock_container):
        """Test getting non-existent session."""
        mock_container.session_manager.get_session = AsyncMock(return_value=None)

        response = test_client.get("/sessions/nonexistent")

        assert response.status_code == 404

    def test_get_session_history(self, test_client):
        """Test getting session history."""
        response = test_client.get("/sessions/test-session-123/history")

        assert response.status_code == 200
        data = response.json()

        assert data["session_id"] == "test-session-123"
        assert "turns" in data
        assert "total_turns" in data

    def test_delete_session(self, test_client):
        """Test session deletion."""
        response = test_client.delete("/sessions/test-session-123")

        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "deleted"
        assert data["session_id"] == "test-session-123"

    def test_delete_session_not_found(self, test_client, mock_container):
        """Test deleting non-existent session."""
        mock_container.session_manager.delete_session = AsyncMock(return_value=False)

        response = test_client.delete("/sessions/nonexistent")

        assert response.status_code == 404

    def test_clear_session(self, test_client):
        """Test clearing session history."""
        response = test_client.post("/sessions/test-session-123/clear")

        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "cleared"

    def test_get_session_stats(self, test_client):
        """Test getting session statistics."""
        response = test_client.get("/sessions/test-session-123/stats")

        assert response.status_code == 200
        data = response.json()

        assert "total_turns" in data
        assert "drug_mentions" in data


# =============================================================================
# WebSocket Tests
# =============================================================================

class TestWebSocket:
    """Tests for WebSocket functionality."""

    def test_connection_manager_connect(self):
        """Test connection manager connect."""
        manager = ConnectionManager()

        assert len(manager.active_connections) == 0

    def test_connection_manager_disconnect(self):
        """Test connection manager disconnect."""
        manager = ConnectionManager()

        # Add mock connection
        manager.active_connections["client-1"] = MagicMock()

        # Disconnect
        manager.disconnect("client-1")

        assert "client-1" not in manager.active_connections

    def test_connection_manager_disconnect_nonexistent(self):
        """Test disconnecting non-existent client."""
        manager = ConnectionManager()

        # Should not raise
        manager.disconnect("nonexistent")

    @pytest.mark.asyncio
    async def test_send_message_to_client(self):
        """Test sending message to specific client."""
        manager = ConnectionManager()

        mock_ws = AsyncMock()
        manager.active_connections["client-1"] = mock_ws

        await manager.send_message("client-1", {"type": "test"})

        mock_ws.send_json.assert_called_once_with({"type": "test"})

    @pytest.mark.asyncio
    async def test_send_message_to_nonexistent_client(self):
        """Test sending to non-existent client."""
        manager = ConnectionManager()

        # Should not raise
        await manager.send_message("nonexistent", {"type": "test"})

    @pytest.mark.asyncio
    async def test_broadcast_message(self):
        """Test broadcasting to all clients."""
        manager = ConnectionManager()

        mock_ws1 = AsyncMock()
        mock_ws2 = AsyncMock()

        manager.active_connections["client-1"] = mock_ws1
        manager.active_connections["client-2"] = mock_ws2

        await manager.broadcast({"type": "broadcast"})

        mock_ws1.send_json.assert_called_once_with({"type": "broadcast"})
        mock_ws2.send_json.assert_called_once_with({"type": "broadcast"})


# =============================================================================
# Streaming Response Tests
# =============================================================================

class TestStreamingResponse:
    """Tests for streaming response helper."""

    @pytest.mark.asyncio
    async def test_streaming_response_context(self):
        """Test streaming response context manager."""
        mock_ws = AsyncMock()

        async with StreamingResponse(mock_ws, "query-123") as stream:
            await stream.send_chunk("Hello")
            await stream.send_chunk("World")

        # Check start message
        assert mock_ws.send_json.call_count >= 3  # start, 2 chunks, done

    @pytest.mark.asyncio
    async def test_streaming_response_send_citation(self):
        """Test sending citation in stream."""
        mock_ws = AsyncMock()
        stream = StreamingResponse(mock_ws, "query-123")

        await stream.send_citation({
            "source": "FDA",
            "title": "Drug Label",
        })

        mock_ws.send_json.assert_called_with({
            "type": "citation",
            "query_id": "query-123",
            "citation": {
                "source": "FDA",
                "title": "Drug Label",
            },
        })

    @pytest.mark.asyncio
    async def test_streaming_response_send_warning(self):
        """Test sending warning in stream."""
        mock_ws = AsyncMock()
        stream = StreamingResponse(mock_ws, "query-123")

        await stream.send_warning("Drug interaction detected")

        mock_ws.send_json.assert_called_with({
            "type": "warning",
            "query_id": "query-123",
            "warning": "Drug interaction detected",
        })

    @pytest.mark.asyncio
    async def test_streaming_response_send_metadata(self):
        """Test sending metadata in stream."""
        mock_ws = AsyncMock()
        stream = StreamingResponse(mock_ws, "query-123")

        await stream.send_metadata({"agent": "medical_literature"})

        mock_ws.send_json.assert_called_with({
            "type": "metadata",
            "query_id": "query-123",
            "metadata": {"agent": "medical_literature"},
        })


# =============================================================================
# Pydantic Model Tests
# =============================================================================

class TestModels:
    """Tests for Pydantic models."""

    def test_query_request_validation(self):
        """Test query request model validation."""
        request = QueryRequest(query="What is metformin?")

        assert request.query == "What is metformin?"
        assert request.include_citations is True  # Default
        assert request.include_debug is False  # Default

    def test_query_request_with_session(self):
        """Test query request with session ID."""
        request = QueryRequest(
            query="Follow up question",
            session_id="session-123",
        )

        assert request.session_id == "session-123"

    def test_query_response_model(self):
        """Test query response model."""
        response = QueryResponse(
            query_id="q-123",
            content="Response content",
            query="Original query",
            route=RouteType.MEDICAL_LITERATURE,
            drug_names=["metformin"],
            citations=[],
            warnings=[],
            execution_time_ms=150.5,
            timestamp=datetime.utcnow(),
        )

        assert response.query_id == "q-123"
        assert response.route == RouteType.MEDICAL_LITERATURE

    def test_health_response_model(self):
        """Test health response model."""
        response = HealthResponse(
            status="healthy",
            version="1.0.0",
            timestamp=datetime.utcnow(),
            components={"llm": True, "retriever": True},
        )

        assert response.status == "healthy"
        assert response.components["llm"] is True


# =============================================================================
# Service Container Tests
# =============================================================================

class TestServiceContainer:
    """Tests for service container."""

    def test_container_initialization(self):
        """Test container lazy initialization."""
        with patch('src.api.dependencies.get_settings') as mock_settings:
            mock_settings.return_value = MagicMock(
                groq_api_key="test-key",
                redis_url=None,
            )

            container = ServiceContainer()

            # Should not initialize until accessed
            assert container._supervisor is None

    @pytest.mark.asyncio
    async def test_container_health_check(self):
        """Test container health check."""
        container = ServiceContainer()
        container._supervisor = MagicMock()

        # Mock supervisor health
        container._supervisor.health_check = AsyncMock(return_value=True)

        health = await container.health_check()

        assert isinstance(health, dict)
        assert "supervisor" in health


# =============================================================================
# Middleware Tests
# =============================================================================

class TestMiddleware:
    """Tests for custom middleware."""

    def test_metrics_middleware_tracks_requests(self, test_client):
        """Test metrics middleware tracks requests."""
        # Make several requests
        test_client.get("/")
        test_client.get("/health")
        test_client.get("/health/live")

        # Check metrics
        response = test_client.get("/health/metrics")
        data = response.json()

        # Metrics should be tracked
        assert "total_queries" in data


# =============================================================================
# Error Handling Tests
# =============================================================================

class TestErrorHandling:
    """Tests for error handling."""

    def test_value_error_returns_400(self, test_client, mock_supervisor):
        """Test ValueError returns 400 status."""
        mock_supervisor.process = AsyncMock(
            side_effect=ValueError("Invalid input")
        )

        response = test_client.post(
            "/query",
            json={"query": "Test"}
        )

        assert response.status_code == 400

    def test_general_exception_returns_500(self, test_client, mock_supervisor):
        """Test general exception returns 500 status."""
        mock_supervisor.process = AsyncMock(
            side_effect=RuntimeError("Unexpected error")
        )

        response = test_client.post(
            "/query",
            json={"query": "Test"}
        )

        assert response.status_code == 500


# =============================================================================
# CORS Tests
# =============================================================================

class TestCORS:
    """Tests for CORS configuration."""

    def test_cors_headers_present(self, test_client):
        """Test CORS headers are present."""
        response = test_client.options(
            "/query",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            }
        )

        # FastAPI handles CORS preflight
        assert response.status_code in [200, 405]  # Depends on config


# =============================================================================
# Integration Tests
# =============================================================================

class TestIntegration:
    """Integration tests for API flow."""

    def test_full_query_flow(self, test_client, mock_supervisor):
        """Test complete query flow."""
        # 1. Create session
        session_response = test_client.post("/sessions")
        assert session_response.status_code == 200
        session_id = session_response.json()["session_id"]

        # 2. Submit query
        query_response = test_client.post(
            "/query",
            json={
                "query": "What is metformin?",
                "session_id": session_id,
                "include_citations": True,
            }
        )
        assert query_response.status_code == 200
        query_data = query_response.json()

        assert "content" in query_data
        assert query_data["query"] == "What is metformin?"

        # 3. Submit feedback
        feedback_response = test_client.post(
            "/query/feedback",
            json={
                "query_id": query_data["query_id"],
                "rating": 5,
                "helpful": True,
            }
        )
        assert feedback_response.status_code == 200

        # 4. Check session stats
        stats_response = test_client.get(f"/sessions/{session_id}/stats")
        assert stats_response.status_code == 200

        # 5. Clear session
        clear_response = test_client.post(f"/sessions/{session_id}/clear")
        assert clear_response.status_code == 200

        # 6. Delete session
        delete_response = test_client.delete(f"/sessions/{session_id}")
        assert delete_response.status_code == 200
