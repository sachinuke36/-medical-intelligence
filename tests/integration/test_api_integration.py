"""
Integration tests for API endpoints.

These tests verify API behavior with mocked dependencies.
"""

import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient

pytestmark = pytest.mark.integration


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_supervisor():
    """Create mock supervisor for integration tests."""
    supervisor = AsyncMock()
    supervisor.process = AsyncMock(return_value={
        "content": "Metformin is a diabetes medication used to lower blood sugar.",
        "route": "medical_literature",
        "drug_names": ["metformin"],
        "citations": [
            {
                "source": "FDA Drug Label",
                "title": "Metformin Hydrochloride",
                "confidence": 0.95,
            }
        ],
        "warnings": [],
        "session_id": "test-session-123",
    })
    supervisor.health_check = AsyncMock(return_value=True)
    return supervisor


@pytest.fixture
def mock_session_manager():
    """Create mock session manager."""
    from src.memory.session import Session
    from src.memory.conversation import ConversationMemory

    manager = AsyncMock()

    mock_session = Session(
        session_id="test-session-123",
        memory=ConversationMemory(),
    )

    manager.create_session = AsyncMock(return_value=mock_session)
    manager.get_session = AsyncMock(return_value=mock_session)
    manager.delete_session = AsyncMock(return_value=True)
    manager.clear_session = AsyncMock(return_value=True)
    manager.get_session_stats = AsyncMock(return_value={
        "total_turns": 5,
        "drug_mentions": 3,
    })

    return manager


@pytest.fixture
def mock_container(mock_supervisor, mock_session_manager):
    """Create mock service container."""
    container = MagicMock()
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
    from src.api.main import create_app
    from src.api.dependencies import get_container, get_supervisor, get_session_manager

    app = create_app()

    app.dependency_overrides[get_container] = lambda: mock_container
    app.dependency_overrides[get_supervisor] = lambda: mock_container.supervisor
    app.dependency_overrides[get_session_manager] = lambda: mock_container.session_manager

    return TestClient(app)


# =============================================================================
# Health Check Tests
# =============================================================================

class TestHealthCheckIntegration:
    """Integration tests for health check endpoints."""

    def test_health_check_all_healthy(self, test_client):
        """Test health check when all components are healthy."""
        response = test_client.get("/health")

        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "healthy"
        assert data["components"]["supervisor"] is True
        assert data["components"]["llm"] is True

    def test_health_check_degraded(self, test_client, mock_container):
        """Test health check when some components are unhealthy."""
        mock_container.health_check = AsyncMock(return_value={
            "supervisor": True,
            "llm": False,  # LLM down
            "retriever": True,
        })

        response = test_client.get("/health")

        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "degraded"

    def test_liveness_probe(self, test_client):
        """Test Kubernetes liveness probe."""
        response = test_client.get("/health/live")

        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_readiness_probe_ready(self, test_client):
        """Test Kubernetes readiness probe when ready."""
        response = test_client.get("/health/ready")

        assert response.status_code == 200
        assert response.json()["status"] == "ready"

    def test_metrics_endpoint(self, test_client):
        """Test metrics endpoint."""
        response = test_client.get("/health/metrics")

        assert response.status_code == 200
        data = response.json()

        assert "total_queries" in data
        assert "average_latency_ms" in data


# =============================================================================
# Query Processing Tests
# =============================================================================

class TestQueryProcessingIntegration:
    """Integration tests for query processing."""

    def test_basic_query(self, test_client):
        """Test basic query processing."""
        response = test_client.post(
            "/query",
            json={"query": "What is metformin?"}
        )

        assert response.status_code == 200
        data = response.json()

        assert "query_id" in data
        assert "content" in data
        assert len(data["content"]) > 0

    def test_query_with_session(self, test_client):
        """Test query with session ID."""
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

    def test_query_with_citations(self, test_client):
        """Test query with citation request."""
        response = test_client.post(
            "/query",
            json={
                "query": "What is metformin?",
                "include_citations": True,
            }
        )

        assert response.status_code == 200
        data = response.json()

        assert "citations" in data

    def test_query_with_debug(self, test_client, mock_supervisor):
        """Test query with debug information."""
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

    def test_query_error_handling(self, test_client, mock_supervisor):
        """Test query error handling."""
        mock_supervisor.process = AsyncMock(
            side_effect=Exception("Processing failed")
        )

        response = test_client.post(
            "/query",
            json={"query": "Test query"}
        )

        assert response.status_code == 500

    def test_query_routes_list(self, test_client):
        """Test listing query routes."""
        response = test_client.get("/query/routes")

        assert response.status_code == 200
        data = response.json()

        assert "routes" in data
        assert "medical_literature" in data["routes"]
        assert "drug_safety" in data["routes"]

    def test_query_examples(self, test_client):
        """Test getting query examples."""
        response = test_client.get("/query/examples")

        assert response.status_code == 200
        data = response.json()

        assert "medical_literature" in data
        assert len(data["medical_literature"]) > 0

    def test_feedback_submission(self, test_client):
        """Test feedback submission."""
        response = test_client.post(
            "/query/feedback",
            json={
                "query_id": "q-123456789012",
                "rating": 5,
                "helpful": True,
                "comment": "Very helpful!",
            }
        )

        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "received"


# =============================================================================
# Session Management Tests
# =============================================================================

class TestSessionManagementIntegration:
    """Integration tests for session management."""

    def test_create_session(self, test_client):
        """Test creating a new session."""
        response = test_client.post("/sessions")

        assert response.status_code == 200
        data = response.json()

        assert "session_id" in data
        assert "created_at" in data

    def test_create_session_with_metadata(self, test_client):
        """Test creating session with metadata."""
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

    def test_clear_session(self, test_client):
        """Test clearing session history."""
        response = test_client.post("/sessions/test-session-123/clear")

        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "cleared"

    def test_delete_session(self, test_client):
        """Test deleting session."""
        response = test_client.delete("/sessions/test-session-123")

        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "deleted"

    def test_get_session_stats(self, test_client):
        """Test getting session statistics."""
        response = test_client.get("/sessions/test-session-123/stats")

        assert response.status_code == 200
        data = response.json()

        assert "total_turns" in data


# =============================================================================
# Workflow Integration Tests
# =============================================================================

class TestWorkflowIntegration:
    """Integration tests for complete workflows."""

    def test_complete_query_workflow(self, test_client):
        """Test complete query workflow."""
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

    def test_multi_turn_conversation(self, test_client):
        """Test multi-turn conversation workflow."""
        # Create session
        session_response = test_client.post("/sessions")
        session_id = session_response.json()["session_id"]

        # First query
        response1 = test_client.post(
            "/query",
            json={
                "query": "What is metformin?",
                "session_id": session_id,
            }
        )
        assert response1.status_code == 200

        # Follow-up query
        response2 = test_client.post(
            "/query",
            json={
                "query": "What are its side effects?",
                "session_id": session_id,
            }
        )
        assert response2.status_code == 200

        # Third query
        response3 = test_client.post(
            "/query",
            json={
                "query": "What is the recommended dose?",
                "session_id": session_id,
            }
        )
        assert response3.status_code == 200

    def test_error_recovery(self, test_client, mock_supervisor):
        """Test error recovery in workflow."""
        # First query fails
        mock_supervisor.process = AsyncMock(
            side_effect=Exception("Temporary error")
        )

        response1 = test_client.post(
            "/query",
            json={"query": "What is metformin?"}
        )
        assert response1.status_code == 500

        # Reset mock to succeed
        mock_supervisor.process = AsyncMock(return_value={
            "content": "Metformin is a diabetes medication.",
            "route": "medical_literature",
            "drug_names": ["metformin"],
            "citations": [],
            "warnings": [],
        })

        # Second query succeeds
        response2 = test_client.post(
            "/query",
            json={"query": "What is metformin?"}
        )
        assert response2.status_code == 200
