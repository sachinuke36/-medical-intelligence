"""
WebSocket support for streaming responses.
"""

import json
import asyncio
from typing import Optional

from fastapi import WebSocket, WebSocketDisconnect

from config.logging_config import get_logger

logger = get_logger(__name__)


class ConnectionManager:
    """
    Manages WebSocket connections.

    Handles connection lifecycle and message broadcasting.
    """

    def __init__(self):
        self.active_connections: dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, client_id: str):
        """Accept and store a new connection."""
        await websocket.accept()
        self.active_connections[client_id] = websocket
        logger.info(f"WebSocket connected: {client_id}")

    def disconnect(self, client_id: str):
        """Remove a connection."""
        if client_id in self.active_connections:
            del self.active_connections[client_id]
            logger.info(f"WebSocket disconnected: {client_id}")

    async def send_message(self, client_id: str, message: dict):
        """Send message to specific client."""
        if client_id in self.active_connections:
            websocket = self.active_connections[client_id]
            await websocket.send_json(message)

    async def broadcast(self, message: dict):
        """Broadcast message to all connections."""
        for websocket in self.active_connections.values():
            await websocket.send_json(message)


# Global connection manager
manager = ConnectionManager()


async def handle_websocket_query(
    websocket: WebSocket,
    client_id: str,
    supervisor,
):
    """
    Handle WebSocket connection for streaming queries.

    Protocol:
    1. Client connects
    2. Client sends query message: {"type": "query", "query": "...", "session_id": "..."}
    3. Server streams responses: {"type": "chunk", "content": "..."}
    4. Server sends completion: {"type": "done", "query_id": "..."}

    Args:
        websocket: WebSocket connection
        client_id: Client identifier
        supervisor: Medical supervisor instance
    """
    await manager.connect(websocket, client_id)

    try:
        while True:
            # Receive message
            data = await websocket.receive_json()

            if data.get("type") == "query":
                await process_streaming_query(
                    websocket=websocket,
                    client_id=client_id,
                    query=data.get("query", ""),
                    session_id=data.get("session_id"),
                    supervisor=supervisor,
                )

            elif data.get("type") == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        manager.disconnect(client_id)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(client_id)


async def process_streaming_query(
    websocket: WebSocket,
    client_id: str,
    query: str,
    session_id: Optional[str],
    supervisor,
):
    """
    Process query with streaming response.

    Args:
        websocket: WebSocket connection
        client_id: Client identifier
        query: User query
        session_id: Optional session ID
        supervisor: Medical supervisor
    """
    import uuid
    query_id = f"q-{uuid.uuid4().hex[:12]}"

    try:
        # Send acknowledgment
        await websocket.send_json({
            "type": "ack",
            "query_id": query_id,
            "message": "Processing query...",
        })

        # Check if supervisor supports streaming
        if hasattr(supervisor, 'stream'):
            # Use streaming
            async for chunk in supervisor.stream(query, session_id):
                await websocket.send_json({
                    "type": "chunk",
                    "query_id": query_id,
                    "content": chunk.get("partial_response", ""),
                    "node": chunk.get("node"),
                })
        else:
            # Fallback to regular processing with simulated streaming
            result = await supervisor.process(query, session_id)

            # Stream content in chunks
            content = result.get("content", "")
            chunk_size = 50  # Characters per chunk

            for i in range(0, len(content), chunk_size):
                chunk = content[i:i + chunk_size]
                await websocket.send_json({
                    "type": "chunk",
                    "query_id": query_id,
                    "content": chunk,
                })
                await asyncio.sleep(0.05)  # Small delay for streaming effect

        # Send completion
        await websocket.send_json({
            "type": "done",
            "query_id": query_id,
            "session_id": session_id,
        })

    except Exception as e:
        logger.error(f"Streaming query failed: {e}")
        await websocket.send_json({
            "type": "error",
            "query_id": query_id,
            "error": str(e),
        })


class StreamingResponse:
    """
    Helper class for building streaming responses.

    Usage:
        async with StreamingResponse(websocket, query_id) as stream:
            await stream.send_chunk("Processing...")
            await stream.send_chunk("More content...")
            await stream.send_citation(citation)
    """

    def __init__(self, websocket: WebSocket, query_id: str):
        self.websocket = websocket
        self.query_id = query_id

    async def __aenter__(self):
        await self.websocket.send_json({
            "type": "start",
            "query_id": self.query_id,
        })
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            await self.websocket.send_json({
                "type": "done",
                "query_id": self.query_id,
            })
        else:
            await self.websocket.send_json({
                "type": "error",
                "query_id": self.query_id,
                "error": str(exc_val),
            })

    async def send_chunk(self, content: str):
        """Send content chunk."""
        await self.websocket.send_json({
            "type": "chunk",
            "query_id": self.query_id,
            "content": content,
        })

    async def send_citation(self, citation: dict):
        """Send citation."""
        await self.websocket.send_json({
            "type": "citation",
            "query_id": self.query_id,
            "citation": citation,
        })

    async def send_warning(self, warning: str):
        """Send warning."""
        await self.websocket.send_json({
            "type": "warning",
            "query_id": self.query_id,
            "warning": warning,
        })

    async def send_metadata(self, metadata: dict):
        """Send metadata."""
        await self.websocket.send_json({
            "type": "metadata",
            "query_id": self.query_id,
            "metadata": metadata,
        })
