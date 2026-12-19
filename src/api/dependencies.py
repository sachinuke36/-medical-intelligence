"""
FastAPI dependency injection.
"""

from typing import Optional, AsyncGenerator
from functools import lru_cache

from fastapi import Depends, HTTPException, Header, Request
from fastapi.security import APIKeyHeader

from config.logging_config import get_logger
from config.settings import get_settings

logger = get_logger(__name__)

# API Key security
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


class ServiceContainer:
    """
    Container for application services.

    Provides lazy initialization and caching of services.
    """

    _instance: Optional["ServiceContainer"] = None
    _supervisor = None
    _retrieval_service = None
    _session_manager = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @property
    def supervisor(self):
        """Get or create supervisor instance."""
        if self._supervisor is None:
            self._initialize_supervisor()
        return self._supervisor

    @property
    def session_manager(self):
        """Get or create session manager."""
        if self._session_manager is None:
            self._initialize_session_manager()
        return self._session_manager

    def _initialize_supervisor(self):
        """Initialize the medical supervisor."""
        try:
            from src.graph.supervisor import MedicalSupervisor, SupervisorConfig
            from src.retrieval.service import RetrievalService
            from src.llm.groq_llm import GroqLLM
            from src.vectorstore import get_vector_store
            from src.embeddings import DefaultEmbedding
            import asyncio

            settings = get_settings()

            # Initialize LLM
            llm = GroqLLM()

            # Initialize vector store (Pinecone or Milvus based on config)
            vector_store = get_vector_store()

            # Initialize Pinecone synchronously
            from pinecone import Pinecone
            settings = get_settings()
            pc = Pinecone(api_key=settings.pinecone_api_key)
            vector_store._pc = pc
            vector_store._index = pc.Index(settings.pinecone_index_name)
            vector_store._initialized = True

            # Initialize embedding model (uses HF Inference API by default, no PyTorch needed)
            embedding_model = DefaultEmbedding()

            # Initialize retrieval service
            retrieval_service = RetrievalService(
                embedding_model=embedding_model,
                vector_store=vector_store,
            )

            # Create supervisor
            self._supervisor = MedicalSupervisor(
                retrieval_service=retrieval_service,
                llm=llm,
                config=SupervisorConfig(
                    enable_multi_agent=True,
                    enable_input_guardrails=True,
                    enable_output_guardrails=True,
                ),
            )

            # Store session manager reference
            self._session_manager = self._supervisor.session_manager

            logger.info("Initialized MedicalSupervisor with Pinecone")

        except Exception as e:
            logger.error(f"Failed to initialize supervisor: {e}")
            raise

    def _initialize_session_manager(self):
        """Initialize session manager independently."""
        if self._supervisor:
            self._session_manager = self._supervisor.session_manager
        else:
            from src.memory.session import SessionManager
            self._session_manager = SessionManager()

    async def health_check(self) -> dict:
        """Check health of all services."""
        health = {
            "supervisor": False,
            "llm": False,
            "session_manager": False,
        }

        try:
            if self._supervisor:
                health["supervisor"] = True
                supervisor_health = await self._supervisor.health_check()
                health.update(supervisor_health)
        except Exception as e:
            logger.error(f"Health check failed: {e}")

        try:
            if self._session_manager:
                health["session_manager"] = True
        except:
            pass

        return health


@lru_cache()
def get_container() -> ServiceContainer:
    """Get cached service container."""
    return ServiceContainer()


async def get_supervisor(
    container: ServiceContainer = Depends(get_container),
):
    """Get supervisor dependency."""
    return container.supervisor


async def get_session_manager(
    container: ServiceContainer = Depends(get_container),
):
    """Get session manager dependency."""
    return container.session_manager


async def verify_api_key(
    api_key: Optional[str] = Depends(api_key_header),
) -> Optional[str]:
    """
    Verify API key if authentication is enabled.

    Returns the API key if valid, None if auth is disabled.
    """
    settings = get_settings()

    # Check if API key auth is enabled
    if not getattr(settings, 'require_api_key', False):
        return None

    if not api_key:
        raise HTTPException(
            status_code=401,
            detail="API key required",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    # Validate API key
    valid_keys = getattr(settings, 'api_keys', [])
    if api_key not in valid_keys:
        raise HTTPException(
            status_code=403,
            detail="Invalid API key",
        )

    return api_key


async def get_request_id(request: Request) -> str:
    """Get or generate request ID."""
    request_id = request.headers.get("X-Request-ID")
    if not request_id:
        import uuid
        request_id = str(uuid.uuid4())
    return request_id


class RateLimiter:
    """
    Simple in-memory rate limiter.

    For production, use Redis-based rate limiting.
    """

    def __init__(self, requests_per_minute: int = 60):
        self.requests_per_minute = requests_per_minute
        self._requests: dict = {}

    async def check(self, key: str) -> bool:
        """Check if request is allowed."""
        import time

        current_time = time.time()
        window_start = current_time - 60

        # Clean old entries
        if key in self._requests:
            self._requests[key] = [
                t for t in self._requests[key]
                if t > window_start
            ]
        else:
            self._requests[key] = []

        # Check limit
        if len(self._requests[key]) >= self.requests_per_minute:
            return False

        # Record request
        self._requests[key].append(current_time)
        return True


# Global rate limiter
_rate_limiter = RateLimiter(requests_per_minute=60)


async def check_rate_limit(
    request: Request,
) -> None:
    """Check rate limit for request."""
    # Use IP as rate limit key
    client_ip = request.client.host if request.client else "unknown"

    if not await _rate_limiter.check(client_ip):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please try again later.",
        )
