"""
Groq LLM integration.

Uses Groq's fast inference API for LLM calls.
"""

import asyncio
import time
from typing import List, Optional, Dict, Any, AsyncIterator
from dataclasses import dataclass

from groq import AsyncGroq, Groq
from groq import APIError, RateLimitError, APIConnectionError

from config.settings import get_settings
from config.logging_config import get_logger
from src.llm.base import BaseLLM, LLMConfig, LLMResponse, Message

logger = get_logger(__name__)


@dataclass
class GroqConfig(LLMConfig):
    """Groq-specific configuration."""

    # Available Groq models (as of Dec 2026) - from freeinference.dev/providers/groq
    # Each model has separate rate limits (100 req/day on free tier)
    # Text/Chat models:
    # - openai/gpt-oss-120b: Best quality
    # - openai/gpt-oss-20b: Good quality, faster
    # - qwen/qwen3.8-27b: Qwen model
    # - llama-3.3-70b-versatile: Llama 3.3
    # - llama-3.1-8b-instant: Fast

    model: str = "openai/gpt-oss-120b"

    # CLINICAL SAFETY SETTINGS
    # Higher max_tokens to prevent truncation of safety information
    max_tokens: int = 2000  # Increased from default to prevent truncation

    # Low temperature for consistent, factual clinical responses
    temperature: float = 0.1  # Low for clinical accuracy

    # Fallback models when rate limited - each has separate quota
    fallback_models: List[str] = None

    def __post_init__(self):
        if self.fallback_models is None:
            self.fallback_models = [
                "openai/gpt-oss-120b",   # Primary - best quality
                "openai/gpt-oss-20b",    # Smaller GPT
                "qwen/qwen3.8-27b",      # Qwen alternative
                "llama-3.3-70b-versatile",  # Llama 3.3
                "llama-3.1-8b-instant",  # Fast Llama
            ]


@dataclass
class ClinicalGroqConfig(GroqConfig):
    """
    Clinical-specific Groq configuration with stricter safety settings.

    Use this for clinical decision support queries.
    """
    # Even higher tokens for complex clinical cases
    max_tokens: int = 2500

    # Very low temperature for clinical accuracy
    temperature: float = 0.05

    # No randomness in clinical responses
    top_p: float = 0.9


class GroqLLM(BaseLLM):
    """
    Groq LLM provider.

    Uses Groq's fast inference API for quick response times.
    Supports multiple open-source models including Llama 3.

    Features:
    - Fast inference (~10x faster than typical providers)
    - Multiple model options with automatic fallback
    - Streaming support
    - Automatic retry with backoff
    """

    # Token pricing (approximate, Groq is free tier)
    PRICING = {
        "llama-3.3-70b-versatile": {"input": 0.0, "output": 0.0},
        "llama-3.1-8b-instant": {"input": 0.0, "output": 0.0},
        "mixtral-8x7b-32768": {"input": 0.0, "output": 0.0},
        "gemma2-9b-it": {"input": 0.0, "output": 0.0},
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        config: Optional[GroqConfig] = None,
    ):
        """
        Initialize Groq LLM.

        Args:
            api_key: Groq API key (uses settings if not provided)
            config: Groq configuration
        """
        super().__init__(config or GroqConfig())

        settings = get_settings()
        self.api_key = api_key or settings.groq_api_key

        if not self.api_key:
            raise ValueError(
                "Groq API key not provided. Set GROQ_API_KEY environment variable."
            )

        # Initialize clients
        self._async_client = AsyncGroq(api_key=self.api_key)
        self._sync_client = Groq(api_key=self.api_key)

        # Track current model and fallback index
        self._current_model = self.config.model
        self._fallback_index = 0
        self._rate_limited_models: Dict[str, float] = {}  # model -> expiry time

        logger.info(
            "Initialized GroqLLM",
            model=self.config.model,
            fallback_models=self.config.fallback_models,
        )

    def _get_available_model(self) -> str:
        """Get the next available model, skipping rate-limited ones."""
        current_time = time.time()

        # Clean up expired rate limits
        self._rate_limited_models = {
            m: t for m, t in self._rate_limited_models.items()
            if t > current_time
        }

        # Try current model first
        if self._current_model not in self._rate_limited_models:
            return self._current_model

        # Try fallback models
        for model in self.config.fallback_models:
            if model not in self._rate_limited_models:
                self._current_model = model
                logger.info(f"Switching to fallback model: {model}")
                return model

        # All models rate-limited, return first one (will retry)
        return self.config.fallback_models[0] if self.config.fallback_models else self.config.model

    def _mark_rate_limited(self, model: str, retry_after: int = 60):
        """Mark a model as rate-limited."""
        self._rate_limited_models[model] = time.time() + retry_after
        logger.warning(f"Model {model} rate-limited for {retry_after}s")

    async def generate(
        self,
        messages: List[Message],
        **kwargs,
    ) -> LLMResponse:
        """
        Generate a response using Groq API.

        Automatically switches to fallback models on rate limit.

        Args:
            messages: List of messages
            **kwargs: Additional parameters

        Returns:
            LLMResponse with generated content
        """
        start_time = time.time()

        # Get available model (skips rate-limited ones)
        current_model = self._get_available_model()

        # Merge config with kwargs
        params = {
            "model": kwargs.get("model", current_model),
            "temperature": kwargs.get("temperature", self.config.temperature),
            "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
            "top_p": kwargs.get("top_p", self.config.top_p),
            "frequency_penalty": kwargs.get("frequency_penalty", self.config.frequency_penalty),
            "presence_penalty": kwargs.get("presence_penalty", self.config.presence_penalty),
        }

        if self.config.stop:
            params["stop"] = self.config.stop

        # Convert messages to API format
        api_messages = [m.to_dict() for m in messages]

        # Retry logic with model fallback
        last_error = None
        models_tried = set()

        for attempt in range(self.config.max_retries + len(self.config.fallback_models)):
            try:
                response = await self._async_client.chat.completions.create(
                    messages=api_messages,
                    **params,
                )

                latency_ms = (time.time() - start_time) * 1000

                return LLMResponse(
                    content=response.choices[0].message.content or "",
                    model=response.model,
                    usage={
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "total_tokens": response.usage.total_tokens,
                    },
                    finish_reason=response.choices[0].finish_reason,
                    tool_calls=None,
                    latency_ms=latency_ms,
                )

            except RateLimitError as e:
                last_error = e
                current_model = params["model"]
                models_tried.add(current_model)

                # Mark current model as rate-limited
                # Try to parse retry-after from error, default to 60s
                retry_after = 60
                if hasattr(e, 'response') and e.response:
                    retry_after = int(e.response.headers.get('retry-after', 60))
                self._mark_rate_limited(current_model, retry_after)

                # Try next model
                next_model = self._get_available_model()
                if next_model not in models_tried:
                    params["model"] = next_model
                    logger.info(f"Rate limited on {current_model}, trying {next_model}")
                    continue

                # All models tried, wait and retry
                wait_time = min(self.config.retry_delay * (2 ** attempt), 30)
                logger.warning(
                    "All models rate limited, waiting",
                    wait_time=wait_time,
                )
                await asyncio.sleep(wait_time)

            except APIConnectionError as e:
                last_error = e
                wait_time = self.config.retry_delay * (2 ** attempt)
                logger.warning(
                    "Connection error, retrying",
                    attempt=attempt + 1,
                    error=str(e),
                )
                await asyncio.sleep(wait_time)

            except APIError as e:
                logger.error("Groq API error", error=str(e))
                raise

        raise last_error or Exception("Failed to generate response")

    async def stream(
        self,
        messages: List[Message],
        **kwargs,
    ) -> AsyncIterator[str]:
        """
        Stream a response using Groq API.

        Args:
            messages: List of messages
            **kwargs: Additional parameters

        Yields:
            Chunks of generated text
        """
        # Merge config with kwargs
        params = {
            "model": kwargs.get("model", self.config.model),
            "temperature": kwargs.get("temperature", self.config.temperature),
            "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
            "top_p": kwargs.get("top_p", self.config.top_p),
            "stream": True,
        }

        # Convert messages to API format
        api_messages = [m.to_dict() for m in messages]

        try:
            stream = await self._async_client.chat.completions.create(
                messages=api_messages,
                **params,
            )

            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except Exception as e:
            logger.error("Streaming error", error=str(e))
            raise

    def generate_sync(
        self,
        messages: List[Message],
        **kwargs,
    ) -> LLMResponse:
        """
        Synchronous generation (for non-async contexts).

        Args:
            messages: List of messages
            **kwargs: Additional parameters

        Returns:
            LLMResponse
        """
        start_time = time.time()

        params = {
            "model": kwargs.get("model", self.config.model),
            "temperature": kwargs.get("temperature", self.config.temperature),
            "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
            "top_p": kwargs.get("top_p", self.config.top_p),
        }

        api_messages = [m.to_dict() for m in messages]

        response = self._sync_client.chat.completions.create(
            messages=api_messages,
            **params,
        )

        latency_ms = (time.time() - start_time) * 1000

        return LLMResponse(
            content=response.choices[0].message.content or "",
            model=response.model,
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            },
            finish_reason=response.choices[0].finish_reason,
            latency_ms=latency_ms,
        )

    def count_tokens(self, text: str) -> int:
        """
        Estimate token count for text.

        Uses rough estimate of ~4 characters per token for Llama models.

        Args:
            text: Text to count

        Returns:
            Estimated token count
        """
        # Rough estimate - could use tiktoken for more accuracy
        return len(text) // 4

    def estimate_cost(self, response: LLMResponse) -> float:
        """
        Estimate cost of a response.

        Groq free tier has no cost.

        Args:
            response: LLM response

        Returns:
            Cost in USD (0 for Groq free tier)
        """
        pricing = self.PRICING.get(response.model, {"input": 0, "output": 0})
        input_cost = response.prompt_tokens * pricing["input"] / 1_000_000
        output_cost = response.completion_tokens * pricing["output"] / 1_000_000
        return input_cost + output_cost

    async def health_check(self) -> bool:
        """
        Check if Groq LLM is configured.

        Returns:
            True if configured (doesn't make API calls to avoid rate limits)
        """
        # Just check if client is initialized - don't make API calls
        return self._client is not None


class GroqLLMPool:
    """
    Pool of Groq LLM instances for load balancing.

    Useful for distributing requests across multiple API keys
    to avoid rate limits.
    """

    def __init__(
        self,
        api_keys: List[str],
        config: Optional[GroqConfig] = None,
    ):
        """
        Initialize LLM pool.

        Args:
            api_keys: List of API keys
            config: Shared configuration
        """
        self.llms = [
            GroqLLM(api_key=key, config=config)
            for key in api_keys
        ]
        self._current = 0
        self._lock = asyncio.Lock()

    async def get_llm(self) -> GroqLLM:
        """
        Get next LLM instance (round-robin).

        Returns:
            GroqLLM instance
        """
        async with self._lock:
            llm = self.llms[self._current]
            self._current = (self._current + 1) % len(self.llms)
            return llm

    async def generate(
        self,
        messages: List[Message],
        **kwargs,
    ) -> LLMResponse:
        """
        Generate using next available LLM.

        Args:
            messages: Messages
            **kwargs: Additional parameters

        Returns:
            LLMResponse
        """
        llm = await self.get_llm()
        return await llm.generate(messages, **kwargs)
