"""
LLM integration module for Medical Intelligence.

Provides unified interface for LLM providers with Groq as the primary backend.
"""

from src.llm.base import (
    BaseLLM,
    LLMResponse,
    LLMConfig,
    Message,
    MessageRole,
)
from src.llm.groq_llm import (
    GroqLLM,
    GroqConfig,
)
from src.llm.prompts import (
    PromptTemplate,
    MedicalPrompts,
)

__all__ = [
    # Base
    "BaseLLM",
    "LLMResponse",
    "LLMConfig",
    "Message",
    "MessageRole",
    # Groq
    "GroqLLM",
    "GroqConfig",
    # Prompts
    "PromptTemplate",
    "MedicalPrompts",
]
