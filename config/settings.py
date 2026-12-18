"""
Application configuration using Pydantic Settings.
All configuration is loaded from environment variables.
"""

from functools import lru_cache
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="Medical Intelligence")
    debug: bool = Field(default=False)
    log_level: str = Field(default="INFO")
    secret_key: str = Field(default="change-me-in-production")

    # LLM Provider
    llm_provider: str = Field(default="groq")
    groq_api_key: Optional[str] = Field(default=None)
    openai_api_key: Optional[str] = Field(default=None)
    ollama_base_url: str = Field(default="http://localhost:11434")

    # Model Configuration
    llm_model_main: str = Field(default="llama-3.3-70b-versatile")
    llm_model_fast: str = Field(default="llama-3.1-8b-instant")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=4096, ge=1)

    # Embeddings
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    embedding_dimension: int = Field(default=384)

    # Vector Database Provider
    vector_db_provider: str = Field(default="pinecone")

    # Pinecone
    pinecone_api_key: Optional[str] = Field(default=None)
    pinecone_index_name: str = Field(default="medical-intelligence")
    pinecone_environment: str = Field(default="us-east-1")

    # Milvus
    milvus_host: str = Field(default="localhost")
    milvus_port: int = Field(default=19530)
    milvus_collection: str = Field(default="medical_docs")
    milvus_user: Optional[str] = Field(default=None)
    milvus_password: Optional[str] = Field(default=None)

    # PostgreSQL
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/medical_intelligence"
    )

    # Retrieval
    retrieval_top_k: int = Field(default=10, ge=1)
    rerank_top_k: int = Field(default=5, ge=1)
    hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    enable_reranking: bool = Field(default=True)
    reranker_model: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2")

    # Chunking
    chunk_size: int = Field(default=512, ge=100)
    chunk_overlap: int = Field(default=50, ge=0)

    # Guardrails
    enable_input_guardrails: bool = Field(default=True)
    enable_output_guardrails: bool = Field(default=True)
    guardrail_max_retries: int = Field(default=2, ge=0)

    # Rate Limiting
    rate_limit_per_minute: int = Field(default=30, ge=1)

    # LangSmith
    langsmith_api_key: Optional[str] = Field(default=None)
    langsmith_project: str = Field(default="medical-intelligence")
    enable_tracing: bool = Field(default=False)

    # Data Sources
    dailymed_base_url: str = Field(default="https://dailymed.nlm.nih.gov/dailymed/services/v2")
    openfda_base_url: str = Field(default="https://api.fda.gov")
    openfda_api_key: Optional[str] = Field(default=None)

    # Redis Cache
    redis_url: str = Field(default="redis://localhost:6379/0")
    enable_cache: bool = Field(default=False)

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        v_upper = v.upper()
        if v_upper not in valid_levels:
            raise ValueError(f"log_level must be one of {valid_levels}")
        return v_upper

    @field_validator("llm_provider")
    @classmethod
    def validate_llm_provider(cls, v: str) -> str:
        valid_providers = ["groq", "openai", "ollama"]
        v_lower = v.lower()
        if v_lower not in valid_providers:
            raise ValueError(f"llm_provider must be one of {valid_providers}")
        return v_lower

    @property
    def milvus_uri(self) -> str:
        """Generate Milvus connection URI."""
        return f"http://{self.milvus_host}:{self.milvus_port}"

    def get_llm_api_key(self) -> Optional[str]:
        """Get the API key for the configured LLM provider."""
        if self.llm_provider == "groq":
            return self.groq_api_key
        elif self.llm_provider == "openai":
            return self.openai_api_key
        return None


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
