"""
Tests for LLM components.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.llm.base import (
    Message,
    MessageRole,
    LLMResponse,
    LLMConfig,
)
from src.llm.prompts import (
    PromptTemplate,
    MedicalPrompts,
)


class TestMessage:
    """Tests for Message class."""

    def test_create_system_message(self):
        """Test creating a system message."""
        msg = Message.system("You are a helpful assistant.")
        assert msg.role == MessageRole.SYSTEM
        assert msg.content == "You are a helpful assistant."

    def test_create_user_message(self):
        """Test creating a user message."""
        msg = Message.user("What is metformin?")
        assert msg.role == MessageRole.USER
        assert msg.content == "What is metformin?"

    def test_create_assistant_message(self):
        """Test creating an assistant message."""
        msg = Message.assistant("Metformin is a medication used to treat type 2 diabetes.")
        assert msg.role == MessageRole.ASSISTANT

    def test_to_dict(self):
        """Test converting message to dictionary."""
        msg = Message(
            role=MessageRole.USER,
            content="Hello",
            name="test_user",
        )
        result = msg.to_dict()

        assert result["role"] == "user"
        assert result["content"] == "Hello"
        assert result["name"] == "test_user"

    def test_to_dict_minimal(self):
        """Test to_dict with only required fields."""
        msg = Message.user("Hello")
        result = msg.to_dict()

        assert "role" in result
        assert "content" in result
        assert "name" not in result  # Optional field not included


class TestLLMResponse:
    """Tests for LLMResponse class."""

    def test_basic_response(self):
        """Test creating a basic response."""
        response = LLMResponse(
            content="Test response",
            model="llama-3.3-70b-versatile",
            usage={
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
            },
        )

        assert response.content == "Test response"
        assert response.prompt_tokens == 100
        assert response.completion_tokens == 50
        assert response.total_tokens == 150

    def test_response_with_latency(self):
        """Test response with latency tracking."""
        response = LLMResponse(
            content="Test",
            model="test-model",
            latency_ms=250.5,
        )

        assert response.latency_ms == 250.5

    def test_empty_usage(self):
        """Test response with empty usage."""
        response = LLMResponse(
            content="Test",
            model="test-model",
        )

        assert response.prompt_tokens == 0
        assert response.completion_tokens == 0
        assert response.total_tokens == 0


class TestLLMConfig:
    """Tests for LLMConfig class."""

    def test_default_config(self):
        """Test default configuration values."""
        config = LLMConfig()

        assert config.model == "llama-3.3-70b-versatile"
        assert config.temperature == 0.1
        assert config.max_tokens == 4096
        assert config.max_retries == 3

    def test_custom_config(self):
        """Test custom configuration."""
        config = LLMConfig(
            model="llama-3.1-8b-instant",
            temperature=0.7,
            max_tokens=2048,
        )

        assert config.model == "llama-3.1-8b-instant"
        assert config.temperature == 0.7
        assert config.max_tokens == 2048


class TestPromptTemplate:
    """Tests for PromptTemplate class."""

    def test_format_simple(self):
        """Test simple template formatting."""
        template = PromptTemplate(
            template="Hello, $name!",
            description="Greeting template",
        )

        result = template.format(name="World")
        assert result == "Hello, World!"

    def test_format_multiple_vars(self):
        """Test formatting with multiple variables."""
        template = PromptTemplate(
            template="$drug is used to treat $condition.",
        )

        result = template.format(drug="Metformin", condition="diabetes")
        assert result == "Metformin is used to treat diabetes."

    def test_format_missing_var(self):
        """Test formatting with missing variable (safe_substitute)."""
        template = PromptTemplate(
            template="$drug is used for $purpose.",
        )

        # safe_substitute leaves unmatched variables
        result = template.format(drug="Aspirin")
        assert "Aspirin" in result
        assert "$purpose" in result


class TestMedicalPrompts:
    """Tests for MedicalPrompts class."""

    def test_literature_synthesis_prompt(self):
        """Test literature synthesis prompt formatting."""
        prompt = MedicalPrompts.LITERATURE_SYNTHESIS.format(
            query="What is metformin used for?",
            context="Metformin is a medication for type 2 diabetes.",
        )

        assert "What is metformin used for?" in prompt
        assert "Metformin is a medication" in prompt

    def test_drug_interaction_prompt(self):
        """Test drug interaction prompt formatting."""
        prompt = MedicalPrompts.DRUG_INTERACTION_ANALYSIS.format(
            drugs="Aspirin, Warfarin",
            context="Aspirin may increase bleeding risk with warfarin.",
        )

        assert "Aspirin, Warfarin" in prompt
        assert "bleeding risk" in prompt

    def test_adverse_effect_prompt(self):
        """Test adverse effect prompt formatting."""
        prompt = MedicalPrompts.ADVERSE_EFFECT_SUMMARY.format(
            query="side effects of metformin",
            drug_name="Metformin",
            context="Common side effects include nausea.",
        )

        assert "Metformin" in prompt
        assert "nausea" in prompt

    def test_format_context(self):
        """Test context formatting from retrieval results."""
        results = [
            {
                "content": "Metformin treats diabetes.",
                "source_name": "FDA",
                "section_name": "indications",
                "drug_names": ["metformin"],
            },
            {
                "content": "Side effects include nausea.",
                "source_name": "FDA",
                "section_name": "adverse_reactions",
                "drug_names": ["metformin"],
            },
        ]

        context = MedicalPrompts.format_context(results)

        assert "Metformin treats diabetes" in context
        assert "Side effects include nausea" in context
        assert "[Source: FDA" in context
        assert "indications" in context

    def test_format_context_max_length(self):
        """Test context formatting respects max length."""
        # Create a large result set
        results = [
            {
                "content": "A" * 1000,
                "source_name": "FDA",
                "section_name": "test",
                "drug_names": [],
            }
            for _ in range(20)
        ]

        context = MedicalPrompts.format_context(results, max_length=5000)

        assert len(context) <= 5500  # Some buffer for formatting

    def test_format_response_with_disclaimer(self):
        """Test adding disclaimer to response."""
        response = "Metformin is used for diabetes."
        result = MedicalPrompts.format_response_with_disclaimer(response)

        assert response in result
        assert "DISCLAIMER" in result
        assert "educational purposes" in result.lower()

    def test_system_prompts_exist(self):
        """Test that all system prompts are defined."""
        assert MedicalPrompts.MEDICAL_LITERATURE_SYSTEM.template
        assert MedicalPrompts.DRUG_SAFETY_SYSTEM.template
        assert MedicalPrompts.CLINICAL_DECISION_SYSTEM.template

    def test_dosing_prompt(self):
        """Test dosing information prompt."""
        prompt = MedicalPrompts.DOSING_INFORMATION.format(
            query="metformin dosing",
            drug_name="Metformin",
            population="elderly",
            context="Start with 500mg twice daily.",
        )

        assert "Metformin" in prompt
        assert "elderly" in prompt
        assert "500mg" in prompt

    def test_comparative_analysis_prompt(self):
        """Test comparative analysis prompt."""
        prompt = MedicalPrompts.COMPARATIVE_ANALYSIS.format(
            drugs="Metformin, Glipizide",
            criteria="efficacy, safety",
            context="Both are oral diabetes medications.",
        )

        assert "Metformin, Glipizide" in prompt
        assert "efficacy, safety" in prompt
