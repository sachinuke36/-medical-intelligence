"""
Pytest configuration and fixtures.
"""

import pytest
from datetime import datetime

from config.constants import DocumentType, SourceName
from src.models.documents import Document, DocumentMetadata


@pytest.fixture
def sample_drug_label_content() -> str:
    """Sample FDA drug label content for testing."""
    return """
# ASPIRIN

**Generic Name:** acetylsalicylic acid
**Manufacturer:** Example Pharma Inc.

## INDICATIONS AND USAGE

Aspirin is indicated for:
- Temporary relief of minor aches and pains
- Reduction of fever
- Treatment of pain and inflammation

## DOSAGE AND ADMINISTRATION

Adults and children 12 years and over:
- Take 1 to 2 tablets every 4 to 6 hours
- Do not exceed 12 tablets in 24 hours

## CONTRAINDICATIONS

Do not use this product if you have:
- Allergy to aspirin or other NSAIDs
- Active bleeding disorders
- History of asthma with aspirin sensitivity

## WARNINGS AND PRECAUTIONS

Reye's Syndrome: Children and teenagers should not use this medicine
for chicken pox or flu symptoms before a doctor is consulted.

Bleeding Risk: Aspirin may cause stomach bleeding. The chance is higher if you:
- Are age 60 or older
- Have had stomach ulcers or bleeding problems
- Take blood thinners or steroids

## ADVERSE REACTIONS

Common side effects include:
- Stomach upset
- Heartburn
- Nausea

Serious reactions (stop use and seek medical help):
- Allergic reactions
- Stomach bleeding
- Ringing in the ears

## DRUG INTERACTIONS

Do not use with:
- Other NSAIDs (ibuprofen, naproxen)
- Blood thinners (warfarin, heparin)
- Methotrexate

Consult doctor before use with:
- ACE inhibitors
- Diuretics
- Corticosteroids

## OVERDOSAGE

In case of overdose, get medical help immediately.
Symptoms include ringing in ears, headache, dizziness, confusion.
"""


@pytest.fixture
def sample_metadata() -> DocumentMetadata:
    """Sample document metadata for testing."""
    return DocumentMetadata(
        source_name=SourceName.OPENFDA,
        source_url="https://example.com/drug/aspirin",
        document_type=DocumentType.DRUG_LABEL,
        drug_names=["aspirin", "acetylsalicylic acid"],
        ndc_codes=["12345-678-90"],
        publication_date=datetime(2024, 1, 1),
    )


@pytest.fixture
def sample_document(
    sample_drug_label_content: str,
    sample_metadata: DocumentMetadata,
) -> Document:
    """Sample document for testing."""
    return Document(
        content=sample_drug_label_content,
        metadata=sample_metadata,
    )


@pytest.fixture
def simple_text_content() -> str:
    """Simple text content for basic chunking tests."""
    return """
This is paragraph one. It contains some information about drugs and medications.
This is still part of paragraph one with more details.

This is paragraph two. It discusses different topics.
More information in paragraph two here.

This is paragraph three. Final section of the document.
"""


@pytest.fixture
def simple_metadata() -> DocumentMetadata:
    """Simple metadata for testing."""
    return DocumentMetadata(
        source_name=SourceName.CUSTOM,
        source_url="file:///test/document.txt",
        document_type=DocumentType.DRUG_LABEL,
    )


# =============================================================================
# Pytest Configuration
# =============================================================================

def pytest_configure(config):
    """Configure pytest markers."""
    config.addinivalue_line(
        "markers", "unit: mark test as unit test"
    )
    config.addinivalue_line(
        "markers", "integration: mark test as integration test"
    )
    config.addinivalue_line(
        "markers", "e2e: mark test as end-to-end test"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )


# =============================================================================
# Mock Fixtures
# =============================================================================

@pytest.fixture
def mock_llm():
    """Create mock LLM client."""
    from unittest.mock import AsyncMock

    llm = AsyncMock()
    llm.generate = AsyncMock(return_value={
        "content": "This is a mock response about medications.",
        "model": "llama-3.3-70b-versatile",
        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
    })
    llm.health_check = AsyncMock(return_value=True)
    return llm


@pytest.fixture
def mock_retriever():
    """Create mock retriever."""
    from unittest.mock import AsyncMock

    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=[
        {
            "content": "Metformin is used for type 2 diabetes.",
            "metadata": {"source": "FDA", "drug_name": "metformin"},
            "score": 0.95,
        },
    ])
    return retriever


@pytest.fixture
def sample_queries():
    """Sample queries for testing."""
    return {
        "medical_literature": [
            "What is metformin used for?",
            "How does lisinopril work?",
        ],
        "drug_safety": [
            "What are the interactions between warfarin and aspirin?",
            "What are the side effects of metformin?",
        ],
        "clinical_decision": [
            "What is the recommended dose of metformin for type 2 diabetes?",
        ],
        "chat": [
            "Hello",
            "What can you help me with?",
        ],
    }
