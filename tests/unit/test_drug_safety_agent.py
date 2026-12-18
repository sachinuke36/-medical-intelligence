"""
Tests for Drug Safety Agent.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.agents.drug_safety import (
    DrugSafetyAgent,
    SafetyQuery,
    SafetyResponse,
    DrugInteraction,
    AdverseEffect,
    Contraindication,
    InteractionSeverity,
    AdverseEffectFrequency,
)
from src.agents.base import AgentType, Citation
from src.llm.base import LLMResponse
from src.retrieval.base import RetrievalResult, RetrievalMethod
from src.retrieval.service import RetrievalResponse
from src.retrieval.query_processor import ProcessedQuery


# Fixtures
@pytest.fixture
def mock_llm():
    """Create a mock LLM."""
    llm = AsyncMock()
    llm.generate.return_value = LLMResponse(
        content="""**Safety Summary**
Warfarin and aspirin have a significant interaction that increases bleeding risk.

**Interaction Analysis**
- Warfarin + Aspirin: Both drugs affect coagulation through different mechanisms.
- Aspirin inhibits platelet aggregation while warfarin inhibits vitamin K-dependent clotting factors.
- Combined use significantly increases bleeding risk.

**Key Warnings**
- Monitor for signs of bleeding
- Consider alternative antiplatelet agents

**Monitoring Recommendations**
- INR monitoring more frequently
- Watch for signs of bleeding

**Clinical Recommendations**
If concurrent use is necessary, use lowest effective aspirin dose and monitor closely.""",
        model="llama-3.3-70b-versatile",
        usage={"prompt_tokens": 200, "completion_tokens": 150, "total_tokens": 350},
    )
    return llm


@pytest.fixture
def mock_retrieval_service():
    """Create a mock retrieval service."""
    service = AsyncMock()

    # Default response for drug safety queries
    service.retrieve.return_value = RetrievalResponse(
        results=[
            RetrievalResult(
                chunk_id="chunk_1",
                document_id="doc_1",
                content="DRUG INTERACTIONS: Aspirin may enhance the anticoagulant effect of warfarin. "
                        "Concurrent use may increase the risk of bleeding. This is a major interaction. "
                        "Monitor INR closely if coadministration is necessary.",
                score=0.95,
                method=RetrievalMethod.HYBRID,
                source_name="FDA",
                section_name="drug_interactions",
                drug_names=["warfarin", "aspirin"],
            ),
            RetrievalResult(
                chunk_id="chunk_2",
                document_id="doc_1",
                content="BLACK BOX WARNING: Warfarin can cause major or fatal bleeding. "
                        "Risk factors include history of GI bleeding, hypertension, and concurrent antiplatelet use.",
                score=0.92,
                method=RetrievalMethod.HYBRID,
                source_name="FDA",
                section_name="warnings",
                drug_names=["warfarin"],
            ),
            RetrievalResult(
                chunk_id="chunk_3",
                document_id="doc_2",
                content="ADVERSE REACTIONS: Common adverse effects (>10%): bleeding, bruising. "
                        "Less common (1-10%): nausea, diarrhea, rash.",
                score=0.88,
                method=RetrievalMethod.HYBRID,
                source_name="FDA",
                section_name="adverse_reactions",
                drug_names=["warfarin"],
            ),
            RetrievalResult(
                chunk_id="chunk_4",
                document_id="doc_2",
                content="CONTRAINDICATIONS: Warfarin is contraindicated in patients with active bleeding, "
                        "hemorrhagic tendencies, recent surgery, and severe hepatic disease.",
                score=0.85,
                method=RetrievalMethod.HYBRID,
                source_name="FDA",
                section_name="contraindications",
                drug_names=["warfarin"],
            ),
        ],
        query=ProcessedQuery(
            original="warfarin aspirin interaction",
            processed="warfarin aspirin interaction",
            drug_names=["warfarin", "aspirin"],
            medical_terms=[],
            intent="drug_interaction",
            expanded_terms=[],
            filters={},
        ),
        total_found=4,
        method_used="hybrid",
        reranked=True,
        deduplicated=False,
    )

    return service


@pytest.fixture
def mock_query_processor():
    """Create a mock query processor."""
    processor = MagicMock()
    processor.process.return_value = ProcessedQuery(
        original="Check warfarin and aspirin interaction",
        processed="warfarin aspirin interaction bleeding",
        drug_names=["warfarin", "aspirin"],
        medical_terms=["bleeding"],
        intent="drug_interaction",
        expanded_terms=["anticoagulant", "antiplatelet"],
        filters={},
    )
    return processor


@pytest.fixture
def drug_safety_agent(mock_llm, mock_retrieval_service, mock_query_processor):
    """Create a drug safety agent for testing."""
    from src.agents.base import AgentConfig
    return DrugSafetyAgent(
        llm=mock_llm,
        retrieval_service=mock_retrieval_service,
        query_processor=mock_query_processor,
        config=AgentConfig(include_disclaimer=False),
    )


# DrugInteraction Tests
class TestDrugInteraction:
    """Tests for DrugInteraction class."""

    def test_create_interaction(self):
        """Test creating a drug interaction."""
        interaction = DrugInteraction(
            drug1="warfarin",
            drug2="aspirin",
            severity=InteractionSeverity.MAJOR,
            description="Increased bleeding risk",
            mechanism="Both affect coagulation",
        )

        assert interaction.drug1 == "warfarin"
        assert interaction.drug2 == "aspirin"
        assert interaction.severity == InteractionSeverity.MAJOR

    def test_to_dict(self):
        """Test converting interaction to dictionary."""
        interaction = DrugInteraction(
            drug1="warfarin",
            drug2="aspirin",
            severity=InteractionSeverity.MAJOR,
            description="Increased bleeding risk",
            management="Monitor INR closely",
        )

        result = interaction.to_dict()

        assert result["drug1"] == "warfarin"
        assert result["severity"] == "major"
        assert "INR" in result["management"]

    def test_format_major(self):
        """Test formatting a major interaction."""
        interaction = DrugInteraction(
            drug1="warfarin",
            drug2="aspirin",
            severity=InteractionSeverity.MAJOR,
            description="Increased bleeding risk",
        )

        formatted = interaction.format()

        assert "Warfarin" in formatted
        assert "Aspirin" in formatted
        assert "MAJOR" in formatted
        assert "🔴" in formatted  # Major emoji

    def test_format_moderate(self):
        """Test formatting a moderate interaction."""
        interaction = DrugInteraction(
            drug1="metformin",
            drug2="contrast",
            severity=InteractionSeverity.MODERATE,
            description="Risk of lactic acidosis",
        )

        formatted = interaction.format()

        assert "MODERATE" in formatted
        assert "🟡" in formatted  # Moderate emoji


# AdverseEffect Tests
class TestAdverseEffect:
    """Tests for AdverseEffect class."""

    def test_create_adverse_effect(self):
        """Test creating an adverse effect."""
        effect = AdverseEffect(
            effect="Nausea",
            frequency=AdverseEffectFrequency.COMMON,
            severity="mild",
        )

        assert effect.effect == "Nausea"
        assert effect.frequency == AdverseEffectFrequency.COMMON

    def test_to_dict(self):
        """Test converting to dictionary."""
        effect = AdverseEffect(
            effect="Bleeding",
            frequency=AdverseEffectFrequency.VERY_COMMON,
            severity="severe",
            management="Discontinue and apply pressure",
        )

        result = effect.to_dict()

        assert result["effect"] == "Bleeding"
        assert result["frequency"] == "very_common"
        assert result["severity"] == "severe"


# Contraindication Tests
class TestContraindication:
    """Tests for Contraindication class."""

    def test_create_contraindication(self):
        """Test creating a contraindication."""
        ci = Contraindication(
            condition="Active bleeding",
            type="absolute",
            reason="Risk of exacerbation",
        )

        assert ci.condition == "Active bleeding"
        assert ci.type == "absolute"

    def test_to_dict(self):
        """Test converting to dictionary."""
        ci = Contraindication(
            condition="Severe hepatic disease",
            type="absolute",
            reason="Impaired metabolism",
            alternatives=["Consider dose reduction"],
        )

        result = ci.to_dict()

        assert result["condition"] == "Severe hepatic disease"
        assert len(result["alternatives"]) > 0


# SafetyQuery Tests
class TestSafetyQuery:
    """Tests for SafetyQuery class."""

    def test_basic_query(self):
        """Test creating a basic safety query."""
        query = SafetyQuery(
            query="Check drug interactions",
            drug_names=["warfarin", "aspirin"],
        )

        assert query.query == "Check drug interactions"
        assert len(query.drug_names) == 2
        assert query.check_interactions is True

    def test_query_with_patient_info(self):
        """Test query with patient information."""
        query = SafetyQuery(
            query="Safety check",
            drug_names=["warfarin"],
            patient_conditions=["atrial fibrillation", "hypertension"],
            patient_medications=["lisinopril", "metoprolol"],
            patient_population="elderly",
        )

        assert len(query.patient_conditions) == 2
        assert len(query.patient_medications) == 2
        assert query.patient_population == "elderly"

    def test_selective_checks(self):
        """Test selective safety checks."""
        query = SafetyQuery(
            query="Just check interactions",
            drug_names=["warfarin", "aspirin"],
            check_interactions=True,
            check_adverse_effects=False,
            check_contraindications=False,
        )

        assert query.check_interactions is True
        assert query.check_adverse_effects is False


# SafetyResponse Tests
class TestSafetyResponse:
    """Tests for SafetyResponse class."""

    def test_basic_response(self):
        """Test creating a basic safety response."""
        response = SafetyResponse(
            content="Safety analysis complete.",
            drug_names=["warfarin", "aspirin"],
            overall_risk_level="high",
        )

        assert "Safety analysis" in response.content
        assert response.overall_risk_level == "high"

    def test_has_major_interactions(self):
        """Test checking for major interactions."""
        response = SafetyResponse(
            content="Test",
            interactions=[
                DrugInteraction(
                    drug1="warfarin",
                    drug2="aspirin",
                    severity=InteractionSeverity.MAJOR,
                    description="Test",
                ),
            ],
        )

        assert response.has_major_interactions is True

    def test_has_black_box_warnings(self):
        """Test checking for black box warnings."""
        response = SafetyResponse(
            content="Test",
            black_box_warnings=["Bleeding risk warning"],
        )

        assert response.has_black_box_warnings is True

    def test_to_agent_response(self):
        """Test converting to AgentResponse."""
        response = SafetyResponse(
            content="Safety analysis",
            interactions=[
                DrugInteraction(
                    drug1="warfarin",
                    drug2="aspirin",
                    severity=InteractionSeverity.MAJOR,
                    description="Bleeding risk",
                ),
            ],
            black_box_warnings=["Warning"],
            confidence=0.9,
        )

        agent_response = response.to_agent_response()

        assert agent_response.agent_type == AgentType.DRUG_SAFETY
        assert len(agent_response.warnings) > 0
        assert "interactions" in agent_response.metadata


# DrugSafetyAgent Tests
class TestDrugSafetyAgent:
    """Tests for DrugSafetyAgent."""

    def test_agent_initialization(self, drug_safety_agent):
        """Test agent initialization."""
        assert drug_safety_agent.name == "DrugSafetyAgent"
        assert drug_safety_agent.agent_type == AgentType.DRUG_SAFETY

    @pytest.mark.asyncio
    async def test_process_interaction_query(self, drug_safety_agent):
        """Test processing an interaction query."""
        query = SafetyQuery(
            query="Check interaction between warfarin and aspirin",
            drug_names=["warfarin", "aspirin"],
        )

        response = await drug_safety_agent.process(query)

        assert isinstance(response, SafetyResponse)
        assert len(response.drug_names) >= 2
        assert response.overall_risk_level in ["low", "moderate", "high"]

    @pytest.mark.asyncio
    async def test_process_extracts_black_box_warnings(self, drug_safety_agent):
        """Test that black box warnings are extracted."""
        query = SafetyQuery(
            query="Safety of warfarin",
            drug_names=["warfarin"],
        )

        response = await drug_safety_agent.process(query)

        # Should extract black box warning from mock data
        assert len(response.black_box_warnings) > 0 or response.overall_risk_level == "high"

    @pytest.mark.asyncio
    async def test_process_extracts_contraindications(self, drug_safety_agent):
        """Test that contraindications are extracted."""
        query = SafetyQuery(
            query="Contraindications for warfarin",
            drug_names=["warfarin"],
            check_contraindications=True,
        )

        response = await drug_safety_agent.process(query)

        # Should extract contraindications from mock data
        assert isinstance(response.contraindications, list)

    @pytest.mark.asyncio
    async def test_check_interactions_method(self, drug_safety_agent):
        """Test the check_interactions convenience method."""
        response = await drug_safety_agent.check_interactions(
            drugs=["warfarin", "aspirin"]
        )

        assert isinstance(response, SafetyResponse)
        assert "warfarin" in response.drug_names
        assert "aspirin" in response.drug_names

    @pytest.mark.asyncio
    async def test_get_adverse_effects_method(self, drug_safety_agent, mock_retrieval_service):
        """Test the get_adverse_effects convenience method."""
        # Update mock for adverse effects query
        mock_retrieval_service.retrieve.return_value = RetrievalResponse(
            results=[
                RetrievalResult(
                    chunk_id="chunk_ae",
                    document_id="doc_ae",
                    content="ADVERSE REACTIONS: Very common (>10%): nausea, diarrhea. "
                            "Common (1-10%): headache, dizziness.",
                    score=0.9,
                    method=RetrievalMethod.HYBRID,
                    source_name="FDA",
                    section_name="adverse_reactions",
                    drug_names=["metformin"],
                ),
            ],
            query=ProcessedQuery(
                original="adverse effects",
                processed="adverse effects",
                drug_names=["metformin"],
                medical_terms=[],
                intent="adverse_effects",
                expanded_terms=[],
                filters={},
            ),
            total_found=1,
            method_used="hybrid",
            reranked=True,
            deduplicated=False,
        )

        response = await drug_safety_agent.get_adverse_effects(
            drug_name="metformin"
        )

        assert isinstance(response, SafetyResponse)

    @pytest.mark.asyncio
    async def test_check_contraindications_method(self, drug_safety_agent):
        """Test the check_contraindications convenience method."""
        response = await drug_safety_agent.check_contraindications(
            drug_name="warfarin",
            patient_conditions=["liver disease"],
        )

        assert isinstance(response, SafetyResponse)

    @pytest.mark.asyncio
    async def test_safety_check_for_population(self, drug_safety_agent):
        """Test population-specific safety check."""
        response = await drug_safety_agent.safety_check_for_population(
            drug_name="warfarin",
            population="elderly",
        )

        assert isinstance(response, SafetyResponse)

    @pytest.mark.asyncio
    async def test_health_check(self, drug_safety_agent):
        """Test health check."""
        is_healthy = await drug_safety_agent.health_check()
        assert is_healthy is True

    def test_create_state(self, drug_safety_agent):
        """Test state creation."""
        state = drug_safety_agent.create_state("test query")

        assert state.query == "test query"
        assert state.agent_type == AgentType.DRUG_SAFETY


class TestDrugSafetyAgentHelpers:
    """Tests for helper methods in DrugSafetyAgent."""

    def test_assess_overall_risk_high(self, drug_safety_agent):
        """Test risk assessment for high risk."""
        interactions = [
            DrugInteraction(
                drug1="warfarin",
                drug2="aspirin",
                severity=InteractionSeverity.MAJOR,
                description="Test",
            ),
        ]
        black_box = ["Warning"]
        contraindications = []

        level, summary = drug_safety_agent._assess_overall_risk(
            interactions, black_box, contraindications
        )

        assert level == "high"
        assert "major" in summary.lower() or "black box" in summary.lower()

    def test_assess_overall_risk_moderate(self, drug_safety_agent):
        """Test risk assessment for moderate risk."""
        interactions = [
            DrugInteraction(
                drug1="metformin",
                drug2="contrast",
                severity=InteractionSeverity.MODERATE,
                description="Test",
            ),
        ]

        level, summary = drug_safety_agent._assess_overall_risk(
            interactions, [], []
        )

        assert level == "moderate"

    def test_assess_overall_risk_low(self, drug_safety_agent):
        """Test risk assessment for low risk."""
        level, summary = drug_safety_agent._assess_overall_risk([], [], [])

        assert level == "low"
        assert "no major" in summary.lower()

    def test_extract_black_box_warnings(self, drug_safety_agent):
        """Test black box warning extraction."""
        results = [
            RetrievalResult(
                chunk_id="1",
                document_id="1",
                content="BLACK BOX WARNING: Risk of serious bleeding events.",
                score=0.9,
            ),
        ]

        warnings = drug_safety_agent._extract_black_box_warnings(results)

        assert len(warnings) >= 1
        assert any("bleeding" in w.lower() for w in warnings)

    def test_extract_monitoring_parameters(self, drug_safety_agent):
        """Test monitoring parameter extraction."""
        results = [
            RetrievalResult(
                chunk_id="1",
                document_id="1",
                content="Monitor INR weekly. Check renal function and liver function tests.",
                score=0.9,
            ),
        ]
        interactions = [
            DrugInteraction(
                drug1="warfarin",
                drug2="aspirin",
                severity=InteractionSeverity.MAJOR,
                description="Test",
            ),
        ]

        monitoring = drug_safety_agent._extract_monitoring_parameters(
            results, interactions
        )

        assert len(monitoring) > 0

    def test_calculate_confidence(self, drug_safety_agent):
        """Test confidence calculation."""
        results = [
            RetrievalResult(chunk_id="1", document_id="1", content="Test", score=0.9),
            RetrievalResult(chunk_id="2", document_id="2", content="Test", score=0.8),
        ]
        interactions = [
            DrugInteraction(
                drug1="a", drug2="b",
                severity=InteractionSeverity.MODERATE,
                description="Test",
            ),
        ]

        confidence = drug_safety_agent._calculate_confidence(results, interactions)

        assert 0 <= confidence <= 1
        assert confidence > 0.8  # Should be high with good scores

    def test_format_interactions_for_prompt(self, drug_safety_agent):
        """Test interaction formatting for prompts."""
        interactions = [
            DrugInteraction(
                drug1="warfarin",
                drug2="aspirin",
                severity=InteractionSeverity.MAJOR,
                description="Bleeding risk",
            ),
        ]

        formatted = drug_safety_agent._format_interactions_for_prompt(interactions)

        assert "warfarin" in formatted
        assert "aspirin" in formatted
        assert "major" in formatted

    def test_format_interactions_empty(self, drug_safety_agent):
        """Test formatting when no interactions."""
        formatted = drug_safety_agent._format_interactions_for_prompt([])

        assert "no significant" in formatted.lower()


class TestInteractionSeverity:
    """Tests for InteractionSeverity enum."""

    def test_severity_values(self):
        """Test severity enum values."""
        assert InteractionSeverity.MAJOR.value == "major"
        assert InteractionSeverity.MODERATE.value == "moderate"
        assert InteractionSeverity.MINOR.value == "minor"
        assert InteractionSeverity.UNKNOWN.value == "unknown"


class TestAdverseEffectFrequency:
    """Tests for AdverseEffectFrequency enum."""

    def test_frequency_values(self):
        """Test frequency enum values."""
        assert AdverseEffectFrequency.VERY_COMMON.value == "very_common"
        assert AdverseEffectFrequency.COMMON.value == "common"
        assert AdverseEffectFrequency.RARE.value == "rare"
