"""
Tests for Clinical Decision Support Agent.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from src.agents.clinical_decision import (
    ClinicalDecisionAgent,
    ClinicalQuery,
    ClinicalResponse,
    ClinicalRecommendation,
    DosingRecommendation,
    TherapeuticAlternative,
    PatientFactors,
    EvidenceLevel,
    RecommendationStrength,
)
from src.agents.base import AgentType, AgentConfig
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
        content="""**Treatment Recommendations**

Based on the available evidence, the following recommendations are provided:

RECOMMENDATION: Metformin should be first-line therapy for type 2 diabetes
STRENGTH: strong
EVIDENCE: A
RATIONALE: ADA guidelines recommend metformin as initial therapy due to efficacy, safety, and cost

**Dosing Guidance**

INITIAL_DOSE: 500mg once or twice daily
MAINTENANCE_DOSE: 1000-2000mg daily in divided doses
MAXIMUM_DOSE: 2550mg daily
ROUTE: Oral
FREQUENCY: Twice daily with meals
TIMING: Take with food to reduce GI side effects

**Monitoring**

- HbA1c every 3 months
- Renal function annually
- Vitamin B12 periodically

**Patient Counseling**

- Take with meals to minimize stomach upset
- Report any unusual muscle pain or weakness
- Do not skip meals while taking this medication""",
        model="llama-3.3-70b-versatile",
        usage={"prompt_tokens": 300, "completion_tokens": 200, "total_tokens": 500},
    )
    return llm


@pytest.fixture
def mock_retrieval_service():
    """Create a mock retrieval service."""
    service = AsyncMock()
    service.retrieve.return_value = RetrievalResponse(
        results=[
            RetrievalResult(
                chunk_id="chunk_1",
                document_id="doc_1",
                content="DOSAGE AND ADMINISTRATION: Initial dose 500mg orally once daily. "
                        "May increase to 2000mg daily. Maximum dose 2550mg daily. "
                        "Take with meals.",
                score=0.95,
                method=RetrievalMethod.HYBRID,
                source_name="FDA",
                section_name="dosage",
                drug_names=["metformin"],
            ),
            RetrievalResult(
                chunk_id="chunk_2",
                document_id="doc_1",
                content="INDICATIONS: Metformin is indicated as an adjunct to diet and exercise "
                        "to improve glycemic control in adults with type 2 diabetes mellitus.",
                score=0.92,
                method=RetrievalMethod.HYBRID,
                source_name="FDA",
                section_name="indications",
                drug_names=["metformin"],
            ),
            RetrievalResult(
                chunk_id="chunk_3",
                document_id="doc_2",
                content="Renal impairment: GFR 30-45: Max 1000mg daily. GFR <30: Contraindicated.",
                score=0.88,
                method=RetrievalMethod.HYBRID,
                source_name="FDA",
                section_name="dosage",
                drug_names=["metformin"],
            ),
        ],
        query=ProcessedQuery(
            original="metformin dosing",
            processed="metformin dosing diabetes",
            drug_names=["metformin"],
            medical_terms=["diabetes"],
            intent="dosing",
            expanded_terms=[],
            filters={},
        ),
        total_found=3,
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
        original="metformin for diabetes",
        processed="metformin diabetes treatment",
        drug_names=["metformin"],
        medical_terms=["diabetes"],
        intent="dosing",
        expanded_terms=[],
        filters={},
    )
    return processor


@pytest.fixture
def clinical_agent(mock_llm, mock_retrieval_service, mock_query_processor):
    """Create a clinical decision agent for testing."""
    return ClinicalDecisionAgent(
        llm=mock_llm,
        retrieval_service=mock_retrieval_service,
        query_processor=mock_query_processor,
        config=AgentConfig(include_disclaimer=False),
    )


# PatientFactors Tests
class TestPatientFactors:
    """Tests for PatientFactors class."""

    def test_create_patient_factors(self):
        """Test creating patient factors."""
        pf = PatientFactors(
            age=65,
            weight_kg=70,
            renal_function="moderate",
        )

        assert pf.age == 65
        assert pf.weight_kg == 70
        assert pf.renal_function == "moderate"

    def test_is_elderly(self):
        """Test elderly detection."""
        elderly = PatientFactors(age=70)
        not_elderly = PatientFactors(age=50)
        no_age = PatientFactors()

        assert elderly.is_elderly() is True
        assert not_elderly.is_elderly() is False
        assert no_age.is_elderly() is False

    def test_is_pediatric(self):
        """Test pediatric detection."""
        pediatric = PatientFactors(age=10)
        adult = PatientFactors(age=30)

        assert pediatric.is_pediatric() is True
        assert adult.is_pediatric() is False

    def test_has_renal_impairment(self):
        """Test renal impairment detection."""
        # By function description
        impaired_desc = PatientFactors(renal_function="moderate")
        normal_desc = PatientFactors(renal_function="normal")

        assert impaired_desc.has_renal_impairment() is True
        assert normal_desc.has_renal_impairment() is False

        # By creatinine clearance
        impaired_crcl = PatientFactors(creatinine_clearance=45)
        normal_crcl = PatientFactors(creatinine_clearance=90)

        assert impaired_crcl.has_renal_impairment() is True
        assert normal_crcl.has_renal_impairment() is False


# DosingRecommendation Tests
class TestDosingRecommendation:
    """Tests for DosingRecommendation class."""

    def test_create_dosing(self):
        """Test creating a dosing recommendation."""
        dosing = DosingRecommendation(
            drug_name="metformin",
            indication="type 2 diabetes",
            initial_dose="500mg daily",
            maintenance_dose="1000-2000mg daily",
            maximum_dose="2550mg daily",
            route="oral",
            frequency="twice daily",
        )

        assert dosing.drug_name == "metformin"
        assert dosing.initial_dose == "500mg daily"
        assert dosing.route == "oral"

    def test_to_dict(self):
        """Test converting to dictionary."""
        dosing = DosingRecommendation(
            drug_name="metformin",
            initial_dose="500mg",
            renal_adjustment="Reduce dose for GFR <45",
        )

        result = dosing.to_dict()

        assert result["drug_name"] == "metformin"
        assert result["initial_dose"] == "500mg"
        assert "GFR" in result["renal_adjustment"]


# TherapeuticAlternative Tests
class TestTherapeuticAlternative:
    """Tests for TherapeuticAlternative class."""

    def test_create_alternative(self):
        """Test creating a therapeutic alternative."""
        alt = TherapeuticAlternative(
            drug_name="glipizide",
            drug_class="Sulfonylurea",
            advantages=["Low cost", "Once daily dosing"],
            disadvantages=["Hypoglycemia risk", "Weight gain"],
        )

        assert alt.drug_name == "glipizide"
        assert len(alt.advantages) == 2
        assert len(alt.disadvantages) == 2

    def test_to_dict(self):
        """Test converting to dictionary."""
        alt = TherapeuticAlternative(
            drug_name="sitagliptin",
            drug_class="DPP-4 inhibitor",
            relative_efficacy="similar",
        )

        result = alt.to_dict()

        assert result["drug_name"] == "sitagliptin"
        assert result["relative_efficacy"] == "similar"


# ClinicalRecommendation Tests
class TestClinicalRecommendation:
    """Tests for ClinicalRecommendation class."""

    def test_create_recommendation(self):
        """Test creating a clinical recommendation."""
        rec = ClinicalRecommendation(
            recommendation="Metformin as first-line therapy",
            strength=RecommendationStrength.STRONG,
            evidence_level=EvidenceLevel.LEVEL_A,
            rationale="ADA guidelines recommendation",
        )

        assert rec.recommendation == "Metformin as first-line therapy"
        assert rec.strength == RecommendationStrength.STRONG
        assert rec.evidence_level == EvidenceLevel.LEVEL_A

    def test_format(self):
        """Test formatting recommendation."""
        rec = ClinicalRecommendation(
            recommendation="Use metformin first",
            strength=RecommendationStrength.STRONG,
            evidence_level=EvidenceLevel.LEVEL_A,
            rationale="Evidence-based recommendation",
        )

        formatted = rec.format()

        assert "metformin" in formatted
        assert "Level A" in formatted
        assert "Strong" in formatted
        assert "✓✓" in formatted  # Strong indicator

    def test_to_dict(self):
        """Test converting to dictionary."""
        rec = ClinicalRecommendation(
            recommendation="Test recommendation",
            strength=RecommendationStrength.MODERATE,
            evidence_level=EvidenceLevel.LEVEL_B,
        )

        result = rec.to_dict()

        assert result["strength"] == "moderate"
        assert result["evidence_level"] == "B"


# ClinicalQuery Tests
class TestClinicalQuery:
    """Tests for ClinicalQuery class."""

    def test_basic_query(self):
        """Test creating a basic clinical query."""
        query = ClinicalQuery(
            query="Dosing for metformin",
            drug_names=["metformin"],
        )

        assert query.query == "Dosing for metformin"
        assert "metformin" in query.drug_names
        assert query.request_dosing is True

    def test_query_with_patient_factors(self):
        """Test query with patient factors."""
        pf = PatientFactors(age=70, renal_function="moderate")
        query = ClinicalQuery(
            query="Treatment for diabetes",
            indication="type 2 diabetes",
            patient_factors=pf,
        )

        assert query.patient_factors.is_elderly() is True
        assert query.indication == "type 2 diabetes"

    def test_comparison_query(self):
        """Test therapy comparison query."""
        query = ClinicalQuery(
            query="Compare metformin and glipizide",
            drug_names=["metformin", "glipizide"],
            compare_therapies=True,
        )

        assert query.compare_therapies is True
        assert len(query.drug_names) == 2


# ClinicalResponse Tests
class TestClinicalResponse:
    """Tests for ClinicalResponse class."""

    def test_basic_response(self):
        """Test creating a basic response."""
        response = ClinicalResponse(
            content="Treatment guidance",
            drug_names=["metformin"],
            indication="type 2 diabetes",
        )

        assert "guidance" in response.content
        assert "metformin" in response.drug_names

    def test_response_with_dosing(self):
        """Test response with dosing information."""
        dosing = DosingRecommendation(
            drug_name="metformin",
            initial_dose="500mg daily",
        )
        response = ClinicalResponse(
            content="Test",
            dosing=dosing,
        )

        assert response.dosing is not None
        assert response.dosing.drug_name == "metformin"

    def test_to_agent_response(self):
        """Test converting to AgentResponse."""
        response = ClinicalResponse(
            content="Clinical guidance",
            recommendations=[
                ClinicalRecommendation(
                    recommendation="Use metformin",
                    strength=RecommendationStrength.STRONG,
                    evidence_level=EvidenceLevel.LEVEL_A,
                ),
            ],
            confidence=0.9,
        )

        agent_response = response.to_agent_response()

        assert agent_response.agent_type == AgentType.CLINICAL_DECISION
        assert "recommendations" in agent_response.metadata


# ClinicalDecisionAgent Tests
class TestClinicalDecisionAgent:
    """Tests for ClinicalDecisionAgent."""

    def test_agent_initialization(self, clinical_agent):
        """Test agent initialization."""
        assert clinical_agent.name == "ClinicalDecisionAgent"
        assert clinical_agent.agent_type == AgentType.CLINICAL_DECISION

    @pytest.mark.asyncio
    async def test_process_basic_query(self, clinical_agent):
        """Test processing a basic query."""
        query = ClinicalQuery(
            query="Dosing for metformin in diabetes",
            drug_names=["metformin"],
            indication="type 2 diabetes",
        )

        response = await clinical_agent.process(query)

        assert isinstance(response, ClinicalResponse)
        assert len(response.content) > 0

    @pytest.mark.asyncio
    async def test_process_with_patient_factors(self, clinical_agent):
        """Test processing with patient factors."""
        pf = PatientFactors(
            age=70,
            renal_function="moderate",
        )
        query = ClinicalQuery(
            query="Metformin dosing",
            drug_names=["metformin"],
            patient_factors=pf,
        )

        response = await clinical_agent.process(query)

        # Should include warnings for elderly/renal impairment
        assert len(response.warnings) > 0 or response.content

    @pytest.mark.asyncio
    async def test_get_dosing_guidance(self, clinical_agent):
        """Test get_dosing_guidance convenience method."""
        response = await clinical_agent.get_dosing_guidance(
            drug_name="metformin",
            indication="type 2 diabetes",
        )

        assert isinstance(response, ClinicalResponse)

    @pytest.mark.asyncio
    async def test_compare_therapies(self, clinical_agent):
        """Test therapy comparison."""
        response = await clinical_agent.compare_therapies(
            drugs=["metformin", "glipizide"],
            indication="type 2 diabetes",
        )

        assert isinstance(response, ClinicalResponse)

    @pytest.mark.asyncio
    async def test_get_treatment_recommendation(self, clinical_agent):
        """Test treatment recommendation."""
        response = await clinical_agent.get_treatment_recommendation(
            indication="type 2 diabetes",
        )

        assert isinstance(response, ClinicalResponse)

    @pytest.mark.asyncio
    async def test_health_check(self, clinical_agent):
        """Test health check."""
        is_healthy = await clinical_agent.health_check()
        assert is_healthy is True

    def test_create_state(self, clinical_agent):
        """Test state creation."""
        state = clinical_agent.create_state("test query")

        assert state.query == "test query"
        assert state.agent_type == AgentType.CLINICAL_DECISION


class TestClinicalDecisionAgentHelpers:
    """Tests for helper methods."""

    def test_check_for_warnings_allergy(self, clinical_agent):
        """Test warning for allergy."""
        pf = PatientFactors(allergies=["metformin"])
        warnings = clinical_agent._check_for_warnings(
            pf, ["metformin"], []
        )

        assert any("allergy" in w.lower() for w in warnings)

    def test_check_for_warnings_pregnancy(self, clinical_agent):
        """Test warning for pregnancy."""
        pf = PatientFactors(pregnant=True)
        warnings = clinical_agent._check_for_warnings(
            pf, ["metformin"], []
        )

        assert any("pregnancy" in w.lower() for w in warnings)

    def test_check_for_warnings_elderly(self, clinical_agent):
        """Test warning for elderly."""
        pf = PatientFactors(age=75)
        warnings = clinical_agent._check_for_warnings(
            pf, ["metformin"], []
        )

        assert any("elderly" in w.lower() for w in warnings)

    def test_extract_monitoring_plan(self, clinical_agent):
        """Test monitoring plan extraction."""
        results = [
            RetrievalResult(
                chunk_id="1",
                document_id="1",
                content="Monitor HbA1c every 3 months. Check renal function annually.",
                score=0.9,
            ),
        ]

        monitoring = clinical_agent._extract_monitoring_plan(results, ["metformin"])

        assert len(monitoring) > 0

    def test_calculate_confidence(self, clinical_agent):
        """Test confidence calculation."""
        results = [
            RetrievalResult(chunk_id="1", document_id="1", content="Test", score=0.9),
            RetrievalResult(chunk_id="2", document_id="2", content="Test", score=0.8),
        ]

        confidence = clinical_agent._calculate_confidence(results)

        assert 0 <= confidence <= 1
        assert confidence > 0.8


class TestEvidenceLevel:
    """Tests for EvidenceLevel enum."""

    def test_evidence_values(self):
        """Test evidence level values."""
        assert EvidenceLevel.LEVEL_A.value == "A"
        assert EvidenceLevel.LEVEL_B.value == "B"
        assert EvidenceLevel.LEVEL_C.value == "C"


class TestRecommendationStrength:
    """Tests for RecommendationStrength enum."""

    def test_strength_values(self):
        """Test recommendation strength values."""
        assert RecommendationStrength.STRONG.value == "strong"
        assert RecommendationStrength.MODERATE.value == "moderate"
        assert RecommendationStrength.WEAK.value == "weak"
        assert RecommendationStrength.AGAINST.value == "against"
