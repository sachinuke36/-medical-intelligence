"""
Clinical Decision Support Agent for treatment guidance.

Provides evidence-based drug therapy recommendations, therapeutic
comparisons, and dosing guidance for healthcare professionals.
"""

import time
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum

from config.logging_config import get_logger
from src.llm.base import BaseLLM, Message
from src.llm.prompts import MedicalPrompts
from src.retrieval.base import RetrievalResult
from src.retrieval.service import RetrievalService
from src.retrieval.query_processor import QueryProcessor
from src.agents.base import (
    BaseAgent,
    AgentType,
    AgentState,
    AgentResponse,
    AgentConfig,
    Citation,
)

logger = get_logger(__name__)


class EvidenceLevel(str, Enum):
    """Level of evidence for recommendations."""

    LEVEL_A = "A"  # High-quality RCTs, meta-analyses
    LEVEL_B = "B"  # Moderate-quality evidence
    LEVEL_C = "C"  # Consensus/expert opinion
    UNKNOWN = "unknown"


class RecommendationStrength(str, Enum):
    """Strength of clinical recommendation."""

    STRONG = "strong"  # Benefits clearly outweigh risks
    MODERATE = "moderate"  # Benefits probably outweigh risks
    WEAK = "weak"  # Unclear benefit-risk balance
    AGAINST = "against"  # Risks outweigh benefits


@dataclass
class DosingRecommendation:
    """Dosing recommendation for a drug."""

    drug_name: str
    indication: str = ""

    # Standard dosing
    initial_dose: str = ""
    maintenance_dose: str = ""
    maximum_dose: str = ""

    # Administration
    route: str = ""  # oral, IV, IM, etc.
    frequency: str = ""
    timing: str = ""  # with food, bedtime, etc.
    duration: str = ""

    # Adjustments
    renal_adjustment: str = ""
    hepatic_adjustment: str = ""
    elderly_adjustment: str = ""
    pediatric_dose: str = ""

    # Monitoring
    monitoring_parameters: List[str] = field(default_factory=list)
    therapeutic_range: str = ""

    citations: List[Citation] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "drug_name": self.drug_name,
            "indication": self.indication,
            "initial_dose": self.initial_dose,
            "maintenance_dose": self.maintenance_dose,
            "maximum_dose": self.maximum_dose,
            "route": self.route,
            "frequency": self.frequency,
            "timing": self.timing,
            "duration": self.duration,
            "renal_adjustment": self.renal_adjustment,
            "hepatic_adjustment": self.hepatic_adjustment,
            "elderly_adjustment": self.elderly_adjustment,
            "pediatric_dose": self.pediatric_dose,
            "monitoring_parameters": self.monitoring_parameters,
            "therapeutic_range": self.therapeutic_range,
        }


@dataclass
class TherapeuticAlternative:
    """Alternative therapy option."""

    drug_name: str
    drug_class: str = ""
    advantages: List[str] = field(default_factory=list)
    disadvantages: List[str] = field(default_factory=list)
    relative_efficacy: str = ""  # similar, superior, inferior
    relative_safety: str = ""
    cost_comparison: str = ""  # lower, similar, higher
    considerations: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "drug_name": self.drug_name,
            "drug_class": self.drug_class,
            "advantages": self.advantages,
            "disadvantages": self.disadvantages,
            "relative_efficacy": self.relative_efficacy,
            "relative_safety": self.relative_safety,
            "cost_comparison": self.cost_comparison,
            "considerations": self.considerations,
        }


@dataclass
class ClinicalRecommendation:
    """Clinical recommendation with evidence."""

    recommendation: str
    strength: RecommendationStrength
    evidence_level: EvidenceLevel
    rationale: str = ""
    guideline_source: str = ""
    caveats: List[str] = field(default_factory=list)
    monitoring: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "recommendation": self.recommendation,
            "strength": self.strength.value,
            "evidence_level": self.evidence_level.value,
            "rationale": self.rationale,
            "guideline_source": self.guideline_source,
            "caveats": self.caveats,
            "monitoring": self.monitoring,
        }

    def format(self) -> str:
        """Format recommendation for display."""
        strength_indicator = {
            RecommendationStrength.STRONG: "✓✓",
            RecommendationStrength.MODERATE: "✓",
            RecommendationStrength.WEAK: "?",
            RecommendationStrength.AGAINST: "✗",
        }
        indicator = strength_indicator.get(self.strength, "")

        return (
            f"{indicator} **{self.recommendation}**\n"
            f"   Evidence: Level {self.evidence_level.value} | "
            f"Strength: {self.strength.value.title()}\n"
            f"   {self.rationale}"
        )


@dataclass
class PatientFactors:
    """Patient-specific factors for decision support."""

    age: Optional[int] = None
    weight_kg: Optional[float] = None
    sex: Optional[str] = None

    # Organ function
    renal_function: Optional[str] = None  # normal, mild, moderate, severe impairment
    hepatic_function: Optional[str] = None
    creatinine_clearance: Optional[float] = None

    # Conditions
    conditions: List[str] = field(default_factory=list)
    allergies: List[str] = field(default_factory=list)

    # Current medications
    current_medications: List[str] = field(default_factory=list)

    # Special populations
    pregnant: bool = False
    breastfeeding: bool = False

    def is_elderly(self) -> bool:
        """Check if patient is elderly (>65)."""
        return self.age is not None and self.age >= 65

    def is_pediatric(self) -> bool:
        """Check if patient is pediatric (<18)."""
        return self.age is not None and self.age < 18

    def has_renal_impairment(self) -> bool:
        """Check for renal impairment."""
        if self.renal_function and self.renal_function != "normal":
            return True
        if self.creatinine_clearance and self.creatinine_clearance < 60:
            return True
        return False


@dataclass
class ClinicalQuery:
    """Input query for clinical decision support."""

    query: str
    indication: Optional[str] = None
    drug_names: List[str] = field(default_factory=list)
    patient_factors: Optional[PatientFactors] = None

    # Query type
    request_dosing: bool = True
    request_alternatives: bool = True
    request_monitoring: bool = True
    compare_therapies: bool = False


@dataclass
class ClinicalResponse:
    """Response from clinical decision support agent."""

    content: str
    recommendations: List[ClinicalRecommendation] = field(default_factory=list)
    dosing: Optional[DosingRecommendation] = None
    alternatives: List[TherapeuticAlternative] = field(default_factory=list)
    monitoring_plan: List[str] = field(default_factory=list)
    patient_counseling: List[str] = field(default_factory=list)
    citations: List[Citation] = field(default_factory=list)

    # Metadata
    indication: str = ""
    drug_names: List[str] = field(default_factory=list)
    confidence: float = 0.0
    execution_time_ms: float = 0.0

    # Warnings
    warnings: List[str] = field(default_factory=list)

    def to_agent_response(self) -> AgentResponse:
        """Convert to standard AgentResponse."""
        return AgentResponse(
            content=self.content,
            citations=self.citations,
            confidence=self.confidence,
            agent_type=AgentType.CLINICAL_DECISION,
            execution_time_ms=self.execution_time_ms,
            metadata={
                "recommendations": [r.to_dict() for r in self.recommendations],
                "dosing": self.dosing.to_dict() if self.dosing else None,
                "alternatives": [a.to_dict() for a in self.alternatives],
                "monitoring_plan": self.monitoring_plan,
                "patient_counseling": self.patient_counseling,
                "indication": self.indication,
            },
            warnings=self.warnings,
        )


class ClinicalDecisionAgent(BaseAgent[ClinicalQuery, ClinicalResponse]):
    """
    Clinical Decision Support Agent.

    Provides evidence-based drug therapy guidance including:
    - Treatment recommendations with evidence levels
    - Dosing guidance with adjustments for special populations
    - Therapeutic alternatives comparison
    - Monitoring parameters
    - Patient counseling points

    Usage:
        agent = ClinicalDecisionAgent(
            llm=groq_llm,
            retrieval_service=retrieval_service,
        )

        query = ClinicalQuery(
            query="Best treatment for type 2 diabetes",
            indication="type 2 diabetes",
            patient_factors=PatientFactors(age=65, renal_function="moderate"),
        )

        response = await agent.process(query)
    """

    # Common indications for guideline mapping
    INDICATION_GUIDELINES = {
        "diabetes": ["ADA", "AACE"],
        "hypertension": ["AHA", "ACC", "JNC"],
        "heart failure": ["AHA", "ACC", "HFSA"],
        "atrial fibrillation": ["AHA", "ACC", "HRS"],
        "anticoagulation": ["CHEST", "ASH"],
        "infection": ["IDSA"],
        "pain": ["APS", "AAPM"],
        "asthma": ["GINA", "NAEPP"],
        "copd": ["GOLD"],
        "depression": ["APA"],
    }

    def __init__(
        self,
        llm: BaseLLM,
        retrieval_service: RetrievalService,
        query_processor: Optional[QueryProcessor] = None,
        config: Optional[AgentConfig] = None,
    ):
        """
        Initialize Clinical Decision Support Agent.

        Args:
            llm: Language model for generation
            retrieval_service: Retrieval service for document search
            query_processor: Query processor for NER
            config: Agent configuration
        """
        super().__init__(config=config, name="ClinicalDecisionAgent")

        self.llm = llm
        self.retrieval_service = retrieval_service
        self.query_processor = query_processor or QueryProcessor()

        logger.info("Initialized ClinicalDecisionAgent")

    @property
    def agent_type(self) -> AgentType:
        return AgentType.CLINICAL_DECISION

    async def process(
        self,
        input_data: ClinicalQuery,
        state: Optional[AgentState] = None,
    ) -> ClinicalResponse:
        """
        Process a clinical decision support query.

        Args:
            input_data: Clinical query
            state: Optional agent state

        Returns:
            ClinicalResponse with recommendations
        """
        start_time = time.time()

        # Create or use state
        state = state or self.create_state(input_data.query)
        state.query = input_data.query

        try:
            # Step 1: Process query
            state.add_step("query_processing", {"query": input_data.query})
            processed = self.query_processor.process(input_data.query)

            drug_names = input_data.drug_names or processed.drug_names
            state.drug_names = drug_names

            # Step 2: Retrieve relevant information
            state.add_step("retrieval", {"drugs": drug_names})

            all_results = []

            # Retrieve drug information
            for drug in drug_names:
                drug_response = await self.retrieval_service.retrieve(
                    query=f"{drug} dosing administration indications",
                    top_k=5,
                    drug_names=[drug],
                    section_names=["dosage", "indications", "administration"],
                )
                all_results.extend(drug_response.results)

            # Retrieve indication-specific information
            if input_data.indication:
                indication_response = await self.retrieval_service.retrieve(
                    query=f"{input_data.indication} treatment therapy guidelines",
                    top_k=5,
                )
                all_results.extend(indication_response.results)

            # Extract citations
            citations = self._extract_citations(all_results)
            state.citations = citations

            # Step 3: Extract dosing information
            dosing = None
            if input_data.request_dosing and drug_names:
                state.add_step("dosing_extraction", {"drug": drug_names[0]})
                dosing = await self._extract_dosing(
                    drug_names[0],
                    all_results,
                    input_data.patient_factors,
                )

            # Step 4: Identify alternatives
            alternatives = []
            if input_data.request_alternatives and drug_names:
                state.add_step("alternatives_identification", {})
                alternatives = await self._identify_alternatives(
                    drug_names[0],
                    input_data.indication,
                    all_results,
                )

            # Step 5: Generate recommendations
            state.add_step("recommendation_generation", {})
            recommendations = await self._generate_recommendations(
                input_data,
                all_results,
                state,
            )

            # Step 6: Extract monitoring plan
            monitoring = self._extract_monitoring_plan(all_results, drug_names)

            # Step 7: Generate patient counseling points
            counseling = self._generate_counseling_points(drug_names, dosing, all_results)

            # Step 8: Generate comprehensive response
            state.add_step("response_generation", {})
            response_content = await self._generate_response(
                input_data,
                all_results,
                recommendations,
                dosing,
                alternatives,
                monitoring,
                counseling,
                state,
            )

            # Check for warnings
            warnings = self._check_for_warnings(
                input_data.patient_factors,
                drug_names,
                all_results,
            )

            # Calculate execution time
            execution_time = (time.time() - start_time) * 1000

            # Build response
            response = ClinicalResponse(
                content=response_content,
                recommendations=recommendations,
                dosing=dosing,
                alternatives=alternatives,
                monitoring_plan=monitoring,
                patient_counseling=counseling,
                citations=citations,
                indication=input_data.indication or "",
                drug_names=drug_names,
                confidence=self._calculate_confidence(all_results),
                execution_time_ms=execution_time,
                warnings=warnings,
            )

            # Add disclaimer
            if self.config.include_disclaimer:
                response.content = MedicalPrompts.format_response_with_disclaimer(
                    response.content
                )

            state.response = response.content
            state.execution_time_ms = execution_time

            logger.info(
                "Clinical decision support complete",
                drugs=len(drug_names),
                recommendations=len(recommendations),
                execution_ms=execution_time,
            )

            return response

        except Exception as e:
            logger.error("Error in clinical decision support", error=str(e))
            state.error = str(e)
            raise

    async def get_dosing_guidance(
        self,
        drug_name: str,
        indication: Optional[str] = None,
        patient_factors: Optional[PatientFactors] = None,
    ) -> ClinicalResponse:
        """
        Get dosing guidance for a drug.

        Args:
            drug_name: Drug name
            indication: Indication for use
            patient_factors: Patient-specific factors

        Returns:
            ClinicalResponse with dosing information
        """
        query = ClinicalQuery(
            query=f"Dosing for {drug_name}" + (f" for {indication}" if indication else ""),
            drug_names=[drug_name],
            indication=indication,
            patient_factors=patient_factors,
            request_dosing=True,
            request_alternatives=False,
        )
        return await self.process(query)

    async def compare_therapies(
        self,
        drugs: List[str],
        indication: str,
        criteria: Optional[List[str]] = None,
    ) -> ClinicalResponse:
        """
        Compare therapeutic options.

        Args:
            drugs: List of drugs to compare
            indication: Clinical indication
            criteria: Comparison criteria

        Returns:
            ClinicalResponse with comparison
        """
        criteria = criteria or ["efficacy", "safety", "dosing", "cost"]

        query = ClinicalQuery(
            query=f"Compare {', '.join(drugs)} for {indication}",
            drug_names=drugs,
            indication=indication,
            compare_therapies=True,
        )
        return await self.process(query)

    async def get_treatment_recommendation(
        self,
        indication: str,
        patient_factors: Optional[PatientFactors] = None,
    ) -> ClinicalResponse:
        """
        Get treatment recommendation for an indication.

        Args:
            indication: Clinical indication
            patient_factors: Patient-specific factors

        Returns:
            ClinicalResponse with treatment recommendations
        """
        query = ClinicalQuery(
            query=f"Treatment recommendation for {indication}",
            indication=indication,
            patient_factors=patient_factors,
            request_alternatives=True,
        )
        return await self.process(query)

    async def _extract_dosing(
        self,
        drug_name: str,
        results: List[RetrievalResult],
        patient_factors: Optional[PatientFactors],
    ) -> Optional[DosingRecommendation]:
        """Extract dosing information from results."""
        # Filter for dosing-related content
        dosing_results = [
            r for r in results
            if r.section_name and any(
                kw in r.section_name.lower()
                for kw in ["dosage", "dosing", "administration"]
            )
        ]

        if not dosing_results:
            dosing_results = results[:3]

        context = "\n".join([r.content for r in dosing_results[:5]])

        if not context.strip():
            return None

        # Use LLM to extract structured dosing
        prompt = f"""Extract dosing information for {drug_name} from the following content.

CONTENT:
{context[:3000]}

Extract the following (respond with "Not specified" if not available):
INITIAL_DOSE: [dose]
MAINTENANCE_DOSE: [dose]
MAXIMUM_DOSE: [dose]
ROUTE: [route of administration]
FREQUENCY: [how often]
TIMING: [when to take - with food, etc.]
RENAL_ADJUSTMENT: [dose adjustment for renal impairment]
HEPATIC_ADJUSTMENT: [dose adjustment for hepatic impairment]
MONITORING: [what to monitor]"""

        messages = [
            Message.system("You are a clinical pharmacist extracting dosing information. Be precise and use exact values when available."),
            Message.user(prompt),
        ]

        try:
            response = await self.llm.generate(messages, max_tokens=600, temperature=0.1)
            parsed = self._parse_dosing_response(response.content)

            dosing = DosingRecommendation(
                drug_name=drug_name,
                initial_dose=parsed.get("initial_dose", ""),
                maintenance_dose=parsed.get("maintenance_dose", ""),
                maximum_dose=parsed.get("maximum_dose", ""),
                route=parsed.get("route", ""),
                frequency=parsed.get("frequency", ""),
                timing=parsed.get("timing", ""),
                renal_adjustment=parsed.get("renal_adjustment", ""),
                hepatic_adjustment=parsed.get("hepatic_adjustment", ""),
                monitoring_parameters=parsed.get("monitoring", "").split(";") if parsed.get("monitoring") else [],
                citations=[
                    Citation(
                        source_name=r.source_name or "Unknown",
                        section_name=r.section_name,
                    )
                    for r in dosing_results[:2]
                ],
            )

            # Apply patient-specific adjustments
            if patient_factors:
                dosing = self._apply_patient_adjustments(dosing, patient_factors)

            return dosing

        except Exception as e:
            logger.warning(f"Failed to extract dosing: {e}")
            return None

    def _parse_dosing_response(self, response: str) -> Dict[str, str]:
        """Parse LLM response for dosing details."""
        result = {}
        lines = response.split("\n")

        field_mapping = {
            "INITIAL_DOSE": "initial_dose",
            "MAINTENANCE_DOSE": "maintenance_dose",
            "MAXIMUM_DOSE": "maximum_dose",
            "ROUTE": "route",
            "FREQUENCY": "frequency",
            "TIMING": "timing",
            "RENAL_ADJUSTMENT": "renal_adjustment",
            "HEPATIC_ADJUSTMENT": "hepatic_adjustment",
            "MONITORING": "monitoring",
        }

        for line in lines:
            line = line.strip()
            for key, field in field_mapping.items():
                if line.startswith(f"{key}:"):
                    value = line.replace(f"{key}:", "").strip()
                    if value.lower() != "not specified":
                        result[field] = value
                    break

        return result

    def _apply_patient_adjustments(
        self,
        dosing: DosingRecommendation,
        patient_factors: PatientFactors,
    ) -> DosingRecommendation:
        """Apply patient-specific adjustments to dosing."""
        notes = []

        if patient_factors.is_elderly():
            if dosing.elderly_adjustment:
                notes.append(f"Elderly: {dosing.elderly_adjustment}")
            else:
                notes.append("Consider lower initial dose for elderly patients")

        if patient_factors.has_renal_impairment():
            if dosing.renal_adjustment:
                notes.append(f"Renal impairment: {dosing.renal_adjustment}")
            else:
                notes.append("Renal dose adjustment may be needed")

        if patient_factors.pregnant:
            notes.append("Review pregnancy safety category")

        if notes:
            dosing.timing = dosing.timing + " | " + " | ".join(notes) if dosing.timing else " | ".join(notes)

        return dosing

    async def _identify_alternatives(
        self,
        drug_name: str,
        indication: Optional[str],
        results: List[RetrievalResult],
    ) -> List[TherapeuticAlternative]:
        """Identify therapeutic alternatives."""
        # Use LLM to identify alternatives
        context = "\n".join([r.content for r in results[:5]])

        prompt = f"""Based on the following information, identify therapeutic alternatives to {drug_name}
{f'for {indication}' if indication else ''}.

CONTEXT:
{context[:2000]}

List up to 3 alternative drugs with their advantages and disadvantages.
Format as:
DRUG: [name]
CLASS: [drug class]
ADVANTAGES: [list advantages]
DISADVANTAGES: [list disadvantages]
---"""

        messages = [
            Message.system("You are a clinical pharmacist identifying therapeutic alternatives."),
            Message.user(prompt),
        ]

        try:
            response = await self.llm.generate(messages, max_tokens=600, temperature=0.2)
            alternatives = self._parse_alternatives_response(response.content)
            return alternatives[:3]
        except Exception as e:
            logger.warning(f"Failed to identify alternatives: {e}")
            return []

    def _parse_alternatives_response(self, response: str) -> List[TherapeuticAlternative]:
        """Parse LLM response for alternatives."""
        alternatives = []
        current = {}

        for line in response.split("\n"):
            line = line.strip()
            if line.startswith("DRUG:"):
                if current.get("drug_name"):
                    alternatives.append(TherapeuticAlternative(**current))
                current = {"drug_name": line.replace("DRUG:", "").strip()}
            elif line.startswith("CLASS:"):
                current["drug_class"] = line.replace("CLASS:", "").strip()
            elif line.startswith("ADVANTAGES:"):
                adv = line.replace("ADVANTAGES:", "").strip()
                current["advantages"] = [a.strip() for a in adv.split(",")]
            elif line.startswith("DISADVANTAGES:"):
                dis = line.replace("DISADVANTAGES:", "").strip()
                current["disadvantages"] = [d.strip() for d in dis.split(",")]

        if current.get("drug_name"):
            alternatives.append(TherapeuticAlternative(**current))

        return alternatives

    async def _generate_recommendations(
        self,
        query: ClinicalQuery,
        results: List[RetrievalResult],
        state: AgentState,
    ) -> List[ClinicalRecommendation]:
        """Generate clinical recommendations."""
        recommendations = []

        context = "\n".join([r.content for r in results[:5]])

        prompt = f"""Based on the following clinical information, generate evidence-based recommendations.

QUERY: {query.query}
INDICATION: {query.indication or 'Not specified'}
DRUGS: {', '.join(query.drug_names) if query.drug_names else 'Not specified'}

CLINICAL INFORMATION:
{context[:3000]}

Generate 2-3 key recommendations. For each, provide:
RECOMMENDATION: [specific actionable recommendation]
STRENGTH: [strong/moderate/weak]
EVIDENCE: [A/B/C]
RATIONALE: [brief explanation]
---"""

        messages = [
            Message.system(MedicalPrompts.CLINICAL_DECISION_SYSTEM.template),
            Message.user(prompt),
        ]

        try:
            response = await self.llm.generate(messages, max_tokens=800, temperature=0.1)
            recommendations = self._parse_recommendations_response(response.content)
        except Exception as e:
            logger.warning(f"Failed to generate recommendations: {e}")

        return recommendations[:3]

    def _parse_recommendations_response(
        self,
        response: str,
    ) -> List[ClinicalRecommendation]:
        """Parse LLM response for recommendations."""
        recommendations = []
        current = {}

        strength_map = {
            "strong": RecommendationStrength.STRONG,
            "moderate": RecommendationStrength.MODERATE,
            "weak": RecommendationStrength.WEAK,
            "against": RecommendationStrength.AGAINST,
        }

        evidence_map = {
            "a": EvidenceLevel.LEVEL_A,
            "b": EvidenceLevel.LEVEL_B,
            "c": EvidenceLevel.LEVEL_C,
        }

        for line in response.split("\n"):
            line = line.strip()
            if line.startswith("RECOMMENDATION:"):
                if current.get("recommendation"):
                    recommendations.append(ClinicalRecommendation(**current))
                current = {
                    "recommendation": line.replace("RECOMMENDATION:", "").strip(),
                    "strength": RecommendationStrength.MODERATE,
                    "evidence_level": EvidenceLevel.UNKNOWN,
                }
            elif line.startswith("STRENGTH:"):
                strength = line.replace("STRENGTH:", "").strip().lower()
                current["strength"] = strength_map.get(strength, RecommendationStrength.MODERATE)
            elif line.startswith("EVIDENCE:"):
                evidence = line.replace("EVIDENCE:", "").strip().lower()
                current["evidence_level"] = evidence_map.get(evidence, EvidenceLevel.UNKNOWN)
            elif line.startswith("RATIONALE:"):
                current["rationale"] = line.replace("RATIONALE:", "").strip()

        if current.get("recommendation"):
            recommendations.append(ClinicalRecommendation(**current))

        return recommendations

    def _extract_monitoring_plan(
        self,
        results: List[RetrievalResult],
        drug_names: List[str],
    ) -> List[str]:
        """Extract monitoring parameters."""
        monitoring = set()

        monitoring_keywords = {
            "blood pressure": "Blood pressure monitoring",
            "heart rate": "Heart rate monitoring",
            "renal function": "Renal function (SCr, BUN)",
            "liver function": "Liver function tests",
            "complete blood count": "Complete blood count (CBC)",
            "electrolytes": "Electrolyte panel",
            "blood glucose": "Blood glucose monitoring",
            "hba1c": "HbA1c every 3 months",
            "inr": "INR monitoring",
            "lipid panel": "Lipid panel",
            "thyroid": "Thyroid function tests",
        }

        for result in results:
            content_lower = result.content.lower()
            for keyword, param in monitoring_keywords.items():
                if keyword in content_lower:
                    monitoring.add(param)

        return list(monitoring)[:8]

    def _generate_counseling_points(
        self,
        drug_names: List[str],
        dosing: Optional[DosingRecommendation],
        results: List[RetrievalResult],
    ) -> List[str]:
        """Generate patient counseling points."""
        counseling = []

        # Add timing/administration counseling
        if dosing:
            if dosing.timing:
                counseling.append(f"Take {dosing.timing}")
            if dosing.frequency:
                counseling.append(f"Dosing frequency: {dosing.frequency}")

        # Extract counseling from results
        counseling_keywords = [
            "patient should", "advise patient", "counsel", "instruct",
            "avoid", "do not", "contact physician if",
        ]

        for result in results:
            content_lower = result.content.lower()
            for keyword in counseling_keywords:
                if keyword in content_lower:
                    # Extract relevant sentence
                    sentences = result.content.split(".")
                    for sentence in sentences:
                        if keyword in sentence.lower() and len(sentence) > 20:
                            point = sentence.strip()
                            if point not in counseling:
                                counseling.append(point[:200])
                            break

        # Add standard counseling points
        counseling.append("Store medication as directed")
        counseling.append("Report any unexpected side effects to healthcare provider")

        return counseling[:8]

    def _check_for_warnings(
        self,
        patient_factors: Optional[PatientFactors],
        drug_names: List[str],
        results: List[RetrievalResult],
    ) -> List[str]:
        """Check for clinical warnings based on patient factors."""
        warnings = []

        if patient_factors:
            # Check allergies
            for drug in drug_names:
                if drug.lower() in [a.lower() for a in patient_factors.allergies]:
                    warnings.append(f"ALLERGY ALERT: Patient has documented allergy to {drug}")

            # Check pregnancy
            if patient_factors.pregnant:
                warnings.append("Review pregnancy safety category before prescribing")

            # Check renal impairment
            if patient_factors.has_renal_impairment():
                warnings.append("Renal impairment - verify dose adjustments")

            # Check elderly
            if patient_factors.is_elderly():
                warnings.append("Elderly patient - consider age-related dose adjustments")

        # Extract warnings from results
        for result in results:
            if "black box" in result.content.lower() or "boxed warning" in result.content.lower():
                warnings.append("Black box warning exists - review FDA labeling")
                break

        return warnings

    async def _generate_response(
        self,
        query: ClinicalQuery,
        results: List[RetrievalResult],
        recommendations: List[ClinicalRecommendation],
        dosing: Optional[DosingRecommendation],
        alternatives: List[TherapeuticAlternative],
        monitoring: List[str],
        counseling: List[str],
        state: AgentState,
    ) -> str:
        """Generate comprehensive clinical response."""
        context = MedicalPrompts.format_context(
            [
                {
                    "content": r.content,
                    "source_name": r.source_name or "Unknown",
                    "section_name": r.section_name or "",
                    "drug_names": r.drug_names,
                }
                for r in results
            ],
            max_length=4000,
        )

        # Format structured data for prompt
        recs_text = "\n".join([r.format() for r in recommendations]) if recommendations else "None generated"

        dosing_text = "Not available"
        if dosing:
            dosing_text = f"""
Initial: {dosing.initial_dose or 'Not specified'}
Maintenance: {dosing.maintenance_dose or 'Not specified'}
Maximum: {dosing.maximum_dose or 'Not specified'}
Route: {dosing.route or 'Not specified'}
Frequency: {dosing.frequency or 'Not specified'}"""

        alternatives_text = "\n".join([
            f"- {a.drug_name}: {', '.join(a.advantages[:2]) if a.advantages else 'See details'}"
            for a in alternatives
        ]) if alternatives else "None identified"

        prompt = f"""Provide comprehensive clinical decision support based on the following:

QUERY: {query.query}
INDICATION: {query.indication or 'Not specified'}
DRUGS: {', '.join(state.drug_names) if state.drug_names else 'Not specified'}

RETRIEVED CLINICAL DATA:
{context}

GENERATED RECOMMENDATIONS:
{recs_text}

DOSING INFORMATION:
{dosing_text}

THERAPEUTIC ALTERNATIVES:
{alternatives_text}

MONITORING: {', '.join(monitoring) if monitoring else 'Standard monitoring'}

Please provide a well-organized clinical decision support response that:
1. Summarizes key clinical recommendations
2. Provides specific dosing guidance if applicable
3. Discusses therapeutic alternatives when relevant
4. Lists monitoring parameters
5. Includes patient counseling points

Format the response clearly with appropriate headers."""

        messages = [
            Message.system(MedicalPrompts.CLINICAL_DECISION_SYSTEM.template),
            Message.user(prompt),
        ]

        response = await self.llm.generate(
            messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        return response.content

    def _extract_citations(
        self,
        results: List[RetrievalResult],
    ) -> List[Citation]:
        """Extract citations from results."""
        citations = []
        seen = set()

        for result in results:
            key = (result.source_name, result.section_name)
            if key not in seen:
                citations.append(Citation(
                    source_name=result.source_name or "Unknown",
                    section_name=result.section_name,
                    document_id=result.document_id,
                    drug_names=result.drug_names,
                    relevance_score=result.score,
                ))
                seen.add(key)

        return citations

    def _calculate_confidence(self, results: List[RetrievalResult]) -> float:
        """Calculate confidence score."""
        if not results:
            return 0.0
        return min(sum(r.score for r in results) / len(results), 1.0)

    async def health_check(self) -> bool:
        """Check if agent is healthy."""
        try:
            test_messages = [Message.user("Hello")]
            response = await self.llm.generate(test_messages, max_tokens=10)
            return len(response.content) > 0
        except Exception as e:
            logger.error("Health check failed", error=str(e))
            return False
