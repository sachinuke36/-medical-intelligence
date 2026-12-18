"""
Drug Safety Agent for medication safety analysis.

Specializes in drug interactions, adverse effects, contraindications,
and special population considerations for healthcare professionals.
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


class InteractionSeverity(str, Enum):
    """Drug interaction severity levels."""

    MAJOR = "major"  # Life-threatening or permanent damage
    MODERATE = "moderate"  # May require intervention
    MINOR = "minor"  # Minimal clinical significance
    UNKNOWN = "unknown"  # Severity not determined


class AdverseEffectFrequency(str, Enum):
    """Frequency categories for adverse effects."""

    VERY_COMMON = "very_common"  # >10%
    COMMON = "common"  # 1-10%
    UNCOMMON = "uncommon"  # 0.1-1%
    RARE = "rare"  # 0.01-0.1%
    VERY_RARE = "very_rare"  # <0.01%
    UNKNOWN = "unknown"


@dataclass
class DrugInteraction:
    """Represents a drug-drug interaction."""

    drug1: str
    drug2: str
    severity: InteractionSeverity
    description: str
    mechanism: str = ""
    clinical_effects: List[str] = field(default_factory=list)
    management: str = ""
    monitoring: List[str] = field(default_factory=list)
    evidence_level: str = ""
    citations: List[Citation] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "drug1": self.drug1,
            "drug2": self.drug2,
            "severity": self.severity.value,
            "description": self.description,
            "mechanism": self.mechanism,
            "clinical_effects": self.clinical_effects,
            "management": self.management,
            "monitoring": self.monitoring,
            "evidence_level": self.evidence_level,
            "citations": [c.to_dict() for c in self.citations],
        }

    def format(self) -> str:
        """Format interaction for display."""
        severity_emoji = {
            InteractionSeverity.MAJOR: "🔴",
            InteractionSeverity.MODERATE: "🟡",
            InteractionSeverity.MINOR: "🟢",
            InteractionSeverity.UNKNOWN: "⚪",
        }
        emoji = severity_emoji.get(self.severity, "⚪")

        result = f"{emoji} **{self.drug1.title()} + {self.drug2.title()}** [{self.severity.value.upper()}]\n"
        result += f"   {self.description}\n"

        if self.mechanism:
            result += f"   *Mechanism:* {self.mechanism}\n"

        if self.management:
            result += f"   *Management:* {self.management}\n"

        return result


@dataclass
class AdverseEffect:
    """Represents an adverse drug effect."""

    effect: str
    frequency: AdverseEffectFrequency
    severity: str = ""  # mild, moderate, severe
    description: str = ""
    onset: str = ""  # acute, delayed
    reversibility: str = ""  # reversible, irreversible
    risk_factors: List[str] = field(default_factory=list)
    management: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "effect": self.effect,
            "frequency": self.frequency.value,
            "severity": self.severity,
            "description": self.description,
            "onset": self.onset,
            "reversibility": self.reversibility,
            "risk_factors": self.risk_factors,
            "management": self.management,
        }


@dataclass
class Contraindication:
    """Represents a contraindication."""

    condition: str
    type: str  # absolute, relative
    reason: str
    alternatives: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "condition": self.condition,
            "type": self.type,
            "reason": self.reason,
            "alternatives": self.alternatives,
        }


@dataclass
class SafetyQuery:
    """Input query for drug safety agent."""

    query: str
    drug_names: List[str] = field(default_factory=list)
    check_interactions: bool = True
    check_adverse_effects: bool = True
    check_contraindications: bool = True
    patient_conditions: List[str] = field(default_factory=list)
    patient_medications: List[str] = field(default_factory=list)
    patient_population: Optional[str] = None  # elderly, pediatric, pregnant, etc.


@dataclass
class SafetyResponse:
    """Response from drug safety agent."""

    content: str
    interactions: List[DrugInteraction] = field(default_factory=list)
    adverse_effects: List[AdverseEffect] = field(default_factory=list)
    contraindications: List[Contraindication] = field(default_factory=list)
    black_box_warnings: List[str] = field(default_factory=list)
    monitoring_parameters: List[str] = field(default_factory=list)
    citations: List[Citation] = field(default_factory=list)

    # Risk assessment
    overall_risk_level: str = "unknown"  # low, moderate, high
    risk_summary: str = ""

    # Metadata
    drug_names: List[str] = field(default_factory=list)
    confidence: float = 0.0
    execution_time_ms: float = 0.0

    def to_agent_response(self) -> AgentResponse:
        """Convert to standard AgentResponse."""
        return AgentResponse(
            content=self.content,
            citations=self.citations,
            confidence=self.confidence,
            agent_type=AgentType.DRUG_SAFETY,
            execution_time_ms=self.execution_time_ms,
            metadata={
                "interactions": [i.to_dict() for i in self.interactions],
                "adverse_effects": [a.to_dict() for a in self.adverse_effects],
                "contraindications": [c.to_dict() for c in self.contraindications],
                "black_box_warnings": self.black_box_warnings,
                "monitoring_parameters": self.monitoring_parameters,
                "overall_risk_level": self.overall_risk_level,
                "risk_summary": self.risk_summary,
            },
            warnings=self.black_box_warnings,
        )

    @property
    def has_major_interactions(self) -> bool:
        """Check if any major interactions exist."""
        return any(i.severity == InteractionSeverity.MAJOR for i in self.interactions)

    @property
    def has_black_box_warnings(self) -> bool:
        """Check if any black box warnings exist."""
        return len(self.black_box_warnings) > 0


class DrugSafetyAgent(BaseAgent[SafetyQuery, SafetyResponse]):
    """
    Drug Safety Agent for medication safety analysis.

    Specializes in:
    - Drug-drug interaction detection and severity assessment
    - Adverse effect profiling and frequency analysis
    - Contraindication identification
    - Special population considerations
    - Black box warning detection
    - Monitoring parameter recommendations

    Usage:
        agent = DrugSafetyAgent(
            llm=groq_llm,
            retrieval_service=retrieval_service,
        )

        query = SafetyQuery(
            query="Check interactions",
            drug_names=["warfarin", "aspirin"],
        )

        response = await agent.process(query)
    """

    # Interaction severity keywords
    MAJOR_KEYWORDS = [
        "contraindicated", "avoid", "do not use", "life-threatening",
        "fatal", "death", "serious", "severe bleeding", "hemorrhage",
        "cardiac arrest", "arrhythmia", "qt prolongation",
    ]

    MODERATE_KEYWORDS = [
        "caution", "monitor", "may increase", "may decrease",
        "adjustment", "modify", "careful", "consider alternative",
    ]

    # Population categories
    SPECIAL_POPULATIONS = {
        "elderly": ["geriatric", "older adult", "elderly", "age >65", "age > 65"],
        "pediatric": ["pediatric", "children", "infant", "neonatal", "adolescent"],
        "pregnant": ["pregnancy", "pregnant", "prenatal", "fetal", "teratogenic"],
        "renal": ["renal impairment", "kidney disease", "CKD", "dialysis", "creatinine clearance"],
        "hepatic": ["hepatic impairment", "liver disease", "cirrhosis", "hepatic"],
    }

    def __init__(
        self,
        llm: BaseLLM,
        retrieval_service: RetrievalService,
        query_processor: Optional[QueryProcessor] = None,
        config: Optional[AgentConfig] = None,
    ):
        """
        Initialize Drug Safety Agent.

        Args:
            llm: Language model for generation
            retrieval_service: Retrieval service for document search
            query_processor: Query processor for NER
            config: Agent configuration
        """
        super().__init__(config=config, name="DrugSafetyAgent")

        self.llm = llm
        self.retrieval_service = retrieval_service
        self.query_processor = query_processor or QueryProcessor()

        logger.info("Initialized DrugSafetyAgent")

    @property
    def agent_type(self) -> AgentType:
        return AgentType.DRUG_SAFETY

    async def process(
        self,
        input_data: SafetyQuery,
        state: Optional[AgentState] = None,
    ) -> SafetyResponse:
        """
        Process a drug safety query.

        Args:
            input_data: Safety query
            state: Optional agent state

        Returns:
            SafetyResponse with safety analysis
        """
        start_time = time.time()

        # Create or use state
        state = state or self.create_state(input_data.query)
        state.query = input_data.query

        try:
            # Step 1: Process query and extract drugs
            state.add_step("query_processing", {"query": input_data.query})
            processed = self.query_processor.process(input_data.query)

            # Combine explicit drugs with extracted drugs
            all_drugs = list(set(
                input_data.drug_names +
                processed.drug_names +
                input_data.patient_medications
            ))
            state.drug_names = all_drugs

            # Step 2: Retrieve safety information
            state.add_step("retrieval", {"drugs": all_drugs})

            all_results = []
            citations = []

            # Retrieve for each drug
            for drug in all_drugs:
                # Get warnings and safety info
                safety_response = await self.retrieval_service.retrieve(
                    query=f"{drug} warnings contraindications adverse effects interactions",
                    top_k=5,
                    drug_names=[drug],
                    section_names=["warnings", "contraindications", "adverse_reactions", "drug_interactions"],
                )
                all_results.extend(safety_response.results)

            # Retrieve specific interaction data if multiple drugs
            if len(all_drugs) >= 2:
                for i, drug1 in enumerate(all_drugs):
                    for drug2 in all_drugs[i+1:]:
                        interaction_response = await self.retrieval_service.retrieve(
                            query=f"{drug1} {drug2} interaction",
                            top_k=3,
                            drug_names=[drug1, drug2],
                            categories=["interactions"],
                        )
                        all_results.extend(interaction_response.results)

            # Extract citations
            citations = self._extract_citations(all_results)
            state.citations = citations

            # Step 3: Analyze interactions
            interactions = []
            if input_data.check_interactions and len(all_drugs) >= 2:
                state.add_step("interaction_analysis", {"drug_count": len(all_drugs)})
                interactions = await self._analyze_interactions(all_drugs, all_results, state)

            # Step 4: Extract adverse effects
            adverse_effects = []
            if input_data.check_adverse_effects:
                state.add_step("adverse_effect_analysis", {})
                adverse_effects = self._extract_adverse_effects(all_results, all_drugs)

            # Step 5: Extract contraindications
            contraindications = []
            if input_data.check_contraindications:
                state.add_step("contraindication_analysis", {})
                contraindications = self._extract_contraindications(
                    all_results,
                    input_data.patient_conditions
                )

            # Step 6: Extract black box warnings
            black_box_warnings = self._extract_black_box_warnings(all_results)

            # Step 7: Determine monitoring parameters
            monitoring = self._extract_monitoring_parameters(all_results, interactions)

            # Step 8: Generate comprehensive response
            state.add_step("response_generation", {"sources": len(all_results)})

            response_content = await self._generate_response(
                input_data,
                all_results,
                interactions,
                adverse_effects,
                contraindications,
                black_box_warnings,
                monitoring,
                state,
            )

            # Step 9: Assess overall risk
            risk_level, risk_summary = self._assess_overall_risk(
                interactions,
                black_box_warnings,
                contraindications,
            )

            # Calculate execution time
            execution_time = (time.time() - start_time) * 1000

            # Build response
            response = SafetyResponse(
                content=response_content,
                interactions=interactions,
                adverse_effects=adverse_effects,
                contraindications=contraindications,
                black_box_warnings=black_box_warnings,
                monitoring_parameters=monitoring,
                citations=citations,
                overall_risk_level=risk_level,
                risk_summary=risk_summary,
                drug_names=all_drugs,
                confidence=self._calculate_confidence(all_results, interactions),
                execution_time_ms=execution_time,
            )

            # Add disclaimer
            if self.config.include_disclaimer:
                response.content = MedicalPrompts.format_response_with_disclaimer(
                    response.content
                )

            state.response = response.content
            state.execution_time_ms = execution_time

            logger.info(
                "Drug safety analysis complete",
                drugs=len(all_drugs),
                interactions=len(interactions),
                execution_ms=execution_time,
            )

            return response

        except Exception as e:
            logger.error("Error in drug safety analysis", error=str(e))
            state.error = str(e)
            raise

    async def check_interactions(
        self,
        drugs: List[str],
    ) -> SafetyResponse:
        """
        Check interactions between multiple drugs.

        Args:
            drugs: List of drug names

        Returns:
            SafetyResponse with interaction analysis
        """
        query = SafetyQuery(
            query=f"Check drug interactions between {', '.join(drugs)}",
            drug_names=drugs,
            check_interactions=True,
            check_adverse_effects=False,
            check_contraindications=False,
        )
        return await self.process(query)

    async def get_adverse_effects(
        self,
        drug_name: str,
        include_frequency: bool = True,
    ) -> SafetyResponse:
        """
        Get adverse effect profile for a drug.

        Args:
            drug_name: Drug name
            include_frequency: Include frequency data

        Returns:
            SafetyResponse with adverse effects
        """
        query = SafetyQuery(
            query=f"Adverse effects and side effects of {drug_name}",
            drug_names=[drug_name],
            check_interactions=False,
            check_adverse_effects=True,
            check_contraindications=False,
        )
        return await self.process(query)

    async def check_contraindications(
        self,
        drug_name: str,
        patient_conditions: Optional[List[str]] = None,
    ) -> SafetyResponse:
        """
        Check contraindications for a drug.

        Args:
            drug_name: Drug name
            patient_conditions: Patient's medical conditions

        Returns:
            SafetyResponse with contraindication analysis
        """
        query = SafetyQuery(
            query=f"Contraindications for {drug_name}",
            drug_names=[drug_name],
            check_interactions=False,
            check_adverse_effects=False,
            check_contraindications=True,
            patient_conditions=patient_conditions or [],
        )
        return await self.process(query)

    async def safety_check_for_population(
        self,
        drug_name: str,
        population: str,
    ) -> SafetyResponse:
        """
        Check safety considerations for special populations.

        Args:
            drug_name: Drug name
            population: Population category (elderly, pediatric, pregnant, renal, hepatic)

        Returns:
            SafetyResponse with population-specific safety info
        """
        query = SafetyQuery(
            query=f"{drug_name} safety and dosing in {population} patients",
            drug_names=[drug_name],
            patient_population=population,
        )
        return await self.process(query)

    async def _analyze_interactions(
        self,
        drugs: List[str],
        results: List[RetrievalResult],
        state: AgentState,
    ) -> List[DrugInteraction]:
        """Analyze drug-drug interactions."""
        interactions = []

        # Generate pairs
        for i, drug1 in enumerate(drugs):
            for drug2 in drugs[i+1:]:
                # Find relevant results for this pair
                pair_results = [
                    r for r in results
                    if drug1.lower() in [d.lower() for d in r.drug_names] or
                       drug2.lower() in [d.lower() for d in r.drug_names] or
                       drug1.lower() in r.content.lower() or
                       drug2.lower() in r.content.lower()
                ]

                if pair_results:
                    interaction = await self._extract_interaction(
                        drug1, drug2, pair_results
                    )
                    if interaction:
                        interactions.append(interaction)

        return interactions

    async def _extract_interaction(
        self,
        drug1: str,
        drug2: str,
        results: List[RetrievalResult],
    ) -> Optional[DrugInteraction]:
        """Extract interaction details from results using LLM."""
        # Combine relevant content
        context = "\n".join([r.content for r in results[:5]])

        if not context.strip():
            return None

        # Check for interaction keywords
        context_lower = context.lower()

        # Determine severity from keywords
        severity = InteractionSeverity.UNKNOWN
        if any(kw in context_lower for kw in self.MAJOR_KEYWORDS):
            severity = InteractionSeverity.MAJOR
        elif any(kw in context_lower for kw in self.MODERATE_KEYWORDS):
            severity = InteractionSeverity.MODERATE
        elif "minor" in context_lower or "minimal" in context_lower:
            severity = InteractionSeverity.MINOR

        # Use LLM to extract structured interaction info
        prompt = f"""Analyze the following information about a potential interaction between {drug1} and {drug2}.

CONTEXT:
{context[:3000]}

Extract the following (respond with "Not specified" if information is not available):
1. INTERACTION DESCRIPTION: (1-2 sentences describing the interaction)
2. MECHANISM: (how the interaction occurs)
3. CLINICAL EFFECTS: (what happens clinically)
4. MANAGEMENT: (how to manage this interaction)

Format your response exactly as:
DESCRIPTION: [your response]
MECHANISM: [your response]
EFFECTS: [your response]
MANAGEMENT: [your response]"""

        messages = [
            Message.system("You are a clinical pharmacist analyzing drug interactions. Be concise and clinically focused."),
            Message.user(prompt),
        ]

        try:
            llm_response = await self.llm.generate(messages, max_tokens=500, temperature=0.1)
            parsed = self._parse_interaction_response(llm_response.content)

            return DrugInteraction(
                drug1=drug1,
                drug2=drug2,
                severity=severity,
                description=parsed.get("description", "Potential interaction identified"),
                mechanism=parsed.get("mechanism", ""),
                clinical_effects=parsed.get("effects", "").split(";") if parsed.get("effects") else [],
                management=parsed.get("management", ""),
                citations=[
                    Citation(
                        source_name=r.source_name or "Unknown",
                        section_name=r.section_name,
                        drug_names=r.drug_names,
                    )
                    for r in results[:3]
                ],
            )
        except Exception as e:
            logger.warning(f"Failed to extract interaction details: {e}")
            return DrugInteraction(
                drug1=drug1,
                drug2=drug2,
                severity=severity,
                description="Potential interaction - review clinical literature",
            )

    def _parse_interaction_response(self, response: str) -> Dict[str, str]:
        """Parse LLM response for interaction details."""
        result = {}
        lines = response.split("\n")

        for line in lines:
            line = line.strip()
            if line.startswith("DESCRIPTION:"):
                result["description"] = line.replace("DESCRIPTION:", "").strip()
            elif line.startswith("MECHANISM:"):
                result["mechanism"] = line.replace("MECHANISM:", "").strip()
            elif line.startswith("EFFECTS:"):
                result["effects"] = line.replace("EFFECTS:", "").strip()
            elif line.startswith("MANAGEMENT:"):
                result["management"] = line.replace("MANAGEMENT:", "").strip()

        return result

    def _extract_adverse_effects(
        self,
        results: List[RetrievalResult],
        drugs: List[str],
    ) -> List[AdverseEffect]:
        """Extract adverse effects from retrieval results."""
        adverse_effects = []
        seen_effects = set()

        # Keywords for frequency
        frequency_patterns = {
            AdverseEffectFrequency.VERY_COMMON: [">10%", "very common", "most common"],
            AdverseEffectFrequency.COMMON: ["1-10%", "common", "frequent"],
            AdverseEffectFrequency.UNCOMMON: ["0.1-1%", "uncommon", "infrequent"],
            AdverseEffectFrequency.RARE: ["0.01-0.1%", "rare"],
            AdverseEffectFrequency.VERY_RARE: ["<0.01%", "very rare"],
        }

        # Common adverse effects to look for
        common_effects = [
            "nausea", "vomiting", "diarrhea", "headache", "dizziness",
            "fatigue", "rash", "constipation", "abdominal pain", "insomnia",
            "drowsiness", "dry mouth", "weight gain", "weight loss",
            "hypotension", "hypertension", "tachycardia", "bradycardia",
        ]

        for result in results:
            if result.section_name and "adverse" in result.section_name.lower():
                content_lower = result.content.lower()

                for effect in common_effects:
                    if effect in content_lower and effect not in seen_effects:
                        # Determine frequency
                        frequency = AdverseEffectFrequency.UNKNOWN
                        for freq, patterns in frequency_patterns.items():
                            if any(p in content_lower for p in patterns):
                                frequency = freq
                                break

                        adverse_effects.append(AdverseEffect(
                            effect=effect.title(),
                            frequency=frequency,
                        ))
                        seen_effects.add(effect)

        return adverse_effects[:15]  # Limit to 15 effects

    def _extract_contraindications(
        self,
        results: List[RetrievalResult],
        patient_conditions: List[str],
    ) -> List[Contraindication]:
        """Extract contraindications from results."""
        contraindications = []
        seen = set()

        for result in results:
            if result.section_name and "contraindication" in result.section_name.lower():
                # Parse contraindication content
                lines = result.content.split("\n")
                for line in lines:
                    line = line.strip()
                    if len(line) > 20 and line not in seen:
                        # Determine type
                        ci_type = "relative"
                        if any(kw in line.lower() for kw in ["absolute", "do not use", "contraindicated"]):
                            ci_type = "absolute"

                        contraindications.append(Contraindication(
                            condition=line[:200],
                            type=ci_type,
                            reason="See FDA labeling",
                        ))
                        seen.add(line)

        # Check if any patient conditions match
        for condition in patient_conditions:
            for ci in contraindications:
                if condition.lower() in ci.condition.lower():
                    ci.type = "absolute"  # Escalate if patient has the condition

        return contraindications[:10]

    def _extract_black_box_warnings(
        self,
        results: List[RetrievalResult],
    ) -> List[str]:
        """Extract black box warnings from results."""
        warnings = []

        black_box_keywords = [
            "black box warning", "boxed warning", "black-box",
            "WARNING:", "WARNINGS AND PRECAUTIONS",
        ]

        for result in results:
            content = result.content
            content_lower = content.lower()

            if any(kw.lower() in content_lower for kw in black_box_keywords):
                # Extract the warning text
                sentences = content.split(".")
                for sentence in sentences:
                    if any(kw.lower() in sentence.lower() for kw in black_box_keywords):
                        warning = sentence.strip()
                        if warning and len(warning) > 20 and warning not in warnings:
                            warnings.append(warning)

        return warnings[:5]

    def _extract_monitoring_parameters(
        self,
        results: List[RetrievalResult],
        interactions: List[DrugInteraction],
    ) -> List[str]:
        """Extract monitoring parameters."""
        monitoring = set()

        # Common monitoring parameters
        monitoring_keywords = {
            "blood pressure": "Blood pressure monitoring",
            "heart rate": "Heart rate monitoring",
            "renal function": "Renal function (BUN, creatinine)",
            "liver function": "Liver function tests (LFTs)",
            "complete blood count": "Complete blood count (CBC)",
            "electrolytes": "Serum electrolytes",
            "blood glucose": "Blood glucose levels",
            "INR": "INR/PT monitoring",
            "platelets": "Platelet count",
            "potassium": "Serum potassium",
        }

        for result in results:
            content_lower = result.content.lower()
            for keyword, param in monitoring_keywords.items():
                if keyword in content_lower:
                    monitoring.add(param)

        # Add monitoring based on interactions
        for interaction in interactions:
            if interaction.severity == InteractionSeverity.MAJOR:
                monitoring.add("Close clinical monitoring recommended")
            if interaction.monitoring:
                monitoring.update(interaction.monitoring)

        return list(monitoring)[:10]

    def _assess_overall_risk(
        self,
        interactions: List[DrugInteraction],
        black_box_warnings: List[str],
        contraindications: List[Contraindication],
    ) -> Tuple[str, str]:
        """Assess overall risk level."""
        # Count major concerns
        major_interactions = sum(1 for i in interactions if i.severity == InteractionSeverity.MAJOR)
        moderate_interactions = sum(1 for i in interactions if i.severity == InteractionSeverity.MODERATE)
        absolute_contraindications = sum(1 for c in contraindications if c.type == "absolute")

        if major_interactions > 0 or absolute_contraindications > 0 or len(black_box_warnings) > 0:
            return "high", f"Found {major_interactions} major interaction(s), {len(black_box_warnings)} black box warning(s), and {absolute_contraindications} absolute contraindication(s). Careful clinical evaluation required."

        if moderate_interactions > 0:
            return "moderate", f"Found {moderate_interactions} moderate interaction(s). Consider alternatives or implement monitoring."

        return "low", "No major safety concerns identified based on available data."

    def _calculate_confidence(
        self,
        results: List[RetrievalResult],
        interactions: List[DrugInteraction],
    ) -> float:
        """Calculate confidence score."""
        if not results:
            return 0.0

        # Base confidence on retrieval scores
        avg_score = sum(r.score for r in results) / len(results)

        # Boost if we found specific interaction data
        if interactions:
            avg_score += 0.1

        return min(avg_score, 1.0)

    async def _generate_response(
        self,
        query: SafetyQuery,
        results: List[RetrievalResult],
        interactions: List[DrugInteraction],
        adverse_effects: List[AdverseEffect],
        contraindications: List[Contraindication],
        black_box_warnings: List[str],
        monitoring: List[str],
        state: AgentState,
    ) -> str:
        """Generate comprehensive safety response."""
        # Format context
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

        # Build prompt
        drug_list = ", ".join(state.drug_names)
        prompt = f"""Based on the following safety information, provide a comprehensive drug safety analysis.

DRUGS: {drug_list}
QUERY: {query.query}

RETRIEVED SAFETY DATA:
{context}

IDENTIFIED INTERACTIONS:
{self._format_interactions_for_prompt(interactions)}

Please provide:
1. **Safety Summary**: Brief overview of key safety concerns
2. **Interaction Analysis**: Detailed interaction review if applicable
3. **Key Warnings**: Important safety warnings including any black box warnings
4. **Monitoring Recommendations**: What should be monitored
5. **Clinical Recommendations**: Actionable guidance for healthcare providers

Be specific, cite sources, and prioritize clinically significant information."""

        messages = [
            Message.system(MedicalPrompts.DRUG_SAFETY_SYSTEM.template),
            Message.user(prompt),
        ]

        response = await self.llm.generate(
            messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        return response.content

    def _format_interactions_for_prompt(
        self,
        interactions: List[DrugInteraction],
    ) -> str:
        """Format interactions for prompt."""
        if not interactions:
            return "No significant interactions identified."

        lines = []
        for i in interactions:
            lines.append(f"- {i.drug1} + {i.drug2} [{i.severity.value}]: {i.description}")

        return "\n".join(lines)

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
                    chunk_id=result.chunk_id,
                    drug_names=result.drug_names,
                    relevance_score=result.score,
                ))
                seen.add(key)

        return citations

    async def health_check(self) -> bool:
        """Check if agent is healthy."""
        try:
            test_messages = [Message.user("Hello")]
            response = await self.llm.generate(test_messages, max_tokens=10)
            return len(response.content) > 0
        except Exception as e:
            logger.error("Health check failed", error=str(e))
            return False
