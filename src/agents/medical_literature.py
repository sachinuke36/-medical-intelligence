"""
Medical Literature Agent for research synthesis.

Specializes in analyzing and synthesizing medical literature,
drug information, and FDA labels for healthcare professionals.
"""

import time
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field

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
from src.guardrails.clinical_safety import ClinicalSafetyGuardrail, SafetyAlert

logger = get_logger(__name__)


@dataclass
class LiteratureQuery:
    """Input query for literature agent."""

    query: str
    drug_names: List[str] = field(default_factory=list)
    categories: List[str] = field(default_factory=list)
    section_names: List[str] = field(default_factory=list)
    max_sources: int = 10

    # Query type hints
    is_comparison: bool = False
    is_interaction_query: bool = False
    is_adverse_effect_query: bool = False
    is_dosing_query: bool = False


@dataclass
class LiteratureResponse:
    """Response from literature agent."""

    content: str
    citations: List[Citation] = field(default_factory=list)
    summary: str = ""
    key_points: List[str] = field(default_factory=list)

    # Extracted information
    drug_names: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    contraindications: List[str] = field(default_factory=list)

    # Metadata
    confidence: float = 0.0
    execution_time_ms: float = 0.0
    sources_used: int = 0

    # Suggested follow-ups
    related_queries: List[str] = field(default_factory=list)

    def to_agent_response(self) -> AgentResponse:
        """Convert to standard AgentResponse."""
        return AgentResponse(
            content=self.content,
            citations=self.citations,
            confidence=self.confidence,
            agent_type=AgentType.MEDICAL_LITERATURE,
            execution_time_ms=self.execution_time_ms,
            metadata={
                "summary": self.summary,
                "key_points": self.key_points,
                "drug_names": self.drug_names,
                "contraindications": self.contraindications,
                "sources_used": self.sources_used,
            },
            warnings=self.warnings,
            suggested_queries=self.related_queries,
        )


class MedicalLiteratureAgent(BaseAgent[LiteratureQuery, LiteratureResponse]):
    """
    Medical Literature Research Agent.

    Specializes in:
    - Synthesizing drug information from FDA labels
    - Summarizing medical literature
    - Extracting key clinical information
    - Providing evidence-based responses with citations

    Usage:
        agent = MedicalLiteratureAgent(
            llm=groq_llm,
            retrieval_service=retrieval_service,
        )

        query = LiteratureQuery(
            query="What is metformin used for?",
            drug_names=["metformin"],
        )

        response = await agent.process(query)
    """

    def __init__(
        self,
        llm: BaseLLM,
        retrieval_service: RetrievalService,
        query_processor: Optional[QueryProcessor] = None,
        config: Optional[AgentConfig] = None,
    ):
        """
        Initialize Medical Literature Agent.

        Args:
            llm: Language model for generation
            retrieval_service: Retrieval service for document search
            query_processor: Query processor for NER and expansion
            config: Agent configuration
        """
        super().__init__(config=config, name="MedicalLiteratureAgent")

        self.llm = llm
        self.retrieval_service = retrieval_service
        self.query_processor = query_processor or QueryProcessor()
        self.clinical_safety = ClinicalSafetyGuardrail()

        logger.info("Initialized MedicalLiteratureAgent with clinical safety guardrails")

    @property
    def agent_type(self) -> AgentType:
        return AgentType.MEDICAL_LITERATURE

    async def process(
        self,
        input_data: LiteratureQuery,
        state: Optional[AgentState] = None,
    ) -> LiteratureResponse:
        """
        Process a literature query.

        Args:
            input_data: Literature query
            state: Optional agent state

        Returns:
            LiteratureResponse with synthesized information
        """
        start_time = time.time()

        # Create or use state
        state = state or self.create_state(input_data.query)
        state.query = input_data.query

        try:
            # Step 0: Run clinical safety analysis
            state.add_step("clinical_safety_analysis", {"query": input_data.query})
            clinical_entities, safety_alerts = self.clinical_safety.analyze(input_data.query)

            # Store safety alerts for inclusion in response
            self._current_safety_alerts = safety_alerts
            self._current_clinical_entities = clinical_entities

            # Step 1: Process query
            state.add_step("query_processing", {"query": input_data.query})
            processed = self.query_processor.process(input_data.query)

            state.processed_query = processed.processed
            # Merge drug names from both sources
            state.drug_names = list(set(
                (input_data.drug_names or []) +
                processed.drug_names +
                clinical_entities.medications
            ))
            state.intent = processed.intent

            # Detect query type from intent
            if processed.intent == "drug_interaction":
                input_data.is_interaction_query = True
            elif processed.intent == "adverse_effects":
                input_data.is_adverse_effect_query = True
            elif processed.intent == "dosing":
                input_data.is_dosing_query = True

            # Step 2: Retrieve relevant documents
            state.add_step("retrieval", {
                "drug_names": state.drug_names,
                "categories": input_data.categories,
            })

            retrieval_response = await self.retrieval_service.retrieve(
                query=input_data.query,
                top_k=input_data.max_sources,
                drug_names=state.drug_names or None,
                categories=input_data.categories or None,
                section_names=input_data.section_names or None,
            )

            results = retrieval_response.results
            state.retrieved_documents = [
                {
                    "content": r.content,
                    "source_name": r.source_name,
                    "section_name": r.section_name,
                    "drug_names": r.drug_names,
                    "score": r.score,
                }
                for r in results
            ]

            # Step 3: Extract citations
            citations = self._extract_citations(results)
            state.citations = citations

            # Step 4: Generate response
            state.add_step("generation", {"sources": len(results)})

            if not results:
                response_content = self._generate_no_results_response(input_data)
                confidence = 0.0
            else:
                response_content, confidence = await self._generate_response(
                    input_data, results, state
                )

            # Step 5: Extract key information
            key_points = self._extract_key_points(response_content)
            warnings = self._extract_warnings(results)
            contraindications = self._extract_contraindications(results)

            # Add critical safety alerts to warnings
            for alert in safety_alerts:
                if alert.severity in ['critical', 'high']:
                    warning_text = f"[{alert.severity.upper()}] {alert.title}: {alert.description}"
                    if warning_text not in warnings:
                        warnings.insert(0, warning_text)

            # Step 6: Generate related queries
            related_queries = self._suggest_related_queries(input_data, state)

            # Calculate execution time
            execution_time = (time.time() - start_time) * 1000

            # Build response
            response = LiteratureResponse(
                content=response_content,
                citations=citations,
                summary=self._generate_summary(response_content),
                key_points=key_points,
                drug_names=state.drug_names,
                warnings=warnings,
                contraindications=contraindications,
                confidence=confidence,
                execution_time_ms=execution_time,
                sources_used=len(results),
                related_queries=related_queries,
            )

            # Add disclaimer if configured
            if self.config.include_disclaimer:
                response.content = MedicalPrompts.format_response_with_disclaimer(
                    response.content
                )

            state.response = response.content
            state.execution_time_ms = execution_time

            logger.info(
                "Literature query processed",
                query_length=len(input_data.query),
                sources=len(results),
                execution_ms=execution_time,
            )

            return response

        except Exception as e:
            logger.error("Error processing literature query", error=str(e))
            state.error = str(e)
            raise

    async def _generate_response(
        self,
        query: LiteratureQuery,
        results: List[RetrievalResult],
        state: AgentState,
    ) -> tuple[str, float]:
        """
        Generate synthesized response from retrieved documents.

        Args:
            query: Original query
            results: Retrieved documents
            state: Agent state

        Returns:
            Tuple of (response_content, confidence)
        """
        # Format context from results
        base_context = MedicalPrompts.format_context(
            [
                {
                    "content": r.content,
                    "source_name": r.source_name or "Unknown",
                    "section_name": r.section_name or "",
                    "drug_names": r.drug_names,
                }
                for r in results
            ],
            max_length=5000,
        )

        # Prepend clinical safety alerts to context
        safety_context = ""
        if hasattr(self, '_current_safety_alerts') and self._current_safety_alerts:
            safety_context = self.clinical_safety.format_alerts_for_prompt(self._current_safety_alerts)

        context = safety_context + "\n\n" + base_context if safety_context else base_context

        # Select appropriate prompt based on query type
        if query.is_interaction_query and len(state.drug_names) >= 2:
            prompt = MedicalPrompts.DRUG_INTERACTION_ANALYSIS.format(
                drugs=", ".join(state.drug_names),
                context=context,
            )
        elif query.is_adverse_effect_query and state.drug_names:
            prompt = MedicalPrompts.ADVERSE_EFFECT_SUMMARY.format(
                query=query.query,
                drug_name=state.drug_names[0],
                context=context,
            )
        elif query.is_dosing_query and state.drug_names:
            prompt = MedicalPrompts.DOSING_INFORMATION.format(
                query=query.query,
                drug_name=state.drug_names[0],
                population="general",
                context=context,
            )
        else:
            prompt = MedicalPrompts.LITERATURE_SYNTHESIS.format(
                query=query.query,
                context=context,
            )

        # Build messages with clinical safety rules
        system_prompt = (
            MedicalPrompts.MEDICAL_LITERATURE_SYSTEM.template +
            "\n\n" +
            MedicalPrompts.CLINICAL_SAFETY_RULES
        )
        messages = [
            Message.system(system_prompt),
            Message.user(prompt),
        ]

        # Generate response
        llm_response = await self.llm.generate(
            messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        # Calculate confidence based on retrieval scores
        avg_score = sum(r.score for r in results) / len(results) if results else 0
        confidence = min(avg_score * 1.2, 1.0)  # Scale and cap

        return llm_response.content, confidence

    def _generate_no_results_response(self, query: LiteratureQuery) -> str:
        """Generate response when no documents are found."""
        drug_info = ""
        if query.drug_names:
            drug_info = f" for {', '.join(query.drug_names)}"

        return f"""I was unable to find relevant information{drug_info} in the available medical literature database.

This could mean:
1. The specific information may not be in the current document collection
2. The query terms may need to be refined
3. The drug or topic may require additional data sources

**Recommendations:**
- Try rephrasing your query with different medical terminology
- Check official FDA drug labeling at DailyMed (https://dailymed.nlm.nih.gov)
- Consult clinical pharmacology references

If this is for a clinical decision, please consult with a clinical pharmacist or refer to primary medical literature."""

    def _extract_citations(
        self,
        results: List[RetrievalResult],
    ) -> List[Citation]:
        """Extract citations from retrieval results."""
        citations = []
        seen = set()

        for result in results:
            # Create unique key
            key = (result.source_name, result.section_name, tuple(result.drug_names))
            if key in seen:
                continue
            seen.add(key)

            citation = Citation(
                source_name=result.source_name or "Unknown",
                section_name=result.section_name,
                document_id=result.document_id,
                chunk_id=result.chunk_id,
                drug_names=result.drug_names,
                url=result.source_url,
                relevance_score=result.score,
            )
            citations.append(citation)

        return citations

    def _extract_key_points(self, content: str) -> List[str]:
        """Extract key points from response content."""
        key_points = []

        # Look for bullet points or numbered lists
        lines = content.split("\n")
        for line in lines:
            line = line.strip()
            if line.startswith(("-", "*", "•")) or (
                len(line) > 2 and line[0].isdigit() and line[1] in ".)"
            ):
                # Clean the bullet/number
                point = line.lstrip("-*•0123456789.) ").strip()
                if len(point) > 10:  # Skip very short points
                    key_points.append(point)

        return key_points[:10]  # Limit to 10 key points

    def _extract_warnings(
        self,
        results: List[RetrievalResult],
    ) -> List[str]:
        """Extract warning information from results."""
        warnings = []

        warning_keywords = [
            "black box warning",
            "boxed warning",
            "warning:",
            "caution:",
            "do not use",
            "contraindicated",
            "life-threatening",
            "fatal",
            "serious adverse",
        ]

        for result in results:
            content_lower = result.content.lower()
            for keyword in warning_keywords:
                if keyword in content_lower:
                    # Extract the sentence containing the warning
                    sentences = result.content.split(".")
                    for sentence in sentences:
                        if keyword in sentence.lower():
                            warning = sentence.strip()
                            if warning and warning not in warnings:
                                warnings.append(warning)
                                break

        return warnings[:5]  # Limit to 5 warnings

    def _extract_contraindications(
        self,
        results: List[RetrievalResult],
    ) -> List[str]:
        """Extract contraindication information."""
        contraindications = []

        for result in results:
            if result.section_name and "contraindication" in result.section_name.lower():
                # This is a contraindication section
                lines = result.content.split("\n")
                for line in lines:
                    line = line.strip()
                    if len(line) > 20 and line not in contraindications:
                        contraindications.append(line)

        return contraindications[:5]

    def _generate_summary(self, content: str) -> str:
        """Generate a brief summary of the response."""
        # Take first paragraph or first 200 characters
        paragraphs = content.split("\n\n")
        if paragraphs:
            first_para = paragraphs[0].strip()
            if len(first_para) > 200:
                return first_para[:200] + "..."
            return first_para
        return content[:200] + "..." if len(content) > 200 else content

    def _suggest_related_queries(
        self,
        query: LiteratureQuery,
        state: AgentState,
    ) -> List[str]:
        """Suggest related follow-up queries."""
        suggestions = []

        if state.drug_names:
            drug = state.drug_names[0]

            if not query.is_adverse_effect_query:
                suggestions.append(f"What are the side effects of {drug}?")

            if not query.is_dosing_query:
                suggestions.append(f"What is the recommended dosage for {drug}?")

            if not query.is_interaction_query:
                suggestions.append(f"What drugs interact with {drug}?")

            suggestions.append(f"What are the contraindications for {drug}?")

        return suggestions[:3]

    async def synthesize_comparison(
        self,
        drugs: List[str],
        criteria: Optional[List[str]] = None,
    ) -> LiteratureResponse:
        """
        Compare multiple drugs.

        Args:
            drugs: List of drug names to compare
            criteria: Comparison criteria (efficacy, safety, cost, etc.)

        Returns:
            LiteratureResponse with comparison
        """
        criteria = criteria or ["efficacy", "safety", "dosing", "interactions"]

        query = LiteratureQuery(
            query=f"Compare {' and '.join(drugs)}",
            drug_names=drugs,
            is_comparison=True,
        )

        # Retrieve information for each drug
        all_results = []
        for drug in drugs:
            response = await self.retrieval_service.retrieve(
                query=f"{drug} {' '.join(criteria)}",
                drug_names=[drug],
                top_k=5,
            )
            all_results.extend(response.results)

        # Generate comparison using special prompt
        context = MedicalPrompts.format_context(
            [
                {
                    "content": r.content,
                    "source_name": r.source_name or "Unknown",
                    "section_name": r.section_name or "",
                    "drug_names": r.drug_names,
                }
                for r in all_results
            ]
        )

        prompt = MedicalPrompts.COMPARATIVE_ANALYSIS.format(
            drugs=", ".join(drugs),
            criteria=", ".join(criteria),
            context=context,
        )

        messages = [
            Message.system(MedicalPrompts.MEDICAL_LITERATURE_SYSTEM.template),
            Message.user(prompt),
        ]

        llm_response = await self.llm.generate(messages)

        return LiteratureResponse(
            content=llm_response.content,
            citations=self._extract_citations(all_results),
            drug_names=drugs,
            sources_used=len(all_results),
        )

    async def health_check(self) -> bool:
        """Check if agent is healthy."""
        try:
            # Check LLM
            test_messages = [Message.user("Hello")]
            response = await self.llm.generate(test_messages, max_tokens=10)

            # Check retrieval
            health = await self.retrieval_service.health_check()

            return len(response.content) > 0 and health.get("dense_retriever", False)

        except Exception as e:
            logger.error("Health check failed", error=str(e))
            return False
