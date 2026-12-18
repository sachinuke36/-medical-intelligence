"""
Clinical Multi-Query Retrieval System.

Implements entity-aware retrieval that:
1. Extracts clinical entities (medications, conditions, comorbidities)
2. Generates multiple targeted queries for comprehensive retrieval
3. Specifically retrieves drug-drug interaction and contraindication chunks
4. Merges and deduplicates results with safety-first ranking
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import asyncio

from config.logging_config import get_logger
from src.guardrails.clinical_safety import (
    ClinicalEntityExtractor,
    ClinicalEntity,
    ClinicalSafetyGuardrail,
    SafetyAlert,
)

logger = get_logger(__name__)


@dataclass
class ClinicalQuery:
    """A targeted clinical query for retrieval."""
    query: str
    query_type: str  # "primary", "interaction", "contraindication", "safety", "dosing"
    priority: int  # 1 = highest
    entities: List[str] = field(default_factory=list)


@dataclass
class ClinicalRetrievalResult:
    """Result from clinical retrieval with metadata."""
    content: str
    source: str
    section: str
    relevance_score: float
    query_type: str
    drug_names: List[str] = field(default_factory=list)
    is_safety_critical: bool = False


class ClinicalQueryGenerator:
    """
    Generates multiple targeted queries from a clinical case.

    For a gout case with CKD and multiple medications, generates:
    - Primary query about condition/treatment
    - Drug interaction queries for each medication pair
    - Contraindication queries for each medication + comorbidity
    - Renal dosing queries if CKD present
    - Safety/warning queries for high-risk scenarios
    """

    # Query templates for different clinical scenarios
    INTERACTION_TEMPLATES = [
        "{drug1} {drug2} interaction",
        "{drug1} {drug2} drug interaction clinical significance",
        "{drug1} combined with {drug2} risk",
        "concomitant {drug1} {drug2} adverse effects",
    ]

    CONTRAINDICATION_TEMPLATES = [
        "{drug} contraindication {condition}",
        "{drug} use in {condition} safety",
        "{drug} {condition} precautions warnings",
        "avoid {drug} in {condition}",
    ]

    RENAL_DOSING_TEMPLATES = [
        "{drug} renal impairment dosing",
        "{drug} CKD dose adjustment",
        "{drug} eGFR dosing",
        "{drug} kidney disease contraindication",
    ]

    SAFETY_TEMPLATES = [
        "{drug} black box warning",
        "{drug} serious adverse reactions",
        "{drug} FDA safety alert",
        "{condition} treatment contraindications",
    ]

    def __init__(self):
        self.entity_extractor = ClinicalEntityExtractor()

    def generate_queries(
        self,
        original_query: str,
        max_queries: int = 10,
    ) -> Tuple[List[ClinicalQuery], ClinicalEntity]:
        """
        Generate multiple targeted clinical queries.

        Args:
            original_query: Original clinical case/question
            max_queries: Maximum number of queries to generate

        Returns:
            Tuple of (List[ClinicalQuery], ClinicalEntity)
        """
        queries = []

        # Extract clinical entities
        entities = self.entity_extractor.extract(original_query)

        # 1. Primary query (original)
        queries.append(ClinicalQuery(
            query=original_query,
            query_type="primary",
            priority=1,
        ))

        # 2. Drug interaction queries (highest priority for safety)
        medications = entities.medications
        if len(medications) >= 2:
            # Generate pairwise interaction queries
            for i, drug1 in enumerate(medications):
                for drug2 in medications[i+1:]:
                    queries.append(ClinicalQuery(
                        query=f"{drug1} {drug2} drug interaction clinical effect",
                        query_type="interaction",
                        priority=1,
                        entities=[drug1, drug2],
                    ))

        # 3. Triple Whammy specific query
        ace_arb = set(medications) & {'lisinopril', 'enalapril', 'ramipril', 'losartan', 'valsartan'}
        diuretics = set(medications) & {'hydrochlorothiazide', 'hctz', 'furosemide', 'chlorthalidone'}

        if ace_arb and diuretics:
            queries.append(ClinicalQuery(
                query="ACE inhibitor diuretic NSAID triple whammy acute kidney injury risk",
                query_type="interaction",
                priority=1,
                entities=list(ace_arb | diuretics),
            ))

        # 4. Contraindication queries for comorbidities
        for med in medications:
            for comorb in entities.comorbidities:
                if 'ckd' in comorb or 'renal' in comorb:
                    queries.append(ClinicalQuery(
                        query=f"{med} renal impairment contraindication CKD",
                        query_type="contraindication",
                        priority=2,
                        entities=[med],
                    ))

        # 5. Renal dosing queries if CKD present
        if any('ckd' in c or 'renal' in c for c in entities.comorbidities):
            egfr = entities.lab_values.get('egfr')
            for med in medications:
                queries.append(ClinicalQuery(
                    query=f"{med} dose adjustment renal impairment eGFR",
                    query_type="dosing",
                    priority=2,
                    entities=[med],
                ))

            # Specific query for NSAID risk in CKD
            queries.append(ClinicalQuery(
                query="NSAID nephrotoxicity chronic kidney disease contraindication",
                query_type="safety",
                priority=1,
            ))

        # 6. Condition-specific treatment queries
        conditions = entities.conditions
        for cond in conditions:
            if 'gout' in cond or 'podagra' in cond or 'uric' in cond:
                queries.append(ClinicalQuery(
                    query="acute gout treatment options CKD renal impairment",
                    query_type="primary",
                    priority=2,
                ))
                queries.append(ClinicalQuery(
                    query="colchicine renal dosing CKD adjustment",
                    query_type="dosing",
                    priority=2,
                ))
                queries.append(ClinicalQuery(
                    query="corticosteroid gout treatment alternative NSAID",
                    query_type="primary",
                    priority=3,
                ))

        # 7. Red flag differential queries
        if any(term in original_query.lower() for term in ['joint', 'swollen', 'hot', 'arthritis']):
            queries.append(ClinicalQuery(
                query="septic arthritis differential diagnosis acute monoarthritis",
                query_type="safety",
                priority=1,
            ))
            queries.append(ClinicalQuery(
                query="arthrocentesis joint aspiration indication",
                query_type="safety",
                priority=2,
            ))

        # Deduplicate and limit
        seen_queries = set()
        unique_queries = []
        for q in queries:
            q_normalized = q.query.lower().strip()
            if q_normalized not in seen_queries:
                seen_queries.add(q_normalized)
                unique_queries.append(q)

        # Sort by priority
        unique_queries.sort(key=lambda x: x.priority)

        # Limit total queries
        limited_queries = unique_queries[:max_queries]

        logger.info(
            "Generated clinical queries",
            original_query_length=len(original_query),
            total_queries=len(limited_queries),
            interaction_queries=sum(1 for q in limited_queries if q.query_type == "interaction"),
            safety_queries=sum(1 for q in limited_queries if q.query_type == "safety"),
        )

        return limited_queries, entities


class ClinicalMultiQueryRetriever:
    """
    Performs multi-query retrieval with clinical entity awareness.

    Executes multiple targeted queries and merges results with
    safety-first ranking.
    """

    def __init__(
        self,
        retrieval_service,
        max_results_per_query: int = 3,
        total_max_results: int = 10,
    ):
        """
        Initialize clinical retriever.

        Args:
            retrieval_service: Base retrieval service
            max_results_per_query: Max results per individual query
            total_max_results: Total max results after merging
        """
        self.retrieval_service = retrieval_service
        self.query_generator = ClinicalQueryGenerator()
        self.safety_guardrail = ClinicalSafetyGuardrail()
        self.max_results_per_query = max_results_per_query
        self.total_max_results = total_max_results

    async def retrieve(
        self,
        query: str,
        include_safety_analysis: bool = True,
    ) -> Dict[str, Any]:
        """
        Perform clinical multi-query retrieval.

        Args:
            query: Clinical query/case
            include_safety_analysis: Whether to include safety analysis

        Returns:
            Dict with:
                - results: List of retrieval results
                - entities: Extracted clinical entities
                - safety_alerts: List of safety alerts
                - queries_executed: List of queries used
        """
        # Generate targeted queries
        clinical_queries, entities = self.query_generator.generate_queries(query)

        # Perform safety analysis
        safety_alerts = []
        if include_safety_analysis:
            _, safety_alerts = self.safety_guardrail.analyze(query)

        # Execute all queries (can be parallelized)
        all_results = []
        queries_executed = []

        for cq in clinical_queries:
            try:
                results = await self.retrieval_service.retrieve(
                    query=cq.query,
                    top_k=self.max_results_per_query,
                )

                # Tag results with query type
                for r in results:
                    r_dict = {
                        'content': r.content if hasattr(r, 'content') else str(r),
                        'source': getattr(r, 'source_name', 'Unknown'),
                        'section': getattr(r, 'section_name', ''),
                        'score': getattr(r, 'score', 0.0),
                        'query_type': cq.query_type,
                        'drug_names': getattr(r, 'drug_names', []) or
                                     (r.metadata.get('drug_names', []) if hasattr(r, 'metadata') else []),
                        'is_safety_critical': cq.query_type in ['interaction', 'safety', 'contraindication'],
                    }
                    all_results.append(r_dict)

                queries_executed.append({
                    'query': cq.query,
                    'type': cq.query_type,
                    'results_count': len(results),
                })

            except Exception as e:
                logger.warning(f"Query failed: {cq.query[:50]}... - {e}")
                continue

        # Merge and deduplicate results
        merged_results = self._merge_results(all_results)

        # Sort with safety-critical results first
        merged_results.sort(
            key=lambda x: (
                not x['is_safety_critical'],  # Safety critical first
                -x['score'],  # Then by score
            )
        )

        # Limit total results
        final_results = merged_results[:self.total_max_results]

        logger.info(
            "Clinical retrieval complete",
            queries_executed=len(queries_executed),
            total_results=len(final_results),
            safety_critical_results=sum(1 for r in final_results if r['is_safety_critical']),
            safety_alerts=len(safety_alerts),
        )

        return {
            'results': final_results,
            'entities': {
                'medications': entities.medications,
                'conditions': entities.conditions,
                'comorbidities': entities.comorbidities,
                'lab_values': entities.lab_values,
                'demographics': entities.demographics,
            },
            'safety_alerts': safety_alerts,
            'queries_executed': queries_executed,
        }

    def _merge_results(self, results: List[Dict]) -> List[Dict]:
        """Merge and deduplicate results based on content similarity."""
        seen_content = {}

        for r in results:
            # Create a simple hash based on first 200 chars of content
            content_key = r['content'][:200].lower().strip()

            if content_key not in seen_content:
                seen_content[content_key] = r
            else:
                # Keep the one with higher score or safety-critical status
                existing = seen_content[content_key]
                if r['is_safety_critical'] and not existing['is_safety_critical']:
                    seen_content[content_key] = r
                elif r['score'] > existing['score']:
                    seen_content[content_key] = r

        return list(seen_content.values())


def format_clinical_context(
    retrieval_result: Dict[str, Any],
    max_length: int = 10000,
) -> str:
    """
    Format clinical retrieval results for LLM context.

    Prioritizes safety-critical information and includes alerts.
    """
    sections = []

    # Add safety alerts first
    alerts = retrieval_result.get('safety_alerts', [])
    if alerts:
        sections.append("=" * 60)
        sections.append("CLINICAL SAFETY ALERTS - MUST ADDRESS")
        sections.append("=" * 60)
        for i, alert in enumerate(alerts, 1):
            sections.append(f"\n[{alert.severity.upper()}] {alert.title}")
            sections.append(f"  {alert.description}")
            sections.append(f"  Recommendation: {alert.recommendation}")
        sections.append("")

    # Add extracted entities summary
    entities = retrieval_result.get('entities', {})
    if entities.get('medications') or entities.get('comorbidities'):
        sections.append("PATIENT CONTEXT (Extracted):")
        if entities.get('medications'):
            sections.append(f"  Active Medications: {', '.join(entities['medications'])}")
        if entities.get('comorbidities'):
            sections.append(f"  Comorbidities: {', '.join(entities['comorbidities'])}")
        if entities.get('lab_values'):
            labs = [f"{k}: {v}" for k, v in entities['lab_values'].items()]
            sections.append(f"  Lab Values: {', '.join(labs)}")
        sections.append("")

    # Add retrieval results
    sections.append("RETRIEVED CLINICAL INFORMATION:")
    sections.append("-" * 40)

    results = retrieval_result.get('results', [])
    current_length = sum(len(s) for s in sections)

    for i, r in enumerate(results, 1):
        result_text = []
        result_text.append(f"\n[{i}] Source: {r.get('source', 'Unknown')}")
        if r.get('section'):
            result_text.append(f"    Section: {r['section']}")
        if r.get('drug_names'):
            result_text.append(f"    Drugs: {', '.join(r['drug_names'])}")
        if r.get('is_safety_critical'):
            result_text.append("    **SAFETY CRITICAL**")
        result_text.append(f"    Content: {r.get('content', '')}")

        result_str = "\n".join(result_text)

        if current_length + len(result_str) > max_length:
            sections.append("\n[Additional results truncated for length]")
            break

        sections.append(result_str)
        current_length += len(result_str)

    return "\n".join(sections)
