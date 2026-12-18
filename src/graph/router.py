"""
Intent-based router for directing queries to appropriate agents.
"""

from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass
import re

from config.logging_config import get_logger
from src.llm.base import BaseLLM, Message
from src.graph.state import RouteDecision
from src.retrieval.query_processor import QueryProcessor

logger = get_logger(__name__)


@dataclass
class RouterConfig:
    """Configuration for the router."""

    use_llm_routing: bool = True  # Use LLM for complex routing decisions
    confidence_threshold: float = 0.7  # Minimum confidence for rule-based routing
    enable_multi_agent: bool = True  # Allow routing to multiple agents


class IntentRouter:
    """
    Routes queries to appropriate specialized agents.

    Uses a combination of:
    1. Rule-based pattern matching for clear intents
    2. LLM-based classification for ambiguous queries
    3. Query processor for entity extraction

    Routing decisions:
    - MEDICAL_LITERATURE: General drug info, indications, mechanism
    - DRUG_SAFETY: Interactions, adverse effects, contraindications
    - CLINICAL_DECISION: Dosing, treatment recommendations, comparisons
    - CHAT: General conversation, greetings
    - MULTI_AGENT: Complex queries requiring multiple agents
    """

    # Pattern-based routing rules
    SAFETY_PATTERNS = [
        r"interact(ion)?s?\b",
        r"adverse\s+(effect|reaction|event)",
        r"side\s+effect",
        r"contraindic",
        r"safe(ty)?\s+(with|for|in)",
        r"can\s+i\s+take.*with",
        r"combine|combining|combination",
        r"risk|danger|harm",
        r"warning|caution|precaution",
        r"allerg(y|ic)",
        r"black\s*box",
        r"pregnancy|pregnant|breastfeed",
    ]

    CLINICAL_PATTERNS = [
        r"dose|dosage|dosing",
        r"how\s+(much|often|long)",
        r"recommend(ation)?",
        r"first[- ]line|second[- ]line",
        r"treatment\s+(for|of|option)",
        r"therap(y|eutic|ies)",
        r"guideline",
        r"compare|comparison|versus|vs\.?",
        r"alternative|substitute",
        r"monitor(ing)?",
        r"switch(ing)?\s+(to|from)",
        r"efficacy|effective",
    ]

    LITERATURE_PATTERNS = [
        r"what\s+is",
        r"how\s+does.*work",
        r"mechanism",
        r"pharmacolog",
        r"indicat(ion|ed)",
        r"used\s+(for|to)",
        r"prescri(be|bed)",
        r"class\s+of",
        r"half[- ]life",
        r"metabolism|metabolize",
        r"excret(ion|ed)",
        r"absorption",
    ]

    CHAT_PATTERNS = [
        r"^(hi|hello|hey|good\s+(morning|afternoon|evening))",
        r"^thank",
        r"^(bye|goodbye)",
        r"^help\s*$",
        r"^what\s+can\s+you\s+do",
        r"^who\s+are\s+you",
    ]

    def __init__(
        self,
        llm: Optional[BaseLLM] = None,
        query_processor: Optional[QueryProcessor] = None,
        config: Optional[RouterConfig] = None,
    ):
        """
        Initialize the router.

        Args:
            llm: LLM for complex routing decisions
            query_processor: Query processor for entity extraction
            config: Router configuration
        """
        self.llm = llm
        self.query_processor = query_processor or QueryProcessor()
        self.config = config or RouterConfig()

        # Compile patterns
        self._safety_patterns = [re.compile(p, re.IGNORECASE) for p in self.SAFETY_PATTERNS]
        self._clinical_patterns = [re.compile(p, re.IGNORECASE) for p in self.CLINICAL_PATTERNS]
        self._literature_patterns = [re.compile(p, re.IGNORECASE) for p in self.LITERATURE_PATTERNS]
        self._chat_patterns = [re.compile(p, re.IGNORECASE) for p in self.CHAT_PATTERNS]

        logger.info("Initialized IntentRouter")

    async def route(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[RouteDecision, List[str], float]:
        """
        Route a query to the appropriate agent(s).

        Args:
            query: User query
            context: Optional context (previous conversation, etc.)

        Returns:
            Tuple of (primary_route, drug_names, confidence)
        """
        # Process query
        processed = self.query_processor.process(query)
        drug_names = processed.drug_names

        # Try rule-based routing first
        rule_route, rule_confidence = self._rule_based_route(query, processed.intent)

        if rule_confidence >= self.config.confidence_threshold:
            logger.debug(
                "Rule-based routing",
                route=rule_route.value,
                confidence=rule_confidence,
            )
            return rule_route, drug_names, rule_confidence

        # Use LLM for complex routing if available
        if self.config.use_llm_routing and self.llm:
            llm_route, llm_confidence = await self._llm_route(query, drug_names)
            logger.debug(
                "LLM-based routing",
                route=llm_route.value,
                confidence=llm_confidence,
            )
            return llm_route, drug_names, llm_confidence

        # Default to rule-based decision
        return rule_route, drug_names, rule_confidence

    async def route_multi(
        self,
        query: str,
    ) -> Tuple[List[RouteDecision], List[str]]:
        """
        Determine if query needs multiple agents.

        Args:
            query: User query

        Returns:
            Tuple of (list of routes needed, drug_names)
        """
        processed = self.query_processor.process(query)
        drug_names = processed.drug_names

        routes_needed = []

        # Check for multi-faceted queries
        query_lower = query.lower()

        # Safety + Clinical (e.g., "dosing and interactions")
        has_safety = any(p.search(query) for p in self._safety_patterns)
        has_clinical = any(p.search(query) for p in self._clinical_patterns)
        has_literature = any(p.search(query) for p in self._literature_patterns)

        if has_safety:
            routes_needed.append(RouteDecision.DRUG_SAFETY)
        if has_clinical:
            routes_needed.append(RouteDecision.CLINICAL_DECISION)
        if has_literature and not (has_safety or has_clinical):
            routes_needed.append(RouteDecision.MEDICAL_LITERATURE)

        # Default to literature if no specific pattern
        if not routes_needed:
            routes_needed.append(RouteDecision.MEDICAL_LITERATURE)

        return routes_needed, drug_names

    def _rule_based_route(
        self,
        query: str,
        processor_intent: str,
    ) -> Tuple[RouteDecision, float]:
        """
        Rule-based routing using pattern matching.

        Args:
            query: User query
            processor_intent: Intent from query processor

        Returns:
            Tuple of (route, confidence)
        """
        # Check for chat patterns first
        if any(p.search(query) for p in self._chat_patterns):
            return RouteDecision.CHAT, 0.95

        # Count pattern matches for each category
        safety_score = sum(1 for p in self._safety_patterns if p.search(query))
        clinical_score = sum(1 for p in self._clinical_patterns if p.search(query))
        literature_score = sum(1 for p in self._literature_patterns if p.search(query))

        # Map processor intent to route
        intent_map = {
            "drug_interaction": (RouteDecision.DRUG_SAFETY, 0.85),
            "adverse_effects": (RouteDecision.DRUG_SAFETY, 0.85),
            "contraindications": (RouteDecision.DRUG_SAFETY, 0.85),
            "dosing": (RouteDecision.CLINICAL_DECISION, 0.85),
            "indication": (RouteDecision.MEDICAL_LITERATURE, 0.80),
            "mechanism": (RouteDecision.MEDICAL_LITERATURE, 0.80),
        }

        # Use processor intent if confident
        if processor_intent in intent_map:
            return intent_map[processor_intent]

        # Use pattern scores
        total_score = safety_score + clinical_score + literature_score

        if total_score == 0:
            return RouteDecision.MEDICAL_LITERATURE, 0.5

        # Normalize and determine route
        if safety_score > clinical_score and safety_score > literature_score:
            confidence = min(0.6 + (safety_score * 0.1), 0.9)
            return RouteDecision.DRUG_SAFETY, confidence

        if clinical_score > literature_score:
            confidence = min(0.6 + (clinical_score * 0.1), 0.9)
            return RouteDecision.CLINICAL_DECISION, confidence

        confidence = min(0.6 + (literature_score * 0.1), 0.9)
        return RouteDecision.MEDICAL_LITERATURE, confidence

    async def _llm_route(
        self,
        query: str,
        drug_names: List[str],
    ) -> Tuple[RouteDecision, float]:
        """
        Use LLM to route complex queries.

        Args:
            query: User query
            drug_names: Extracted drug names

        Returns:
            Tuple of (route, confidence)
        """
        prompt = f"""Classify the following medical query into one of these categories:

CATEGORIES:
1. DRUG_SAFETY - Questions about drug interactions, side effects, adverse reactions, contraindications, warnings, safety in special populations
2. CLINICAL_DECISION - Questions about dosing, treatment recommendations, drug comparisons, therapeutic alternatives, monitoring
3. MEDICAL_LITERATURE - General drug information, mechanism of action, indications, pharmacology, drug class information
4. CHAT - Greetings, general questions about the system, non-medical queries

QUERY: {query}
DRUGS MENTIONED: {', '.join(drug_names) if drug_names else 'None detected'}

Respond with ONLY the category name (DRUG_SAFETY, CLINICAL_DECISION, MEDICAL_LITERATURE, or CHAT):"""

        messages = [
            Message.system("You are a medical query classifier. Respond with only the category name."),
            Message.user(prompt),
        ]

        try:
            response = await self.llm.generate(messages, max_tokens=20, temperature=0.1)
            category = response.content.strip().upper()

            route_map = {
                "DRUG_SAFETY": RouteDecision.DRUG_SAFETY,
                "CLINICAL_DECISION": RouteDecision.CLINICAL_DECISION,
                "MEDICAL_LITERATURE": RouteDecision.MEDICAL_LITERATURE,
                "CHAT": RouteDecision.CHAT,
            }

            route = route_map.get(category, RouteDecision.MEDICAL_LITERATURE)
            return route, 0.85

        except Exception as e:
            logger.warning(f"LLM routing failed: {e}")
            return RouteDecision.MEDICAL_LITERATURE, 0.5

    def should_use_multi_agent(
        self,
        query: str,
    ) -> bool:
        """
        Determine if query needs multiple agents.

        Args:
            query: User query

        Returns:
            True if multiple agents should be used
        """
        if not self.config.enable_multi_agent:
            return False

        query_lower = query.lower()

        # Check for explicit multi-faceted queries
        multi_indicators = [
            r"and\s+also",
            r"as\s+well\s+as",
            r"including",
            r"what.*and.*what",
            r"tell\s+me\s+everything",
            r"complete\s+(profile|information|overview)",
        ]

        if any(re.search(p, query_lower) for p in multi_indicators):
            return True

        # Check if multiple pattern categories match
        has_safety = any(p.search(query) for p in self._safety_patterns)
        has_clinical = any(p.search(query) for p in self._clinical_patterns)

        return has_safety and has_clinical
