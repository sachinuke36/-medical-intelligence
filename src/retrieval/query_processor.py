"""
Query processing for medical information retrieval.
"""

import re
from typing import List, Optional, Dict, Set, Tuple
from dataclasses import dataclass

from config.logging_config import get_logger
from src.retrieval.base import RetrievalQuery

logger = get_logger(__name__)


@dataclass
class ProcessedQuery:
    """Result of query processing."""

    original: str
    processed: str
    drug_names: List[str]
    medical_terms: List[str]
    intent: str
    expanded_terms: List[str]
    filters: Dict[str, List[str]]


class QueryProcessor:
    """
    Query processor for medical information retrieval.

    Features:
    - Drug name extraction
    - Medical term identification
    - Query intent classification
    - Query expansion with synonyms
    - Filter extraction
    """

    # Common drug name patterns
    DRUG_INDICATORS = [
        r"\b(take|taking|taking|use|using|prescribed|prescription)\s+(\w+)",
        r"\b(\w+)\s+(tablet|capsule|pill|medication|medicine|drug)s?\b",
        r"\b(metformin|aspirin|ibuprofen|acetaminophen|warfarin|lisinopril|"
        r"atorvastatin|omeprazole|amlodipine|simvastatin|losartan|gabapentin|"
        r"hydrochlorothiazide|furosemide|prednisone|amoxicillin)\b",
    ]

    # Medical intent patterns
    INTENT_PATTERNS = {
        "drug_interaction": [
            r"interact(ion)?s?\b",
            r"combin(e|ing|ation)\b",
            r"(take|use)\s+\w+\s+(with|and)\s+\w+",
            r"together\s+with",
            r"mix(ing)?\b",
        ],
        "adverse_effects": [
            r"side\s+effect",
            r"adverse\s+(effect|reaction|event)",
            r"risk",
            r"danger",
            r"harm",
            r"safe(ty)?",
        ],
        "dosing": [
            r"dose|dosage|dosing",
            r"how\s+much",
            r"how\s+often",
            r"frequency",
            r"mg|milligram",
            r"maximum|minimum",
        ],
        "contraindications": [
            r"contraindic",
            r"should\s+not\s+(take|use)",
            r"avoid",
            r"don\'?t\s+(take|use)",
            r"not\s+recommended",
        ],
        "indication": [
            r"what\s+(is|does)\s+\w+\s+(for|treat|used)",
            r"treat(ment|s|ing)?",
            r"prescribe",
            r"condition",
            r"indication",
        ],
        "mechanism": [
            r"how\s+does\s+\w+\s+work",
            r"mechanism",
            r"mode\s+of\s+action",
            r"pharmacolog",
        ],
    }

    # Medical term synonyms for query expansion
    MEDICAL_SYNONYMS = {
        "heart attack": ["myocardial infarction", "MI", "cardiac arrest"],
        "high blood pressure": ["hypertension", "elevated blood pressure"],
        "diabetes": ["diabetes mellitus", "DM", "hyperglycemia"],
        "stroke": ["cerebrovascular accident", "CVA", "brain attack"],
        "kidney": ["renal", "nephro"],
        "liver": ["hepatic", "hepato"],
        "pain": ["analgesic", "analgesia"],
        "fever": ["pyrexia", "febrile", "antipyretic"],
        "infection": ["infectious", "antimicrobial", "antibiotic"],
        "inflammation": ["inflammatory", "anti-inflammatory"],
        "blood thinner": ["anticoagulant", "antiplatelet"],
        "blood clot": ["thrombosis", "embolism", "coagulation"],
        "nausea": ["antiemetic", "vomiting"],
        "allergy": ["allergic", "hypersensitivity", "anaphylaxis"],
        "pregnant": ["pregnancy", "prenatal", "fetal"],
        "elderly": ["geriatric", "older adults"],
        "children": ["pediatric", "paediatric", "juvenile"],
    }

    # Section keywords for filter extraction
    SECTION_KEYWORDS = {
        "dosage": ["dosage", "administration", "dosing", "dose"],
        "warnings": ["warning", "precaution", "caution", "risk"],
        "interactions": ["interaction", "drug-drug", "combine"],
        "contraindications": ["contraindication", "avoid", "do not"],
        "adverse_reactions": ["side effect", "adverse", "reaction"],
    }

    def __init__(
        self,
        enable_expansion: bool = True,
        max_expansions: int = 3,
        known_drugs: Optional[Set[str]] = None,
    ):
        """
        Initialize query processor.

        Args:
            enable_expansion: Enable query expansion
            max_expansions: Maximum expansion terms to add
            known_drugs: Set of known drug names for matching
        """
        self.enable_expansion = enable_expansion
        self.max_expansions = max_expansions
        self.known_drugs = known_drugs or set()

        # Compile patterns
        self._drug_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.DRUG_INDICATORS
        ]
        self._intent_patterns = {
            intent: [re.compile(p, re.IGNORECASE) for p in patterns]
            for intent, patterns in self.INTENT_PATTERNS.items()
        }

    def process(self, query: str) -> ProcessedQuery:
        """
        Process a query for retrieval.

        Args:
            query: Original query text

        Returns:
            ProcessedQuery with extracted information
        """
        # Normalize query
        processed = self._normalize(query)

        # Extract drug names
        drug_names = self._extract_drug_names(processed)

        # Extract medical terms
        medical_terms = self._extract_medical_terms(processed)

        # Classify intent
        intent = self._classify_intent(processed)

        # Expand query
        expanded_terms = []
        if self.enable_expansion:
            expanded_terms = self._expand_query(processed, medical_terms)

        # Extract filters
        filters = self._extract_filters(processed, intent)

        return ProcessedQuery(
            original=query,
            processed=processed,
            drug_names=drug_names,
            medical_terms=medical_terms,
            intent=intent,
            expanded_terms=expanded_terms,
            filters=filters,
        )

    def to_retrieval_query(
        self,
        query: str,
        top_k: int = 10,
        apply_filters: bool = True,
    ) -> RetrievalQuery:
        """
        Process query and convert to RetrievalQuery.

        Args:
            query: Original query text
            top_k: Number of results
            apply_filters: Whether to apply extracted filters

        Returns:
            RetrievalQuery ready for retrieval
        """
        processed = self.process(query)

        # Build processed text with expansions
        search_text = processed.processed
        if processed.expanded_terms:
            # Add expansion terms to query
            expansion_text = " ".join(processed.expanded_terms[:self.max_expansions])
            search_text = f"{search_text} {expansion_text}"

        # Extract filters
        drug_filter = processed.drug_names if apply_filters else None
        category_filter = processed.filters.get("categories") if apply_filters else None
        section_filter = processed.filters.get("sections") if apply_filters else None

        return RetrievalQuery(
            text=processed.original,
            processed_text=search_text,
            top_k=top_k,
            expanded_terms=processed.expanded_terms,
            drug_names=drug_filter,
            categories=category_filter,
            section_names=section_filter,
        )

    def _normalize(self, query: str) -> str:
        """Normalize query text."""
        # Lowercase
        query = query.lower()

        # Remove extra whitespace
        query = re.sub(r"\s+", " ", query).strip()

        # Keep hyphens in drug names, remove other punctuation
        query = re.sub(r"[^\w\s\-\?]", "", query)

        return query

    # Common words that should NOT be extracted as drug names
    NON_DRUG_WORDS = {
        "take", "taking", "use", "using", "prescribed", "prescription",
        "some", "any", "the", "a", "an", "this", "that", "these", "those",
        "my", "your", "his", "her", "its", "our", "their",
        "medicine", "medicines", "medication", "medications", "drug", "drugs",
        "tablet", "tablets", "capsule", "capsules", "pill", "pills",
        "suggest", "recommend", "help", "need", "want", "should", "could", "would",
        "what", "which", "how", "why", "when", "where", "who",
        "good", "best", "better", "effective", "safe", "unsafe",
        "disease", "condition", "symptom", "symptoms", "treatment", "treatments",
        "effect", "effects", "side", "cause", "causes",
        "month", "months", "week", "weeks", "day", "days", "year", "years",
        "still", "already", "just", "only", "also", "but", "and", "or",
        "no", "not", "none", "nothing", "do", "does", "did", "done",
        "started", "start", "stop", "stopped", "took", "taken",
        "upset", "upsets", "stomach", "stomach",
    }

    def _extract_drug_names(self, query: str) -> List[str]:
        """Extract drug names from query."""
        drugs = set()

        # Pattern matching
        for pattern in self._drug_patterns:
            matches = pattern.findall(query)
            for match in matches:
                if isinstance(match, tuple):
                    # Extract the drug name part
                    for part in match:
                        part_lower = part.lower()
                        if part_lower not in self.NON_DRUG_WORDS and len(part_lower) > 2:
                            drugs.add(part_lower)
                else:
                    match_lower = match.lower()
                    if match_lower not in self.NON_DRUG_WORDS and len(match_lower) > 2:
                        drugs.add(match_lower)

        # Match against known drugs
        words = query.split()
        for word in words:
            word_lower = word.lower()
            if word_lower in self.known_drugs and word_lower not in self.NON_DRUG_WORDS:
                drugs.add(word_lower)

        return list(drugs)

    def _extract_medical_terms(self, query: str) -> List[str]:
        """Extract medical terms from query."""
        terms = []

        # Check for synonym keys (conditions, symptoms)
        for term, synonyms in self.MEDICAL_SYNONYMS.items():
            if term in query:
                terms.append(term)
            for syn in synonyms:
                if syn.lower() in query:
                    terms.append(term)
                    break

        return list(set(terms))

    def _classify_intent(self, query: str) -> str:
        """Classify query intent."""
        intent_scores = {}

        for intent, patterns in self._intent_patterns.items():
            score = 0
            for pattern in patterns:
                if pattern.search(query):
                    score += 1
            if score > 0:
                intent_scores[intent] = score

        if not intent_scores:
            return "general"

        # Return highest scoring intent
        return max(intent_scores, key=intent_scores.get)

    def _expand_query(
        self,
        query: str,
        medical_terms: List[str],
    ) -> List[str]:
        """Expand query with synonyms."""
        expansions = []

        # Add synonyms for detected medical terms
        for term in medical_terms:
            if term in self.MEDICAL_SYNONYMS:
                for syn in self.MEDICAL_SYNONYMS[term]:
                    if syn.lower() not in query:
                        expansions.append(syn)

        # Check for synonym keys in query
        for term, synonyms in self.MEDICAL_SYNONYMS.items():
            if term in query:
                for syn in synonyms:
                    if syn.lower() not in query and syn not in expansions:
                        expansions.append(syn)
                        if len(expansions) >= self.max_expansions * 2:
                            break

        return expansions[:self.max_expansions * 2]

    def _extract_filters(
        self,
        query: str,
        intent: str,
    ) -> Dict[str, List[str]]:
        """Extract filter suggestions based on query."""
        filters = {}

        # Map intent to categories
        intent_to_category = {
            "drug_interaction": ["interactions"],
            "adverse_effects": ["adverse_effects", "safety"],
            "dosing": ["dosing", "administration"],
            "contraindications": ["contraindications", "safety"],
            "indication": ["indications"],
            "mechanism": ["pharmacodynamics", "pharmacokinetics"],
        }

        if intent in intent_to_category:
            filters["categories"] = intent_to_category[intent]

        # Extract section hints
        sections = []
        for section, keywords in self.SECTION_KEYWORDS.items():
            if any(kw in query for kw in keywords):
                sections.append(section)

        if sections:
            filters["sections"] = sections

        return filters

    def add_known_drug(self, drug_name: str) -> None:
        """Add a drug name to the known drugs set."""
        self.known_drugs.add(drug_name.lower())

    def add_known_drugs(self, drug_names: List[str]) -> None:
        """Add multiple drug names."""
        for name in drug_names:
            self.add_known_drug(name)
