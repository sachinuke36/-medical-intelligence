"""
Drug name normalization using RxNorm concepts.
"""

import re
from typing import List, Optional, Dict, Set
from dataclasses import dataclass

import httpx

from config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class NormalizedDrug:
    """Normalized drug information."""

    original_name: str
    normalized_name: str
    rxnorm_id: Optional[str] = None
    drug_class: Optional[str] = None
    synonyms: List[str] = None

    def __post_init__(self):
        if self.synonyms is None:
            self.synonyms = []


class DrugNameNormalizer:
    """
    Drug name normalizer using RxNorm API.

    Normalizes drug names to standard forms and retrieves
    RxNorm concept IDs (RxCUIs).
    """

    RXNORM_API_URL = "https://rxnav.nlm.nih.gov/REST"

    # Common drug name patterns to clean
    CLEANUP_PATTERNS = [
        (r"\s*\([^)]*\)\s*", " "),  # Remove parenthetical info
        (r"\s*\[[^\]]*\]\s*", " "),  # Remove bracketed info
        (r"\s+\d+\s*mg\b", ""),  # Remove dosage
        (r"\s+\d+\s*ml\b", ""),
        (r"\s+\d+\s*%\b", ""),
        (r"\s+tablets?\b", "", re.IGNORECASE),
        (r"\s+capsules?\b", "", re.IGNORECASE),
        (r"\s+injection\b", "", re.IGNORECASE),
        (r"\s+solution\b", "", re.IGNORECASE),
        (r"\s+oral\b", "", re.IGNORECASE),
        (r"\s+extended.release\b", "", re.IGNORECASE),
        (r"\s{2,}", " "),  # Multiple spaces
    ]

    def __init__(
        self,
        use_api: bool = True,
        cache_enabled: bool = True,
    ):
        """
        Initialize drug normalizer.

        Args:
            use_api: Whether to use RxNorm API for normalization
            cache_enabled: Cache normalization results
        """
        self.use_api = use_api
        self.cache_enabled = cache_enabled
        self._cache: Dict[str, NormalizedDrug] = {}

    def normalize(self, drug_name: str) -> NormalizedDrug:
        """
        Normalize a drug name.

        Args:
            drug_name: Original drug name

        Returns:
            NormalizedDrug with normalized info
        """
        # Check cache
        cache_key = drug_name.lower().strip()
        if self.cache_enabled and cache_key in self._cache:
            return self._cache[cache_key]

        # Basic cleanup
        cleaned_name = self._clean_drug_name(drug_name)

        # Create result
        result = NormalizedDrug(
            original_name=drug_name,
            normalized_name=cleaned_name,
        )

        # Try API normalization if enabled
        if self.use_api:
            try:
                api_result = self._normalize_via_api(cleaned_name)
                if api_result:
                    result = api_result
                    result.original_name = drug_name
            except Exception as e:
                logger.warning(
                    "RxNorm API normalization failed",
                    drug_name=drug_name,
                    error=str(e),
                )

        # Cache result
        if self.cache_enabled:
            self._cache[cache_key] = result

        return result

    def normalize_batch(self, drug_names: List[str]) -> List[NormalizedDrug]:
        """Normalize multiple drug names."""
        return [self.normalize(name) for name in drug_names]

    def _clean_drug_name(self, name: str) -> str:
        """Clean drug name using regex patterns."""
        cleaned = name.strip()

        for pattern in self.CLEANUP_PATTERNS:
            if len(pattern) == 2:
                regex, replacement = pattern
                flags = 0
            else:
                regex, replacement, flags = pattern

            cleaned = re.sub(regex, replacement, cleaned, flags=flags)

        return cleaned.strip().lower()

    def _normalize_via_api(self, drug_name: str) -> Optional[NormalizedDrug]:
        """Normalize using RxNorm API (synchronous for simplicity)."""
        try:
            # Try approximate match first
            url = f"{self.RXNORM_API_URL}/approximateTerm.json"
            params = {"term": drug_name, "maxEntries": 1}

            with httpx.Client(timeout=10.0) as client:
                response = client.get(url, params=params)
                response.raise_for_status()
                data = response.json()

            candidates = data.get("approximateGroup", {}).get("candidate", [])

            if candidates:
                best_match = candidates[0]
                rxcui = best_match.get("rxcui")
                name = best_match.get("name", drug_name)

                # Get additional info
                synonyms = self._get_synonyms(rxcui) if rxcui else []

                return NormalizedDrug(
                    original_name=drug_name,
                    normalized_name=name.lower(),
                    rxnorm_id=rxcui,
                    synonyms=synonyms,
                )

        except Exception as e:
            logger.debug("RxNorm lookup failed", drug_name=drug_name, error=str(e))

        return None

    def _get_synonyms(self, rxcui: str) -> List[str]:
        """Get drug synonyms from RxNorm."""
        try:
            url = f"{self.RXNORM_API_URL}/rxcui/{rxcui}/allrelated.json"

            with httpx.Client(timeout=10.0) as client:
                response = client.get(url)
                response.raise_for_status()
                data = response.json()

            synonyms = set()
            concept_groups = data.get("allRelatedGroup", {}).get("conceptGroup", [])

            for group in concept_groups:
                concepts = group.get("conceptProperties", [])
                for concept in concepts:
                    name = concept.get("name")
                    if name:
                        synonyms.add(name.lower())

            return list(synonyms)

        except Exception:
            return []

    def find_interactions(self, rxcui: str) -> List[Dict]:
        """
        Find drug interactions for an RxCUI.

        Args:
            rxcui: RxNorm concept ID

        Returns:
            List of interaction dictionaries
        """
        try:
            url = f"{self.RXNORM_API_URL}/interaction/interaction.json"
            params = {"rxcui": rxcui}

            with httpx.Client(timeout=10.0) as client:
                response = client.get(url, params=params)
                response.raise_for_status()
                data = response.json()

            interactions = []
            interaction_groups = data.get("interactionTypeGroup", [])

            for group in interaction_groups:
                interaction_types = group.get("interactionType", [])
                for int_type in interaction_types:
                    interaction_pairs = int_type.get("interactionPair", [])
                    for pair in interaction_pairs:
                        interactions.append({
                            "description": pair.get("description"),
                            "severity": pair.get("severity"),
                            "drugs": [
                                concept.get("minConceptItem", {}).get("name")
                                for concept in pair.get("interactionConcept", [])
                            ],
                        })

            return interactions

        except Exception as e:
            logger.warning("Failed to fetch interactions", rxcui=rxcui, error=str(e))
            return []


class DrugNameMatcher:
    """
    Fast drug name matching using string similarity.

    Useful for matching user queries to known drug names
    without API calls.
    """

    def __init__(self, known_drugs: Optional[Set[str]] = None):
        """
        Initialize matcher with known drug names.

        Args:
            known_drugs: Set of known drug names (lowercase)
        """
        self.known_drugs = known_drugs or set()

    def add_drug(self, drug_name: str) -> None:
        """Add a drug name to the known set."""
        self.known_drugs.add(drug_name.lower().strip())

    def add_drugs(self, drug_names: List[str]) -> None:
        """Add multiple drug names."""
        for name in drug_names:
            self.add_drug(name)

    def find_match(
        self,
        query: str,
        threshold: float = 0.8,
    ) -> Optional[str]:
        """
        Find best matching drug name.

        Args:
            query: Drug name to match
            threshold: Minimum similarity threshold

        Returns:
            Best matching drug name or None
        """
        query_lower = query.lower().strip()

        # Exact match
        if query_lower in self.known_drugs:
            return query_lower

        # Fuzzy match
        best_match = None
        best_score = 0.0

        for drug in self.known_drugs:
            score = self._similarity(query_lower, drug)
            if score > best_score and score >= threshold:
                best_score = score
                best_match = drug

        return best_match

    def find_all_matches(
        self,
        query: str,
        threshold: float = 0.6,
        max_results: int = 5,
    ) -> List[tuple]:
        """
        Find all matching drug names above threshold.

        Returns:
            List of (drug_name, score) tuples
        """
        query_lower = query.lower().strip()
        matches = []

        for drug in self.known_drugs:
            score = self._similarity(query_lower, drug)
            if score >= threshold:
                matches.append((drug, score))

        # Sort by score descending
        matches.sort(key=lambda x: x[1], reverse=True)
        return matches[:max_results]

    def _similarity(self, s1: str, s2: str) -> float:
        """Calculate string similarity using Levenshtein ratio."""
        if s1 == s2:
            return 1.0

        len1, len2 = len(s1), len(s2)
        if len1 == 0 or len2 == 0:
            return 0.0

        # Simple Levenshtein distance
        matrix = [[0] * (len2 + 1) for _ in range(len1 + 1)]

        for i in range(len1 + 1):
            matrix[i][0] = i
        for j in range(len2 + 1):
            matrix[0][j] = j

        for i in range(1, len1 + 1):
            for j in range(1, len2 + 1):
                cost = 0 if s1[i - 1] == s2[j - 1] else 1
                matrix[i][j] = min(
                    matrix[i - 1][j] + 1,
                    matrix[i][j - 1] + 1,
                    matrix[i - 1][j - 1] + cost,
                )

        distance = matrix[len1][len2]
        max_len = max(len1, len2)
        return 1.0 - (distance / max_len)
