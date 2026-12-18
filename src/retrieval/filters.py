"""
Metadata filtering utilities for retrieval.
"""

from typing import List, Optional, Dict, Any, Callable
from dataclasses import dataclass
from enum import Enum

from src.retrieval.base import RetrievalResult


class FilterOperator(str, Enum):
    """Filter comparison operators."""

    EQUALS = "eq"
    NOT_EQUALS = "neq"
    IN = "in"
    NOT_IN = "not_in"
    CONTAINS = "contains"
    STARTS_WITH = "starts_with"
    GREATER_THAN = "gt"
    LESS_THAN = "lt"
    GREATER_EQUAL = "gte"
    LESS_EQUAL = "lte"
    EXISTS = "exists"
    NOT_EXISTS = "not_exists"


@dataclass
class MetadataFilter:
    """Single metadata filter condition."""

    field: str
    operator: FilterOperator
    value: Any

    def matches(self, metadata: Dict[str, Any]) -> bool:
        """Check if metadata matches this filter."""
        field_value = metadata.get(self.field)

        if self.operator == FilterOperator.EXISTS:
            return field_value is not None

        if self.operator == FilterOperator.NOT_EXISTS:
            return field_value is None

        if field_value is None:
            return False

        if self.operator == FilterOperator.EQUALS:
            return field_value == self.value

        if self.operator == FilterOperator.NOT_EQUALS:
            return field_value != self.value

        if self.operator == FilterOperator.IN:
            if isinstance(self.value, (list, tuple, set)):
                return field_value in self.value
            return False

        if self.operator == FilterOperator.NOT_IN:
            if isinstance(self.value, (list, tuple, set)):
                return field_value not in self.value
            return True

        if self.operator == FilterOperator.CONTAINS:
            # For array fields
            if isinstance(field_value, (list, tuple, set)):
                return self.value in field_value
            # For string fields
            if isinstance(field_value, str):
                return str(self.value).lower() in field_value.lower()
            return False

        if self.operator == FilterOperator.STARTS_WITH:
            if isinstance(field_value, str):
                return field_value.lower().startswith(str(self.value).lower())
            return False

        if self.operator == FilterOperator.GREATER_THAN:
            return field_value > self.value

        if self.operator == FilterOperator.LESS_THAN:
            return field_value < self.value

        if self.operator == FilterOperator.GREATER_EQUAL:
            return field_value >= self.value

        if self.operator == FilterOperator.LESS_EQUAL:
            return field_value <= self.value

        return False


class FilterGroup:
    """
    Group of filters combined with AND/OR logic.
    """

    def __init__(
        self,
        filters: Optional[List[MetadataFilter]] = None,
        operator: str = "AND",
    ):
        """
        Initialize filter group.

        Args:
            filters: List of filters
            operator: Combination operator ("AND" or "OR")
        """
        self.filters = filters or []
        self.operator = operator.upper()

    def add_filter(
        self,
        field: str,
        operator: FilterOperator,
        value: Any,
    ) -> "FilterGroup":
        """Add a filter to the group."""
        self.filters.append(MetadataFilter(field, operator, value))
        return self

    def matches(self, metadata: Dict[str, Any]) -> bool:
        """Check if metadata matches all/any filters."""
        if not self.filters:
            return True

        if self.operator == "AND":
            return all(f.matches(metadata) for f in self.filters)
        else:  # OR
            return any(f.matches(metadata) for f in self.filters)


class ResultFilter:
    """
    Filter and transform retrieval results.
    """

    def __init__(self):
        """Initialize result filter."""
        self._filters: List[Callable[[RetrievalResult], bool]] = []

    def add_metadata_filter(
        self,
        field: str,
        operator: FilterOperator,
        value: Any,
    ) -> "ResultFilter":
        """Add a metadata filter."""
        mf = MetadataFilter(field, operator, value)
        self._filters.append(lambda r: mf.matches(r.metadata))
        return self

    def add_score_threshold(self, threshold: float) -> "ResultFilter":
        """Add minimum score filter."""
        self._filters.append(lambda r: r.score >= threshold)
        return self

    def add_drug_filter(self, drug_names: List[str]) -> "ResultFilter":
        """Filter by drug names."""
        drug_set = set(d.lower() for d in drug_names)
        self._filters.append(
            lambda r: bool(set(d.lower() for d in r.drug_names).intersection(drug_set))
        )
        return self

    def add_source_filter(self, source_names: List[str]) -> "ResultFilter":
        """Filter by source names."""
        source_set = set(source_names)
        self._filters.append(
            lambda r: r.source_name in source_set if r.source_name else False
        )
        return self

    def add_section_filter(self, section_names: List[str]) -> "ResultFilter":
        """Filter by section names."""
        section_set = set(s.lower() for s in section_names)
        self._filters.append(
            lambda r: any(
                s.lower() in r.section_name.lower()
                for s in section_set
            ) if r.section_name else False
        )
        return self

    def add_custom_filter(
        self,
        filter_fn: Callable[[RetrievalResult], bool],
    ) -> "ResultFilter":
        """Add a custom filter function."""
        self._filters.append(filter_fn)
        return self

    def apply(self, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """Apply all filters to results."""
        filtered = []
        for result in results:
            if all(f(result) for f in self._filters):
                filtered.append(result)
        return filtered


class ResultDeduplicator:
    """
    Remove duplicate results based on content similarity.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.9,
        prefer_higher_score: bool = True,
    ):
        """
        Initialize deduplicator.

        Args:
            similarity_threshold: Jaccard similarity threshold for duplicates
            prefer_higher_score: Keep higher scored duplicate
        """
        self.similarity_threshold = similarity_threshold
        self.prefer_higher_score = prefer_higher_score

    def deduplicate(
        self,
        results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """Remove duplicate results."""
        if not results:
            return []

        # Sort by score if preferring higher
        if self.prefer_higher_score:
            results = sorted(results, key=lambda r: r.score, reverse=True)

        unique = []
        seen_contents = []

        for result in results:
            is_duplicate = False

            for seen in seen_contents:
                similarity = self._jaccard_similarity(result.content, seen)
                if similarity >= self.similarity_threshold:
                    is_duplicate = True
                    break

            if not is_duplicate:
                unique.append(result)
                seen_contents.append(result.content)

        return unique

    def _jaccard_similarity(self, text1: str, text2: str) -> float:
        """Calculate Jaccard similarity between two texts."""
        # Tokenize
        tokens1 = set(text1.lower().split())
        tokens2 = set(text2.lower().split())

        if not tokens1 or not tokens2:
            return 0.0

        intersection = len(tokens1.intersection(tokens2))
        union = len(tokens1.union(tokens2))

        return intersection / union if union > 0 else 0.0


class ResultGrouper:
    """
    Group results by metadata fields.
    """

    @staticmethod
    def group_by_document(
        results: List[RetrievalResult],
    ) -> Dict[str, List[RetrievalResult]]:
        """Group results by document ID."""
        groups: Dict[str, List[RetrievalResult]] = {}
        for result in results:
            doc_id = result.document_id
            if doc_id not in groups:
                groups[doc_id] = []
            groups[doc_id].append(result)
        return groups

    @staticmethod
    def group_by_drug(
        results: List[RetrievalResult],
    ) -> Dict[str, List[RetrievalResult]]:
        """Group results by drug name."""
        groups: Dict[str, List[RetrievalResult]] = {}
        for result in results:
            for drug in result.drug_names:
                drug_lower = drug.lower()
                if drug_lower not in groups:
                    groups[drug_lower] = []
                groups[drug_lower].append(result)
        return groups

    @staticmethod
    def group_by_section(
        results: List[RetrievalResult],
    ) -> Dict[str, List[RetrievalResult]]:
        """Group results by section name."""
        groups: Dict[str, List[RetrievalResult]] = {}
        for result in results:
            section = result.section_name or "Unknown"
            if section not in groups:
                groups[section] = []
            groups[section].append(result)
        return groups

    @staticmethod
    def group_by_source(
        results: List[RetrievalResult],
    ) -> Dict[str, List[RetrievalResult]]:
        """Group results by source."""
        groups: Dict[str, List[RetrievalResult]] = {}
        for result in results:
            source = result.source_name or "Unknown"
            if source not in groups:
                groups[source] = []
            groups[source].append(result)
        return groups
