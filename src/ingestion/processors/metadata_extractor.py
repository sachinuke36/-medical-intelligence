"""
Metadata extraction from medical documents.
"""

import re
from typing import List, Optional, Dict, Any
from datetime import datetime

from config.logging_config import get_logger
from config.constants import DocumentCategory

logger = get_logger(__name__)


class MetadataExtractor:
    """
    Extract metadata from document content.

    Features:
    - Drug name extraction
    - Date extraction
    - Section identification
    - NDC code extraction
    - Dosage information extraction
    """

    # Drug name patterns (simplified - real implementation would use NER)
    DRUG_NAME_PATTERNS = [
        r"(?:brand\s*name|trade\s*name)[:\s]*([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)",
        r"(?:generic\s*name)[:\s]*([a-z][a-zA-Z]+(?:\s+[a-z][a-zA-Z]+)*)",
        r"^#\s*([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)\s*$",  # Markdown header
    ]

    # NDC code pattern (National Drug Code)
    NDC_PATTERN = re.compile(
        r"\b(\d{4,5}-\d{3,4}-\d{1,2}|\d{5}-\d{4}-\d{2}|\d{5}-\d{3}-\d{2})\b"
    )

    # Date patterns
    DATE_PATTERNS = [
        (r"(\d{4}-\d{2}-\d{2})", "%Y-%m-%d"),
        (r"(\d{2}/\d{2}/\d{4})", "%m/%d/%Y"),
        (r"((?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4})", "%B %d, %Y"),
    ]

    # Section header patterns for category detection
    SECTION_CATEGORY_PATTERNS = {
        DocumentCategory.INDICATIONS: [
            r"indication",
            r"use(?:s|d)?\s+for",
        ],
        DocumentCategory.DOSING: [
            r"dosage",
            r"administration",
            r"dose",
            r"how\s+to\s+(?:take|use)",
        ],
        DocumentCategory.CONTRAINDICATIONS: [
            r"contraindication",
            r"do\s+not\s+(?:take|use)",
        ],
        DocumentCategory.WARNINGS: [
            r"warning",
            r"precaution",
            r"caution",
            r"boxed\s+warning",
            r"black\s+box",
        ],
        DocumentCategory.ADVERSE_EFFECTS: [
            r"adverse",
            r"side\s+effect",
            r"reaction",
        ],
        DocumentCategory.INTERACTIONS: [
            r"interaction",
            r"drug.drug",
        ],
        DocumentCategory.PHARMACOKINETICS: [
            r"pharmacokinetic",
            r"absorption",
            r"distribution",
            r"metabolism",
            r"elimination",
            r"half.life",
        ],
        DocumentCategory.PHARMACODYNAMICS: [
            r"pharmacodynamic",
            r"mechanism\s+of\s+action",
            r"mode\s+of\s+action",
        ],
    }

    def __init__(self):
        """Initialize metadata extractor."""
        # Compile patterns
        self._category_patterns = {}
        for category, patterns in self.SECTION_CATEGORY_PATTERNS.items():
            self._category_patterns[category] = [
                re.compile(p, re.IGNORECASE) for p in patterns
            ]

    def extract_all(self, content: str) -> Dict[str, Any]:
        """
        Extract all metadata from document content.

        Args:
            content: Document text content

        Returns:
            Dictionary of extracted metadata
        """
        return {
            "drug_names": self.extract_drug_names(content),
            "ndc_codes": self.extract_ndc_codes(content),
            "dates": self.extract_dates(content),
            "categories": self.detect_categories(content),
            "sections": self.extract_section_headers(content),
        }

    def extract_drug_names(self, content: str) -> List[str]:
        """Extract drug names from content."""
        drug_names = set()

        for pattern in self.DRUG_NAME_PATTERNS:
            matches = re.findall(pattern, content, re.MULTILINE | re.IGNORECASE)
            for match in matches:
                name = match.strip()
                if len(name) > 2 and not name.isupper():
                    drug_names.add(name.lower())

        return list(drug_names)

    def extract_ndc_codes(self, content: str) -> List[str]:
        """Extract NDC codes from content."""
        matches = self.NDC_PATTERN.findall(content)
        return list(set(matches))

    def extract_dates(self, content: str) -> List[datetime]:
        """Extract dates from content."""
        dates = []

        for pattern, date_format in self.DATE_PATTERNS:
            matches = re.findall(pattern, content)
            for match in matches:
                try:
                    # Handle variations in format
                    date_str = match.replace(",", "")
                    dt = datetime.strptime(date_str, date_format.replace(",", ""))
                    dates.append(dt)
                except ValueError:
                    continue

        return dates

    def detect_categories(self, content: str) -> List[DocumentCategory]:
        """Detect document categories from content."""
        categories = set()

        content_lower = content.lower()

        for category, patterns in self._category_patterns.items():
            for pattern in patterns:
                if pattern.search(content_lower):
                    categories.add(category)
                    break

        return list(categories)

    def extract_section_headers(self, content: str) -> List[str]:
        """Extract section headers from content."""
        headers = []

        # Markdown headers
        md_headers = re.findall(r"^#{1,6}\s+(.+?)$", content, re.MULTILINE)
        headers.extend(md_headers)

        # Numbered sections
        numbered = re.findall(r"^\d+\.[\d.]*\s+([A-Z][A-Za-z\s]+)$", content, re.MULTILINE)
        headers.extend(numbered)

        # All caps headers
        caps = re.findall(r"^([A-Z][A-Z\s&]{3,})(?:\s*:)?$", content, re.MULTILINE)
        headers.extend(caps)

        return list(set(h.strip() for h in headers if h.strip()))

    def extract_dosage_info(self, content: str) -> List[Dict[str, str]]:
        """Extract dosage information from content."""
        dosages = []

        # Common dosage patterns
        patterns = [
            r"(\d+(?:\.\d+)?)\s*(mg|g|mcg|ml|mL|units?)\s*(?:once|twice|three\s+times|daily|every|per)",
            r"(\d+(?:\.\d+)?)\s*(?:to|-)\s*(\d+(?:\.\d+)?)\s*(mg|g|mcg|ml|mL|units?)",
        ]

        for pattern in patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            for match in matches:
                if len(match) == 3:
                    # Range pattern
                    dosages.append({
                        "min": match[0],
                        "max": match[1],
                        "unit": match[2].lower(),
                    })
                else:
                    dosages.append({
                        "value": match[0],
                        "unit": match[1].lower(),
                    })

        return dosages

    def detect_severity_indicators(self, content: str) -> Dict[str, bool]:
        """Detect severity indicators in content."""
        content_lower = content.lower()

        return {
            "has_black_box_warning": any(
                phrase in content_lower
                for phrase in ["black box", "boxed warning", "black-box"]
            ),
            "has_contraindications": "contraindication" in content_lower,
            "has_serious_warnings": any(
                phrase in content_lower
                for phrase in [
                    "life-threatening",
                    "fatal",
                    "death",
                    "serious",
                    "severe",
                ]
            ),
            "has_pregnancy_warning": any(
                phrase in content_lower
                for phrase in ["pregnancy", "pregnant", "fetal", "teratogenic"]
            ),
            "has_pediatric_warning": any(
                phrase in content_lower
                for phrase in ["pediatric", "children", "infant"]
            ),
        }


class MedicalEntityExtractor:
    """
    Extract medical entities from text.

    Uses pattern matching for common medical entities.
    For production, consider using a proper medical NER model.
    """

    # Common medical entity patterns
    PATTERNS = {
        "condition": [
            r"\b(diabetes|hypertension|cancer|infection|disease|disorder|syndrome)\b",
            r"\b([a-z]+itis|[a-z]+osis|[a-z]+emia|[a-z]+pathy)\b",
        ],
        "symptom": [
            r"\b(pain|fever|nausea|vomiting|headache|fatigue|weakness)\b",
            r"\b(dizziness|rash|swelling|bleeding|cough)\b",
        ],
        "body_part": [
            r"\b(heart|liver|kidney|lung|brain|stomach|skin|blood)\b",
            r"\b(cardiovascular|hepatic|renal|pulmonary|gastrointestinal)\b",
        ],
        "measurement": [
            r"\b(\d+(?:\.\d+)?)\s*(mg/dL|mmol/L|%|bpm|mmHg)\b",
        ],
    }

    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract medical entities from text.

        Args:
            text: Input text

        Returns:
            Dictionary mapping entity type to list of entities
        """
        entities = {}

        for entity_type, patterns in self.PATTERNS.items():
            matches = set()
            for pattern in patterns:
                found = re.findall(pattern, text, re.IGNORECASE)
                for match in found:
                    if isinstance(match, tuple):
                        matches.add(" ".join(match).lower())
                    else:
                        matches.add(match.lower())
            entities[entity_type] = list(matches)

        return entities
