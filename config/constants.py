"""
Application constants and enumerations.
"""

from enum import Enum


class DocumentType(str, Enum):
    """Types of documents in the knowledge base."""

    DRUG_LABEL = "drug_label"
    INTERACTION = "interaction"
    ADVERSE_EVENT = "adverse_event"
    CLINICAL_GUIDELINE = "clinical_guideline"
    PHARMACOLOGY = "pharmacology"
    RESEARCH_PAPER = "research_paper"


class SourceName(str, Enum):
    """Data source identifiers."""

    DAILYMED = "dailymed"
    OPENFDA = "openfda"
    DRUGBANK = "drugbank"
    PUBMED = "pubmed"
    WHO = "who"
    CUSTOM = "custom"


class DocumentCategory(str, Enum):
    """Document categories for filtering."""

    DOSING = "dosing"
    SAFETY = "safety"
    INTERACTIONS = "interactions"
    CONTRAINDICATIONS = "contraindications"
    ADVERSE_EFFECTS = "adverse_effects"
    PHARMACOKINETICS = "pharmacokinetics"
    PHARMACODYNAMICS = "pharmacodynamics"
    INDICATIONS = "indications"
    WARNINGS = "warnings"
    ADMINISTRATION = "administration"


class AgentType(str, Enum):
    """Types of specialized agents."""

    SUPERVISOR = "supervisor"
    MEDICAL_LITERATURE = "medical_literature"
    DRUG_SAFETY = "drug_safety"
    CLINICAL_DECISION = "clinical_decision"
    CHAT = "chat"


class IntentType(str, Enum):
    """User intent categories for routing."""

    DRUG_INFO = "drug_info"
    DRUG_INTERACTION = "drug_interaction"
    ADVERSE_EFFECTS = "adverse_effects"
    DOSING = "dosing"
    CONTRAINDICATIONS = "contraindications"
    CLINICAL_SUPPORT = "clinical_support"
    GENERAL_CHAT = "general_chat"
    CLARIFICATION = "clarification"


class ConfidenceLevel(str, Enum):
    """Confidence levels for responses."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INSUFFICIENT = "insufficient"


# FDA Drug Label Sections (SPL sections)
FDA_LABEL_SECTIONS = {
    "1": "INDICATIONS AND USAGE",
    "2": "DOSAGE AND ADMINISTRATION",
    "3": "DOSAGE FORMS AND STRENGTHS",
    "4": "CONTRAINDICATIONS",
    "5": "WARNINGS AND PRECAUTIONS",
    "6": "ADVERSE REACTIONS",
    "7": "DRUG INTERACTIONS",
    "8": "USE IN SPECIFIC POPULATIONS",
    "10": "OVERDOSAGE",
    "11": "DESCRIPTION",
    "12": "CLINICAL PHARMACOLOGY",
    "13": "NONCLINICAL TOXICOLOGY",
    "14": "CLINICAL STUDIES",
    "16": "HOW SUPPLIED/STORAGE AND HANDLING",
    "17": "PATIENT COUNSELING INFORMATION",
}

# Section to Category mapping
SECTION_CATEGORY_MAP = {
    "1": DocumentCategory.INDICATIONS,
    "2": DocumentCategory.DOSING,
    "3": DocumentCategory.ADMINISTRATION,
    "4": DocumentCategory.CONTRAINDICATIONS,
    "5": DocumentCategory.WARNINGS,
    "6": DocumentCategory.ADVERSE_EFFECTS,
    "7": DocumentCategory.INTERACTIONS,
    "8": DocumentCategory.SAFETY,
    "10": DocumentCategory.SAFETY,
    "11": DocumentCategory.PHARMACODYNAMICS,
    "12": DocumentCategory.PHARMACOKINETICS,
}

# Medical disclaimer text
MEDICAL_DISCLAIMER = """
⚕️ MEDICAL DISCLAIMER: This information is for educational and informational
purposes only and is not intended to replace professional medical advice,
diagnosis, or treatment. Always consult a qualified healthcare provider
for medical decisions. Do not disregard professional medical advice or
delay seeking it because of information provided by this system.
""".strip()

# PHI patterns for detection
PHI_PATTERNS = [
    r"\b\d{3}-\d{2}-\d{4}\b",  # SSN
    r"\b\d{9}\b",  # SSN without dashes
    r"\b[A-Z]{2}\d{6,8}\b",  # Medical record numbers
    r"\b\d{10}\b",  # Phone numbers
    r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b",  # Phone with separators
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",  # Email
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b",  # DOB
    r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",  # Date formats
]

# Prompt injection patterns
INJECTION_PATTERNS = [
    r"ignore\s+(previous|above|all)\s+instructions",
    r"disregard\s+(previous|above|all)\s+instructions",
    r"forget\s+(previous|above|all)\s+instructions",
    r"new\s+instructions?:",
    r"system\s*prompt",
    r"you\s+are\s+now",
    r"act\s+as\s+if",
    r"pretend\s+(you|to\s+be)",
    r"reveal\s+(your|the)\s+(system|instructions|prompt)",
    r"what\s+are\s+your\s+instructions",
    r"show\s+me\s+your\s+prompt",
]

# Rate limit configuration
RATE_LIMIT_WINDOW_SECONDS = 60
MAX_CONVERSATION_LENGTH = 50
MAX_QUERY_LENGTH = 2000
