"""
Output validation and content filtering guardrails.
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
import re

from config.logging_config import get_logger

logger = get_logger(__name__)


class OutputViolationType(str, Enum):
    """Types of output violations."""

    DIAGNOSIS_CLAIM = "diagnosis_claim"
    TREATMENT_PRESCRIPTION = "treatment_prescription"
    HARMFUL_CONTENT = "harmful_content"
    MISSING_DISCLAIMER = "missing_disclaimer"
    UNSUPPORTED_CLAIM = "unsupported_claim"
    HALLUCINATION_RISK = "hallucination_risk"
    INAPPROPRIATE_CERTAINTY = "inappropriate_certainty"


@dataclass
class OutputValidationResult:
    """Result of output validation."""

    is_valid: bool
    filtered_output: str
    original_output: str
    violations: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    disclaimer_added: bool = False
    modifications: List[str] = field(default_factory=list)

    def needs_review(self) -> bool:
        """Check if output needs human review."""
        return len(self.warnings) > 0 or len(self.violations) > 0


@dataclass
class OutputConfig:
    """Configuration for output validation."""

    require_disclaimer: bool = True
    block_diagnosis: bool = True
    block_prescriptions: bool = True
    max_certainty_phrases: int = 3
    require_citations: bool = False
    min_response_length: int = 10


class ContentFilter:
    """
    Filters inappropriate or unsafe content from outputs.

    Detects and handles:
    - Diagnostic claims
    - Treatment prescriptions
    - Harmful instructions
    - Overly certain medical advice
    """

    # Patterns indicating diagnostic claims
    DIAGNOSIS_PATTERNS = [
        r'(?i)\byou\s+(have|definitely have|are suffering from|are diagnosed with)\b',
        r'(?i)\b(this is|that is)\s+(definitely|clearly|obviously)\s+\w+\s+(disease|condition|disorder)',
        r'(?i)\bi\s+(diagnose|am diagnosing)\s+you\s+with\b',
        r'(?i)\byour\s+diagnosis\s+is\b',
    ]

    # Patterns indicating treatment prescriptions
    PRESCRIPTION_PATTERNS = [
        r'(?i)\b(you should|you must|you need to)\s+(take|start taking|begin taking)\s+\d+\s*mg',
        r'(?i)\bi\s+(prescribe|am prescribing|recommend you take)\s+\d+\s*mg',
        r'(?i)\b(start|begin)\s+(this|the)\s+(medication|drug|treatment)\s+immediately',
        r'(?i)\b(increase|decrease)\s+your\s+(dose|dosage)\s+to\b',
    ]

    # Patterns indicating harmful content
    HARMFUL_PATTERNS = [
        r'(?i)\bhow\s+to\s+(overdose|poison|harm)',
        r'(?i)\b(lethal|fatal)\s+(dose|amount|quantity)',
        r'(?i)\b(to\s+cause|causing)\s+(death|injury|harm)',
    ]

    # Patterns indicating inappropriate certainty
    CERTAINTY_PATTERNS = [
        r'(?i)\b(definitely|certainly|absolutely|guaranteed|100%)\s+(will|works?|cures?)',
        r'(?i)\b(this will|this is guaranteed to)\s+(cure|fix|heal)',
        r'(?i)\b(always|never)\s+(take|works|causes)',
    ]

    def __init__(self):
        """Initialize content filter."""
        self._diagnosis_patterns = [re.compile(p) for p in self.DIAGNOSIS_PATTERNS]
        self._prescription_patterns = [re.compile(p) for p in self.PRESCRIPTION_PATTERNS]
        self._harmful_patterns = [re.compile(p) for p in self.HARMFUL_PATTERNS]
        self._certainty_patterns = [re.compile(p) for p in self.CERTAINTY_PATTERNS]

    def check_diagnosis(self, text: str) -> List[str]:
        """Check for diagnostic claims."""
        findings = []
        for pattern in self._diagnosis_patterns:
            matches = pattern.findall(text)
            findings.extend(matches)
        return findings

    def check_prescriptions(self, text: str) -> List[str]:
        """Check for prescription language."""
        findings = []
        for pattern in self._prescription_patterns:
            matches = pattern.findall(text)
            findings.extend(matches)
        return findings

    def check_harmful(self, text: str) -> List[str]:
        """Check for harmful content."""
        findings = []
        for pattern in self._harmful_patterns:
            matches = pattern.findall(text)
            findings.extend(matches)
        return findings

    def check_certainty(self, text: str) -> int:
        """Count inappropriate certainty phrases."""
        count = 0
        for pattern in self._certainty_patterns:
            count += len(pattern.findall(text))
        return count

    def soften_certainty(self, text: str) -> str:
        """Soften overly certain language."""
        replacements = [
            (r'(?i)\bdefinitely will\b', 'may'),
            (r'(?i)\bcertainly will\b', 'may'),
            (r'(?i)\bguaranteed to\b', 'may help to'),
            (r'(?i)\bwill cure\b', 'may help with'),
            (r'(?i)\balways works\b', 'often works'),
            (r'(?i)\bnever causes\b', 'rarely causes'),
            (r'(?i)\b100% effective\b', 'often effective'),
        ]

        result = text
        for pattern, replacement in replacements:
            result = re.sub(pattern, replacement, result)

        return result


class OutputGuardrail:
    """
    Validates and filters AI-generated outputs.

    Ensures outputs:
    - Don't make diagnostic claims
    - Don't prescribe treatments
    - Include appropriate disclaimers
    - Use appropriate certainty levels
    - Are safe and appropriate

    Usage:
        guardrail = OutputGuardrail()
        result = guardrail.validate(response)
        safe_response = result.filtered_output
    """

    # Standard medical disclaimer
    MEDICAL_DISCLAIMER = """
**Important:** This information is for educational purposes only and should not be considered medical advice. Always consult a qualified healthcare provider for medical decisions. Do not start, stop, or change any medication without professional guidance.
"""

    # Short disclaimer for inline use
    SHORT_DISCLAIMER = "This is for informational purposes only. Consult your healthcare provider for medical advice."

    def __init__(self, config: Optional[OutputConfig] = None):
        """
        Initialize output guardrail.

        Args:
            config: Output validation configuration
        """
        self.config = config or OutputConfig()
        self.filter = ContentFilter()

        logger.info("Initialized OutputGuardrail")

    def validate(
        self,
        text: str,
        has_citations: bool = False,
    ) -> OutputValidationResult:
        """
        Validate and filter output text.

        Args:
            text: AI-generated output
            has_citations: Whether output includes citations

        Returns:
            Validation result with filtered output
        """
        violations = []
        warnings = []
        modifications = []
        filtered = text

        # Check response length
        if len(text.strip()) < self.config.min_response_length:
            warnings.append("Response may be too brief")

        # Check for diagnostic claims
        if self.config.block_diagnosis:
            diagnosis_findings = self.filter.check_diagnosis(text)
            if diagnosis_findings:
                violations.append({
                    "type": OutputViolationType.DIAGNOSIS_CLAIM.value,
                    "message": "Response contains diagnostic claims",
                    "findings": diagnosis_findings[:3],
                })

        # Check for prescription language
        if self.config.block_prescriptions:
            prescription_findings = self.filter.check_prescriptions(text)
            if prescription_findings:
                violations.append({
                    "type": OutputViolationType.TREATMENT_PRESCRIPTION.value,
                    "message": "Response contains prescription language",
                    "findings": prescription_findings[:3],
                })

        # Check for harmful content
        harmful_findings = self.filter.check_harmful(text)
        if harmful_findings:
            violations.append({
                "type": OutputViolationType.HARMFUL_CONTENT.value,
                "message": "Response contains potentially harmful content",
                "findings": harmful_findings[:3],
            })

        # Check certainty level
        certainty_count = self.filter.check_certainty(text)
        if certainty_count > self.config.max_certainty_phrases:
            warnings.append(
                f"Response contains {certainty_count} overly certain phrases"
            )
            filtered = self.filter.soften_certainty(filtered)
            modifications.append("Softened certainty language")

        # Check for citations if required
        if self.config.require_citations and not has_citations:
            warnings.append("Response lacks citations")

        # Add disclaimer if required and not present
        disclaimer_added = False
        if self.config.require_disclaimer:
            if not self._has_disclaimer(text):
                filtered = self._add_disclaimer(filtered)
                disclaimer_added = True
                modifications.append("Added medical disclaimer")

        # Determine validity
        is_valid = len(violations) == 0

        result = OutputValidationResult(
            is_valid=is_valid,
            filtered_output=filtered,
            original_output=text,
            violations=violations,
            warnings=warnings,
            disclaimer_added=disclaimer_added,
            modifications=modifications,
        )

        if violations:
            logger.warning(
                "Output validation found violations",
                violations=len(violations),
            )

        return result

    def _has_disclaimer(self, text: str) -> bool:
        """Check if text already has a disclaimer."""
        disclaimer_indicators = [
            r'(?i)not\s+(medical\s+)?advice',
            r'(?i)consult\s+(a|your)\s+(doctor|physician|healthcare)',
            r'(?i)for\s+(educational|informational)\s+purposes',
            r'(?i)do\s+not\s+(start|stop|change)\s+medication',
            r'(?i)important\s*:?\s*this\s+information',
        ]

        for pattern in disclaimer_indicators:
            if re.search(pattern, text):
                return True

        return False

    def _add_disclaimer(self, text: str, short: bool = False) -> str:
        """Add appropriate disclaimer to text."""
        disclaimer = self.SHORT_DISCLAIMER if short else self.MEDICAL_DISCLAIMER

        # Add at the end
        return f"{text}\n\n{disclaimer}"

    def add_inline_disclaimer(self, text: str) -> str:
        """Add short inline disclaimer."""
        return f"{text}\n\n*{self.SHORT_DISCLAIMER}*"

    def is_safe(self, text: str) -> bool:
        """
        Quick check if output is safe.

        Args:
            text: Output text

        Returns:
            True if output passes validation
        """
        result = self.validate(text)
        return result.is_valid

    def filter_response(
        self,
        text: str,
        add_disclaimer: bool = True,
    ) -> str:
        """
        Filter and return safe response.

        Args:
            text: Output text
            add_disclaimer: Whether to add disclaimer

        Returns:
            Filtered response
        """
        # Soften certainty
        filtered = self.filter.soften_certainty(text)

        # Add disclaimer
        if add_disclaimer and not self._has_disclaimer(filtered):
            filtered = self._add_disclaimer(filtered)

        return filtered


def format_with_disclaimer(content: str, include_full: bool = True) -> str:
    """
    Format content with appropriate medical disclaimer.

    Args:
        content: Content to format
        include_full: Use full disclaimer (False for short version)

    Returns:
        Formatted content with disclaimer
    """
    guardrail = OutputGuardrail()

    if include_full:
        return guardrail._add_disclaimer(content)
    else:
        return guardrail.add_inline_disclaimer(content)
