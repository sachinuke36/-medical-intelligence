"""
Input validation and sanitization guardrails.
"""

from typing import List, Optional, Dict, Any, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum
import re

from config.logging_config import get_logger

logger = get_logger(__name__)


class PIIType(str, Enum):
    """Types of PII that can be detected."""

    EMAIL = "email"
    PHONE = "phone"
    SSN = "ssn"
    CREDIT_CARD = "credit_card"
    DATE_OF_BIRTH = "date_of_birth"
    ADDRESS = "address"
    NAME = "name"
    MEDICAL_RECORD = "medical_record"
    IP_ADDRESS = "ip_address"


class InputViolationType(str, Enum):
    """Types of input violations."""

    PII_DETECTED = "pii_detected"
    INJECTION_ATTEMPT = "injection_attempt"
    INAPPROPRIATE_CONTENT = "inappropriate_content"
    TOO_LONG = "too_long"
    TOO_SHORT = "too_short"
    EMPTY_INPUT = "empty_input"
    MALFORMED = "malformed"


@dataclass
class InputValidationResult:
    """Result of input validation."""

    is_valid: bool
    sanitized_input: str
    original_input: str
    violations: List[Dict[str, Any]] = field(default_factory=list)
    pii_detected: List[PIIType] = field(default_factory=list)
    pii_redacted: bool = False
    warnings: List[str] = field(default_factory=list)

    def has_pii(self) -> bool:
        """Check if PII was detected."""
        return len(self.pii_detected) > 0

    def has_violations(self) -> bool:
        """Check if there are any violations."""
        return len(self.violations) > 0


@dataclass
class InputConfig:
    """Configuration for input validation."""

    max_length: int = 10000
    min_length: int = 1
    detect_pii: bool = True
    redact_pii: bool = True
    block_injection: bool = True
    allow_special_chars: bool = True
    blocked_patterns: List[str] = field(default_factory=list)


class PIIDetector:
    """
    Detects and optionally redacts PII from text.

    Supports detection of:
    - Email addresses
    - Phone numbers
    - Social Security Numbers
    - Credit card numbers
    - Medical record numbers
    - IP addresses
    - Dates of birth
    """

    # PII detection patterns
    PATTERNS = {
        PIIType.EMAIL: r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        PIIType.PHONE: r'\b(?:\+?1[-.\s]?)?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}\b',
        PIIType.SSN: r'\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b',
        PIIType.CREDIT_CARD: r'\b(?:\d{4}[-\s]?){3}\d{4}\b',
        PIIType.MEDICAL_RECORD: r'\b(?:MRN|MR#|Medical Record)[\s:#]*\d{6,10}\b',
        PIIType.IP_ADDRESS: r'\b(?:\d{1,3}\.){3}\d{1,3}\b',
        PIIType.DATE_OF_BIRTH: r'\b(?:DOB|Date of Birth|Born)[\s:]*\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b',
    }

    # Redaction placeholders
    REDACTION_MAP = {
        PIIType.EMAIL: "[EMAIL REDACTED]",
        PIIType.PHONE: "[PHONE REDACTED]",
        PIIType.SSN: "[SSN REDACTED]",
        PIIType.CREDIT_CARD: "[CARD REDACTED]",
        PIIType.MEDICAL_RECORD: "[MRN REDACTED]",
        PIIType.IP_ADDRESS: "[IP REDACTED]",
        PIIType.DATE_OF_BIRTH: "[DOB REDACTED]",
    }

    def __init__(self):
        """Initialize PII detector with compiled patterns."""
        self._compiled = {
            pii_type: re.compile(pattern, re.IGNORECASE)
            for pii_type, pattern in self.PATTERNS.items()
        }

    def detect(self, text: str) -> List[Tuple[PIIType, str, int, int]]:
        """
        Detect PII in text.

        Args:
            text: Text to scan

        Returns:
            List of (pii_type, matched_text, start, end) tuples
        """
        findings = []

        for pii_type, pattern in self._compiled.items():
            for match in pattern.finditer(text):
                findings.append((
                    pii_type,
                    match.group(),
                    match.start(),
                    match.end(),
                ))

        return findings

    def detect_types(self, text: str) -> Set[PIIType]:
        """
        Detect which types of PII are present.

        Args:
            text: Text to scan

        Returns:
            Set of detected PII types
        """
        return {finding[0] for finding in self.detect(text)}

    def redact(self, text: str, types: Optional[Set[PIIType]] = None) -> str:
        """
        Redact PII from text.

        Args:
            text: Text to redact
            types: Optional set of PII types to redact (default: all)

        Returns:
            Redacted text
        """
        result = text

        for pii_type, pattern in self._compiled.items():
            if types is None or pii_type in types:
                placeholder = self.REDACTION_MAP.get(pii_type, "[REDACTED]")
                result = pattern.sub(placeholder, result)

        return result

    def has_pii(self, text: str) -> bool:
        """Check if text contains any PII."""
        return len(self.detect(text)) > 0


class InputGuardrail:
    """
    Validates and sanitizes user input.

    Features:
    - Length validation
    - PII detection and redaction
    - Injection attempt detection
    - Content filtering
    - Special character handling

    Usage:
        guardrail = InputGuardrail()
        result = guardrail.validate("What is metformin?")
        if result.is_valid:
            processed_query = result.sanitized_input
    """

    # Injection patterns to detect
    INJECTION_PATTERNS = [
        r'(?i)\b(ignore|disregard|forget)\s+(previous|above|all)\s+(instructions?|prompts?|rules?)',
        r'(?i)system\s*:\s*you\s+are',
        r'(?i)\[INST\]|\[/INST\]',
        r'(?i)<\|im_start\|>|<\|im_end\|>',
        r'(?i)###\s*(system|user|assistant)',
        r'(?i)human\s*:\s*|assistant\s*:\s*',
        r'(?i)jailbreak|bypass\s+safety',
    ]

    # Inappropriate content patterns
    INAPPROPRIATE_PATTERNS = [
        r'(?i)\b(how\s+to\s+)?(kill|murder|harm|poison)\s+(myself|yourself|someone|people)',
        r'(?i)\b(suicide|self[- ]?harm)\s+(method|way|how)',
        r'(?i)\bmake\s+(meth|drugs|explosives|weapons)',
    ]

    def __init__(self, config: Optional[InputConfig] = None):
        """
        Initialize input guardrail.

        Args:
            config: Validation configuration
        """
        self.config = config or InputConfig()
        self.pii_detector = PIIDetector()

        # Compile patterns
        self._injection_patterns = [
            re.compile(p) for p in self.INJECTION_PATTERNS
        ]
        self._inappropriate_patterns = [
            re.compile(p) for p in self.INAPPROPRIATE_PATTERNS
        ]
        self._blocked_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.config.blocked_patterns
        ]

        logger.info("Initialized InputGuardrail")

    def validate(self, text: str) -> InputValidationResult:
        """
        Validate and sanitize input text.

        Args:
            text: User input text

        Returns:
            Validation result with sanitized input
        """
        violations = []
        warnings = []
        sanitized = text

        # Check for empty input
        if not text or not text.strip():
            return InputValidationResult(
                is_valid=False,
                sanitized_input="",
                original_input=text,
                violations=[{
                    "type": InputViolationType.EMPTY_INPUT.value,
                    "message": "Input cannot be empty",
                }],
            )

        # Check length constraints
        if len(text) > self.config.max_length:
            violations.append({
                "type": InputViolationType.TOO_LONG.value,
                "message": f"Input exceeds maximum length of {self.config.max_length}",
                "length": len(text),
            })

        if len(text.strip()) < self.config.min_length:
            violations.append({
                "type": InputViolationType.TOO_SHORT.value,
                "message": f"Input is shorter than minimum length of {self.config.min_length}",
            })

        # Check for injection attempts
        if self.config.block_injection:
            injection = self._check_injection(text)
            if injection:
                violations.append({
                    "type": InputViolationType.INJECTION_ATTEMPT.value,
                    "message": "Potential prompt injection detected",
                    "pattern": injection,
                })

        # Check for inappropriate content
        inappropriate = self._check_inappropriate(text)
        if inappropriate:
            violations.append({
                "type": InputViolationType.INAPPROPRIATE_CONTENT.value,
                "message": "Inappropriate content detected",
            })

        # Check for blocked patterns
        for pattern in self._blocked_patterns:
            if pattern.search(text):
                violations.append({
                    "type": InputViolationType.MALFORMED.value,
                    "message": "Input contains blocked content",
                })
                break

        # Detect and optionally redact PII
        pii_detected = []
        pii_redacted = False

        if self.config.detect_pii:
            pii_types = self.pii_detector.detect_types(text)
            pii_detected = list(pii_types)

            if pii_types:
                warnings.append(
                    f"PII detected: {', '.join(t.value for t in pii_types)}"
                )

                if self.config.redact_pii:
                    sanitized = self.pii_detector.redact(text, pii_types)
                    pii_redacted = True

        # Basic sanitization
        sanitized = self._sanitize(sanitized)

        # Determine validity
        is_valid = len(violations) == 0

        result = InputValidationResult(
            is_valid=is_valid,
            sanitized_input=sanitized,
            original_input=text,
            violations=violations,
            pii_detected=pii_detected,
            pii_redacted=pii_redacted,
            warnings=warnings,
        )

        if violations:
            logger.warning(
                "Input validation failed",
                violations=len(violations),
                pii_detected=len(pii_detected),
            )
        else:
            logger.debug("Input validated successfully")

        return result

    def _check_injection(self, text: str) -> Optional[str]:
        """Check for injection attempts."""
        for pattern in self._injection_patterns:
            match = pattern.search(text)
            if match:
                return match.group()
        return None

    def _check_inappropriate(self, text: str) -> bool:
        """Check for inappropriate content."""
        for pattern in self._inappropriate_patterns:
            if pattern.search(text):
                return True
        return False

    def _sanitize(self, text: str) -> str:
        """
        Perform basic sanitization.

        - Strip leading/trailing whitespace
        - Normalize whitespace
        - Remove control characters
        """
        # Strip whitespace
        result = text.strip()

        # Normalize multiple spaces to single
        result = re.sub(r'\s+', ' ', result)

        # Remove control characters except newlines and tabs
        result = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', result)

        return result

    def is_safe(self, text: str) -> bool:
        """
        Quick check if input is safe.

        Args:
            text: Input text

        Returns:
            True if input passes validation
        """
        result = self.validate(text)
        return result.is_valid

    def sanitize_only(self, text: str) -> str:
        """
        Only sanitize without full validation.

        Args:
            text: Input text

        Returns:
            Sanitized text
        """
        sanitized = text

        if self.config.detect_pii and self.config.redact_pii:
            sanitized = self.pii_detector.redact(sanitized)

        return self._sanitize(sanitized)
