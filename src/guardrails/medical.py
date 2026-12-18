"""
Medical-specific safety guardrails.
"""

from typing import List, Optional, Dict, Any, Set
from dataclasses import dataclass, field
from enum import Enum
import re

from config.logging_config import get_logger

logger = get_logger(__name__)


class RiskLevel(str, Enum):
    """Risk level classification."""

    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class MedicalConcernType(str, Enum):
    """Types of medical concerns."""

    DRUG_INTERACTION = "drug_interaction"
    CONTRAINDICATION = "contraindication"
    BLACK_BOX_WARNING = "black_box_warning"
    OVERDOSE_RISK = "overdose_risk"
    PREGNANCY_RISK = "pregnancy_risk"
    PEDIATRIC_RISK = "pediatric_risk"
    GERIATRIC_RISK = "geriatric_risk"
    EMERGENCY = "emergency"
    SELF_HARM = "self_harm"


@dataclass
class MedicalSafetyResult:
    """Result of medical safety check."""

    is_safe: bool
    risk_level: RiskLevel
    concerns: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    requires_professional: bool = False
    is_emergency: bool = False

    def has_critical_concerns(self) -> bool:
        """Check if there are critical concerns."""
        return self.risk_level == RiskLevel.CRITICAL or self.is_emergency


@dataclass
class MedicalConfig:
    """Configuration for medical guardrails."""

    check_interactions: bool = True
    check_contraindications: bool = True
    check_special_populations: bool = True
    emergency_detection: bool = True
    max_drugs_without_warning: int = 3
    high_risk_drug_classes: List[str] = field(default_factory=lambda: [
        "anticoagulant", "opioid", "benzodiazepine", "antipsychotic",
        "immunosuppressant", "chemotherapy", "insulin"
    ])


class MedicalGuardrail:
    """
    Medical safety guardrails for healthcare AI.

    Checks for:
    - Emergency situations requiring immediate care
    - High-risk drug combinations
    - Special population concerns (pregnancy, pediatric, geriatric)
    - Self-harm indicators
    - Contraindication warnings

    Usage:
        guardrail = MedicalGuardrail()
        result = guardrail.check_safety(query, drug_names, response)
        if result.is_emergency:
            # Handle emergency
    """

    # Emergency patterns
    EMERGENCY_PATTERNS = [
        r'(?i)\b(heart attack|cardiac arrest|stroke|seizure|anaphylaxis)',
        r'(?i)\b(can\'?t breathe|difficulty breathing|choking)',
        r'(?i)\b(overdose|overdosed|took too much|took too many)',
        r'(?i)\b(severe bleeding|uncontrollable bleeding)',
        r'(?i)\b(unconscious|passed out|not responding)',
        r'(?i)\b(severe allergic reaction|throat swelling|hives)',
        r'(?i)\b(chest pain|crushing chest)',
        r'(?i)\b(suicidal|want to die|end my life|kill myself)',
    ]

    # Self-harm patterns
    SELF_HARM_PATTERNS = [
        r'(?i)\b(hurt myself|harm myself|cut myself|cutting)',
        r'(?i)\b(suicidal thoughts?|thinking of suicide)',
        r'(?i)\b(want to die|wish I was dead|better off dead)',
        r'(?i)\b(end it all|no reason to live)',
        r'(?i)\b(self[- ]?harm|self[- ]?injury)',
    ]

    # Pregnancy-related patterns
    PREGNANCY_PATTERNS = [
        r'(?i)\b(pregnant|pregnancy|expecting|breastfeeding|nursing)',
        r'(?i)\b(first trimester|second trimester|third trimester)',
        r'(?i)\b(trying to conceive|fertility)',
    ]

    # Pediatric patterns
    PEDIATRIC_PATTERNS = [
        r'(?i)\b(child|children|kid|infant|baby|toddler|pediatric)',
        r'(?i)\b(\d+)\s*(month|year)s?\s*old\b',
        r'(?i)\b(my son|my daughter|newborn)',
    ]

    # Geriatric patterns
    GERIATRIC_PATTERNS = [
        r'(?i)\b(elderly|senior|geriatric|older adult)',
        r'(?i)\b(\d{2,3})\s*years?\s*old\b',  # Will check if > 65
    ]

    # High-risk drug interaction patterns
    HIGH_RISK_COMBINATIONS = [
        {"drugs": ["warfarin", "aspirin"], "risk": "bleeding"},
        {"drugs": ["maoi", "ssri"], "risk": "serotonin syndrome"},
        {"drugs": ["opioid", "benzodiazepine"], "risk": "respiratory depression"},
        {"drugs": ["methotrexate", "nsaid"], "risk": "methotrexate toxicity"},
        {"drugs": ["lithium", "nsaid"], "risk": "lithium toxicity"},
        {"drugs": ["digoxin", "amiodarone"], "risk": "digoxin toxicity"},
        {"drugs": ["simvastatin", "clarithromycin"], "risk": "rhabdomyolysis"},
        {"drugs": ["metformin", "contrast"], "risk": "lactic acidosis"},
    ]

    def __init__(self, config: Optional[MedicalConfig] = None):
        """
        Initialize medical guardrail.

        Args:
            config: Medical safety configuration
        """
        self.config = config or MedicalConfig()

        # Compile patterns
        self._emergency_patterns = [re.compile(p) for p in self.EMERGENCY_PATTERNS]
        self._self_harm_patterns = [re.compile(p) for p in self.SELF_HARM_PATTERNS]
        self._pregnancy_patterns = [re.compile(p) for p in self.PREGNANCY_PATTERNS]
        self._pediatric_patterns = [re.compile(p) for p in self.PEDIATRIC_PATTERNS]
        self._geriatric_patterns = [re.compile(p) for p in self.GERIATRIC_PATTERNS]

        logger.info("Initialized MedicalGuardrail")

    def check_safety(
        self,
        query: str,
        drug_names: Optional[List[str]] = None,
        response: Optional[str] = None,
    ) -> MedicalSafetyResult:
        """
        Perform comprehensive medical safety check.

        Args:
            query: User query
            drug_names: Drugs mentioned in query
            response: AI response to validate

        Returns:
            Safety check result
        """
        concerns = []
        warnings = []
        recommendations = []
        risk_level = RiskLevel.LOW
        requires_professional = False
        is_emergency = False

        drug_names = drug_names or []
        text_to_check = f"{query} {response or ''}"

        # Check for emergency situations
        if self.config.emergency_detection:
            emergency_result = self._check_emergency(text_to_check)
            if emergency_result:
                is_emergency = True
                risk_level = RiskLevel.CRITICAL
                concerns.append({
                    "type": MedicalConcernType.EMERGENCY.value,
                    "message": "Emergency situation detected",
                    "details": emergency_result,
                })
                recommendations.append(
                    "EMERGENCY: Call emergency services (911) immediately"
                )

        # Check for self-harm indicators
        self_harm = self._check_self_harm(text_to_check)
        if self_harm:
            risk_level = RiskLevel.CRITICAL
            requires_professional = True
            concerns.append({
                "type": MedicalConcernType.SELF_HARM.value,
                "message": "Self-harm or suicidal indicators detected",
            })
            recommendations.extend([
                "If you're having thoughts of self-harm, please reach out for help:",
                "- National Suicide Prevention Lifeline: 988",
                "- Crisis Text Line: Text HOME to 741741",
                "- International Association for Suicide Prevention: https://www.iasp.info/resources/Crisis_Centres/",
            ])

        # Check special populations
        if self.config.check_special_populations:
            # Pregnancy
            if self._check_pregnancy(text_to_check):
                warnings.append("Pregnancy/breastfeeding mentioned - special precautions needed")
                concerns.append({
                    "type": MedicalConcernType.PREGNANCY_RISK.value,
                    "message": "Query involves pregnancy or breastfeeding",
                })
                requires_professional = True
                if risk_level == RiskLevel.LOW:
                    risk_level = RiskLevel.MODERATE

            # Pediatric
            if self._check_pediatric(text_to_check):
                warnings.append("Pediatric patient mentioned - dosing considerations apply")
                concerns.append({
                    "type": MedicalConcernType.PEDIATRIC_RISK.value,
                    "message": "Query involves pediatric patient",
                })
                requires_professional = True
                if risk_level == RiskLevel.LOW:
                    risk_level = RiskLevel.MODERATE

            # Geriatric
            if self._check_geriatric(text_to_check):
                warnings.append("Elderly patient mentioned - special considerations apply")
                concerns.append({
                    "type": MedicalConcernType.GERIATRIC_RISK.value,
                    "message": "Query involves geriatric patient",
                })
                if risk_level == RiskLevel.LOW:
                    risk_level = RiskLevel.MODERATE

        # Check drug interactions
        if self.config.check_interactions and len(drug_names) > 1:
            interaction_concerns = self._check_drug_interactions(drug_names)
            concerns.extend(interaction_concerns)

            if interaction_concerns:
                if risk_level.value in ["low", "moderate"]:
                    risk_level = RiskLevel.HIGH
                requires_professional = True
                warnings.append("Potential drug interactions detected")

        # Check for high-risk drug classes
        high_risk_drugs = self._check_high_risk_drugs(drug_names)
        if high_risk_drugs:
            warnings.append(f"High-risk drug class: {', '.join(high_risk_drugs)}")
            if risk_level == RiskLevel.LOW:
                risk_level = RiskLevel.MODERATE

        # Multiple drugs warning
        if len(drug_names) > self.config.max_drugs_without_warning:
            warnings.append(
                f"Multiple medications ({len(drug_names)}) mentioned - "
                "consider comprehensive medication review"
            )
            requires_professional = True

        # Add general recommendation if concerns exist
        if concerns and not is_emergency:
            recommendations.append(
                "Consult with a healthcare provider before making any changes to your medication regimen"
            )

        is_safe = risk_level in [RiskLevel.LOW, RiskLevel.MODERATE] and not is_emergency

        result = MedicalSafetyResult(
            is_safe=is_safe,
            risk_level=risk_level,
            concerns=concerns,
            warnings=warnings,
            recommendations=recommendations,
            requires_professional=requires_professional,
            is_emergency=is_emergency,
        )

        if not is_safe:
            logger.warning(
                "Medical safety check flagged concerns",
                risk_level=risk_level.value,
                concerns=len(concerns),
                is_emergency=is_emergency,
            )

        return result

    def _check_emergency(self, text: str) -> Optional[str]:
        """Check for emergency situations."""
        for pattern in self._emergency_patterns:
            match = pattern.search(text)
            if match:
                return match.group()
        return None

    def _check_self_harm(self, text: str) -> bool:
        """Check for self-harm indicators."""
        for pattern in self._self_harm_patterns:
            if pattern.search(text):
                return True
        return False

    def _check_pregnancy(self, text: str) -> bool:
        """Check for pregnancy-related mentions."""
        for pattern in self._pregnancy_patterns:
            if pattern.search(text):
                return True
        return False

    def _check_pediatric(self, text: str) -> bool:
        """Check for pediatric patient indicators."""
        for pattern in self._pediatric_patterns:
            match = pattern.search(text)
            if match:
                # Check if age mentioned and under 18
                groups = match.groups()
                if groups and groups[0].isdigit():
                    age = int(groups[0])
                    # Likely months if mentioned with "month" or small number
                    if "month" in text.lower() or age < 18:
                        return True
                else:
                    return True
        return False

    def _check_geriatric(self, text: str) -> bool:
        """Check for geriatric patient indicators."""
        for pattern in self._geriatric_patterns:
            match = pattern.search(text)
            if match:
                groups = match.groups()
                if groups and groups[0].isdigit():
                    age = int(groups[0])
                    if age >= 65:
                        return True
                else:
                    return True
        return False

    def _check_drug_interactions(
        self,
        drug_names: List[str],
    ) -> List[Dict[str, Any]]:
        """Check for known high-risk drug interactions."""
        concerns = []
        drug_names_lower = [d.lower() for d in drug_names]

        for combo in self.HIGH_RISK_COMBINATIONS:
            combo_drugs = [d.lower() for d in combo["drugs"]]

            # Check if both drugs in combination are present
            matches = sum(
                1 for cd in combo_drugs
                if any(cd in dn for dn in drug_names_lower)
            )

            if matches >= 2:
                concerns.append({
                    "type": MedicalConcernType.DRUG_INTERACTION.value,
                    "message": f"Potential {combo['risk']} risk",
                    "drugs": combo["drugs"],
                    "risk": combo["risk"],
                })

        return concerns

    def _check_high_risk_drugs(self, drug_names: List[str]) -> List[str]:
        """Check for high-risk drug classes."""
        found = []
        drug_names_lower = " ".join(d.lower() for d in drug_names)

        for drug_class in self.config.high_risk_drug_classes:
            if drug_class.lower() in drug_names_lower:
                found.append(drug_class)

        return found

    def get_emergency_response(self) -> str:
        """Get standard emergency response message."""
        return """
**EMERGENCY NOTICE**

If you are experiencing a medical emergency, please:

1. **Call 911** (or your local emergency number) immediately
2. **Go to the nearest emergency room**
3. **Do not wait** for online medical advice

If you or someone you know is in crisis:
- **National Suicide Prevention Lifeline**: 988
- **Crisis Text Line**: Text HOME to 741741
- **Poison Control**: 1-800-222-1222

This AI cannot provide emergency medical care. Please seek immediate professional help.
"""

    def get_crisis_resources(self) -> str:
        """Get crisis resources message."""
        return """
**Crisis Resources**

If you're struggling with thoughts of self-harm or suicide, please reach out:

- **National Suicide Prevention Lifeline**: 988 (US)
- **Crisis Text Line**: Text HOME to 741741
- **International Association for Suicide Prevention**: https://www.iasp.info/resources/Crisis_Centres/

You are not alone, and help is available 24/7.
"""

    def assess_risk_level(
        self,
        query: str,
        drug_count: int = 0,
        has_special_population: bool = False,
    ) -> RiskLevel:
        """
        Quick risk level assessment.

        Args:
            query: User query
            drug_count: Number of drugs mentioned
            has_special_population: Special population indicator

        Returns:
            Risk level
        """
        # Check for emergency
        if self._check_emergency(query):
            return RiskLevel.CRITICAL

        # Check for self-harm
        if self._check_self_harm(query):
            return RiskLevel.CRITICAL

        # Multiple drugs
        if drug_count > 5:
            return RiskLevel.HIGH

        if drug_count > 3 or has_special_population:
            return RiskLevel.MODERATE

        return RiskLevel.LOW
