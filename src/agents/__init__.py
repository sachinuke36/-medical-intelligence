"""
Agents module for Medical Intelligence.

Provides specialized agents for medical information tasks:
- Medical Literature Agent: Research synthesis and literature review
- Drug Safety Agent: Adverse effects and interactions
- Clinical Decision Support Agent: Treatment guidance
- Chat Agent: General conversation and guidance
"""

from src.agents.base import (
    BaseAgent,
    AgentType,
    AgentState,
    AgentResponse,
    AgentConfig,
    Citation,
)
from src.agents.medical_literature import (
    MedicalLiteratureAgent,
    LiteratureQuery,
    LiteratureResponse,
)
from src.agents.drug_safety import (
    DrugSafetyAgent,
    SafetyQuery,
    SafetyResponse,
    DrugInteraction,
    AdverseEffect,
    Contraindication,
    InteractionSeverity,
    AdverseEffectFrequency,
)
from src.agents.clinical_decision import (
    ClinicalDecisionAgent,
    ClinicalQuery,
    ClinicalResponse,
    ClinicalRecommendation,
    DosingRecommendation,
    TherapeuticAlternative,
    PatientFactors,
    EvidenceLevel,
    RecommendationStrength,
)
from src.agents.chat import (
    ChatAgent,
    ChatQuery,
    ChatResponse,
    ConversationalAgent,
)

__all__ = [
    # Base
    "BaseAgent",
    "AgentType",
    "AgentState",
    "AgentResponse",
    "AgentConfig",
    "Citation",
    # Medical Literature
    "MedicalLiteratureAgent",
    "LiteratureQuery",
    "LiteratureResponse",
    # Drug Safety
    "DrugSafetyAgent",
    "SafetyQuery",
    "SafetyResponse",
    "DrugInteraction",
    "AdverseEffect",
    "Contraindication",
    "InteractionSeverity",
    "AdverseEffectFrequency",
    # Clinical Decision Support
    "ClinicalDecisionAgent",
    "ClinicalQuery",
    "ClinicalResponse",
    "ClinicalRecommendation",
    "DosingRecommendation",
    "TherapeuticAlternative",
    "PatientFactors",
    "EvidenceLevel",
    "RecommendationStrength",
    # Chat
    "ChatAgent",
    "ChatQuery",
    "ChatResponse",
    "ConversationalAgent",
]
