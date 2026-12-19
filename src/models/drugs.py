"""
Drug-related data models.
"""

from datetime import datetime
from enum import Enum
from typing import Optional, List, Dict, Any

from pydantic import BaseModel, Field


class InteractionSeverity(str, Enum):
    """Severity levels for drug interactions."""

    CONTRAINDICATED = "contraindicated"
    SEVERE = "severe"
    MODERATE = "moderate"
    MILD = "mild"
    UNKNOWN = "unknown"


class DrugInfo(BaseModel):
    """Basic drug information."""

    name: str
    generic_name: Optional[str] = None
    brand_names: List[str] = Field(default_factory=list)
    rxnorm_id: Optional[str] = None
    ndc_codes: List[str] = Field(default_factory=list)
    drug_class: Optional[str] = None
    mechanism_of_action: Optional[str] = None
    indications: List[str] = Field(default_factory=list)
    contraindications: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    dosage_forms: List[str] = Field(default_factory=list)
    routes_of_administration: List[str] = Field(default_factory=list)
    manufacturer: Optional[str] = None
    source: Optional[str] = None
    source_url: Optional[str] = None
    last_updated: Optional[datetime] = None


class DrugInteraction(BaseModel):
    """Drug-drug interaction information."""

    drug_a: str
    drug_b: str
    severity: InteractionSeverity = InteractionSeverity.UNKNOWN
    description: str
    clinical_effects: Optional[str] = None
    mechanism: Optional[str] = None
    management: Optional[str] = None
    documentation_level: Optional[str] = None  # established, theoretical, etc.
    source: Optional[str] = None
    source_url: Optional[str] = None
    references: List[str] = Field(default_factory=list)

    def involves_drug(self, drug_name: str) -> bool:
        """Check if this interaction involves a specific drug."""
        drug_lower = drug_name.lower()
        return (
            drug_lower in self.drug_a.lower() or drug_lower in self.drug_b.lower()
        )


class AdverseEvent(BaseModel):
    """Adverse event / side effect information."""

    drug_name: str
    event_name: str
    frequency: Optional[str] = None  # common, uncommon, rare, etc.
    frequency_percentage: Optional[float] = None
    severity: Optional[str] = None
    description: Optional[str] = None
    is_serious: bool = False
    is_black_box_warning: bool = False
    source: Optional[str] = None
    report_count: Optional[int] = None
    source_url: Optional[str] = None


class DrugLabelSection(BaseModel):
    """A section from an FDA drug label."""

    section_number: str
    section_name: str
    content: str
    drug_name: str
    ndc_code: Optional[str] = None
    source_url: Optional[str] = None


class OpenFDADrugLabel(BaseModel):
    """Parsed OpenFDA drug label structure."""

    set_id: str
    spl_id: Optional[str] = None
    brand_name: Optional[str] = None
    generic_name: Optional[str] = None
    manufacturer_name: Optional[str] = None
    product_ndc: List[str] = Field(default_factory=list)
    route: List[str] = Field(default_factory=list)
    substance_name: List[str] = Field(default_factory=list)
    product_type: Optional[str] = None
    effective_time: Optional[str] = None

    # Label sections
    indications_and_usage: Optional[str] = None
    dosage_and_administration: Optional[str] = None
    contraindications: Optional[str] = None
    warnings_and_precautions: Optional[str] = None
    warnings: Optional[str] = None
    adverse_reactions: Optional[str] = None
    drug_interactions: Optional[str] = None
    overdosage: Optional[str] = None
    description: Optional[str] = None
    clinical_pharmacology: Optional[str] = None
    boxed_warning: Optional[str] = None

    # Raw data for additional extraction
    raw_data: Dict[str, Any] = Field(default_factory=dict)

    def get_all_sections(self) -> Dict[str, str]:
        """Get all non-empty label sections."""
        sections = {
            "indications_and_usage": self.indications_and_usage,
            "dosage_and_administration": self.dosage_and_administration,
            "contraindications": self.contraindications,
            "warnings_and_precautions": self.warnings_and_precautions,
            "warnings": self.warnings,
            "adverse_reactions": self.adverse_reactions,
            "drug_interactions": self.drug_interactions,
            "overdosage": self.overdosage,
            "description": self.description,
            "clinical_pharmacology": self.clinical_pharmacology,
            "boxed_warning": self.boxed_warning,
        }
        return {k: v for k, v in sections.items() if v}

    def get_drug_names(self) -> List[str]:
        """Get all drug names associated with this label."""
        names = []
        if self.brand_name:
            names.append(self.brand_name)
        if self.generic_name:
            names.append(self.generic_name)
        names.extend(self.substance_name)
        return list(set(name.lower() for name in names if name))


class FAERSReport(BaseModel):
    """FDA Adverse Event Reporting System (FAERS) report."""

    safety_report_id: str
    receive_date: Optional[str] = None
    serious: bool = False
    serious_reason: List[str] = Field(default_factory=list)
    patient_age: Optional[float] = None
    patient_sex: Optional[str] = None
    drugs: List[Dict[str, Any]] = Field(default_factory=list)
    reactions: List[str] = Field(default_factory=list)
    outcomes: List[str] = Field(default_factory=list)
    source_country: Optional[str] = None
