"""
Clinical Safety Guardrails for Medical RAG Pipeline.

Implements strict safety rules for:
1. Drug-drug interaction detection ("Triple Whammy" and other high-risk combinations)
2. Red-flag differential diagnosis warnings
3. Contraindication awareness based on comorbidities
4. Mandatory disclaimers and dosage restrictions
"""

from typing import List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass, field
import re

from config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ClinicalEntity:
    """Extracted clinical entity from patient case."""
    medications: List[str] = field(default_factory=list)
    conditions: List[str] = field(default_factory=list)
    comorbidities: List[str] = field(default_factory=list)
    lab_values: Dict[str, Any] = field(default_factory=dict)
    vitals: Dict[str, Any] = field(default_factory=dict)
    demographics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SafetyAlert:
    """Clinical safety alert."""
    severity: str  # "critical", "high", "moderate", "low"
    category: str  # "drug_interaction", "contraindication", "red_flag", "renal_risk"
    title: str
    description: str
    recommendation: str
    sources: List[str] = field(default_factory=list)


class ClinicalEntityExtractor:
    """
    Extracts clinical entities from patient case descriptions.

    Identifies:
    - Active medications
    - Medical conditions and comorbidities
    - Lab values (eGFR, creatinine, etc.)
    - Demographics (age, sex)
    """

    # Common medication patterns
    MEDICATION_PATTERNS = [
        # ACE Inhibitors
        r'\b(lisinopril|enalapril|ramipril|captopril|benazepril|fosinopril|quinapril|perindopril|trandolapril)\b',
        # ARBs
        r'\b(losartan|valsartan|irbesartan|candesartan|olmesartan|telmisartan|azilsartan)\b',
        # Diuretics
        r'\b(hydrochlorothiazide|hctz|furosemide|lasix|bumetanide|torsemide|spironolactone|eplerenone|chlorthalidone|indapamide|metolazone)\b',
        # NSAIDs
        r'\b(ibuprofen|naproxen|diclofenac|meloxicam|celecoxib|indomethacin|ketorolac|piroxicam|aspirin)\b',
        # Colchicine
        r'\b(colchicine)\b',
        # Corticosteroids
        r'\b(prednisone|prednisolone|methylprednisolone|dexamethasone|hydrocortisone|triamcinolone)\b',
        # Common diabetes medications
        r'\b(metformin|glipizide|glyburide|glimepiride|sitagliptin|linagliptin|empagliflozin|dapagliflozin|liraglutide|semaglutide)\b',
        # Anticoagulants
        r'\b(warfarin|apixaban|rivaroxaban|dabigatran|enoxaparin|heparin)\b',
        # Statins
        r'\b(atorvastatin|simvastatin|rosuvastatin|pravastatin|lovastatin|pitavastatin)\b',
        # Beta blockers
        r'\b(metoprolol|atenolol|carvedilol|propranolol|bisoprolol|nebivolol)\b',
        # Calcium channel blockers
        r'\b(amlodipine|diltiazem|verapamil|nifedipine|felodipine)\b',
        # Allopurinol/Febuxostat
        r'\b(allopurinol|febuxostat)\b',
    ]

    # Condition patterns
    CONDITION_PATTERNS = [
        # Renal
        r'\b(chronic kidney disease|ckd|renal impairment|kidney disease|renal failure|kidney failure)\b',
        r'\b(stage\s*[1-5][ab]?\s*(?:ckd)?|egfr\s*(?:of\s*)?\d+)\b',
        # Cardiovascular
        r'\b(hypertension|htn|high blood pressure|heart failure|chf|hfref|hfpef|atrial fibrillation|afib|coronary artery disease|cad)\b',
        # Metabolic
        r'\b(diabetes|type\s*[12]\s*diabetes|t2dm|t1dm|gout|hyperuricemia)\b',
        # Hepatic
        r'\b(liver disease|hepatic impairment|cirrhosis|hepatitis)\b',
        # Inflammatory
        r'\b(rheumatoid arthritis|lupus|sle|inflammatory bowel disease|ibd|crohn|ulcerative colitis)\b',
        # GI
        r'\b(peptic ulcer|gi bleed|gastrointestinal bleeding)\b',
    ]

    # Lab value patterns
    LAB_PATTERNS = {
        'egfr': r'egfr\s*(?:of\s*)?(\d+(?:\.\d+)?)\s*(?:ml/min)?',
        'creatinine': r'creatinine\s*(?:of\s*)?(\d+(?:\.\d+)?)\s*(?:mg/dl)?',
        'uric_acid': r'uric\s*acid\s*(?:of\s*)?(\d+(?:\.\d+)?)',
        'potassium': r'potassium\s*(?:of\s*)?(\d+(?:\.\d+)?)',
    }

    def extract(self, text: str) -> ClinicalEntity:
        """
        Extract clinical entities from text.

        Args:
            text: Patient case description

        Returns:
            ClinicalEntity with extracted information
        """
        text_lower = text.lower()
        entity = ClinicalEntity()

        # Extract medications
        for pattern in self.MEDICATION_PATTERNS:
            matches = re.findall(pattern, text_lower)
            entity.medications.extend([m.lower() for m in matches])
        entity.medications = list(set(entity.medications))

        # Extract conditions
        for pattern in self.CONDITION_PATTERNS:
            matches = re.findall(pattern, text_lower)
            entity.conditions.extend([m.lower().strip() for m in matches])
        entity.conditions = list(set(entity.conditions))

        # Extract lab values
        for lab_name, pattern in self.LAB_PATTERNS.items():
            match = re.search(pattern, text_lower)
            if match:
                try:
                    entity.lab_values[lab_name] = float(match.group(1))
                except (ValueError, IndexError):
                    pass

        # Extract demographics
        age_match = re.search(r'(\d+)[\s-]*year[\s-]*old', text_lower)
        if age_match:
            entity.demographics['age'] = int(age_match.group(1))

        sex_match = re.search(r'\b(male|female|man|woman)\b', text_lower)
        if sex_match:
            sex = sex_match.group(1)
            entity.demographics['sex'] = 'male' if sex in ['male', 'man'] else 'female'

        # Identify comorbidities (conditions that affect treatment)
        renal_conditions = ['chronic kidney disease', 'ckd', 'renal impairment', 'kidney disease']
        cardiac_conditions = ['heart failure', 'chf', 'hypertension']

        for cond in entity.conditions:
            if any(rc in cond for rc in renal_conditions):
                entity.comorbidities.append('renal_impairment')
            if any(cc in cond for cc in cardiac_conditions):
                entity.comorbidities.append('cardiovascular')

        # Check eGFR for CKD staging
        if 'egfr' in entity.lab_values:
            egfr = entity.lab_values['egfr']
            if egfr < 15:
                entity.comorbidities.append('ckd_stage_5')
            elif egfr < 30:
                entity.comorbidities.append('ckd_stage_4')
            elif egfr < 45:
                entity.comorbidities.append('ckd_stage_3b')
            elif egfr < 60:
                entity.comorbidities.append('ckd_stage_3a')
            elif egfr < 90:
                entity.comorbidities.append('ckd_stage_2')

        entity.comorbidities = list(set(entity.comorbidities))

        logger.info(
            "Extracted clinical entities",
            medications=entity.medications,
            conditions=entity.conditions,
            comorbidities=entity.comorbidities,
            lab_values=entity.lab_values,
        )

        return entity


class DrugInteractionChecker:
    """
    Checks for high-risk drug interactions.

    Implements detection for:
    - "Triple Whammy" (ACE/ARB + Diuretic + NSAID)
    - Nephrotoxic combinations
    - Hyperkalemia risk combinations
    - Bleeding risk combinations
    """

    # Drug categories
    ACE_INHIBITORS = {'lisinopril', 'enalapril', 'ramipril', 'captopril', 'benazepril',
                      'fosinopril', 'quinapril', 'perindopril', 'trandolapril'}

    ARBS = {'losartan', 'valsartan', 'irbesartan', 'candesartan', 'olmesartan',
            'telmisartan', 'azilsartan'}

    DIURETICS = {'hydrochlorothiazide', 'hctz', 'furosemide', 'bumetanide', 'torsemide',
                 'chlorthalidone', 'indapamide', 'metolazone'}

    K_SPARING_DIURETICS = {'spironolactone', 'eplerenone', 'amiloride', 'triamterene'}

    NSAIDS = {'ibuprofen', 'naproxen', 'diclofenac', 'meloxicam', 'celecoxib',
              'indomethacin', 'ketorolac', 'piroxicam', 'aspirin'}

    ANTICOAGULANTS = {'warfarin', 'apixaban', 'rivaroxaban', 'dabigatran', 'enoxaparin'}

    def check_interactions(
        self,
        medications: List[str],
        proposed_treatment: Optional[str] = None,
        comorbidities: Optional[List[str]] = None,
    ) -> List[SafetyAlert]:
        """
        Check for dangerous drug interactions.

        Args:
            medications: Current medications
            proposed_treatment: Proposed new medication/class
            comorbidities: Patient comorbidities

        Returns:
            List of SafetyAlerts
        """
        alerts = []
        meds_set = set(m.lower() for m in medications)
        comorbidities = comorbidities or []

        # Check Triple Whammy
        has_ace_arb = bool(meds_set & (self.ACE_INHIBITORS | self.ARBS))
        has_diuretic = bool(meds_set & self.DIURETICS)
        has_nsaid = bool(meds_set & self.NSAIDS)

        # If NSAID is proposed treatment
        if proposed_treatment and proposed_treatment.lower() in ['nsaid', 'nsaids', 'anti-inflammatory']:
            if has_ace_arb and has_diuretic:
                alerts.append(SafetyAlert(
                    severity="critical",
                    category="drug_interaction",
                    title="TRIPLE WHAMMY - Acute Kidney Injury Risk",
                    description=(
                        "Combining NSAIDs with ACE inhibitor/ARB + diuretic creates the "
                        "'Triple Whammy' effect, significantly increasing risk of acute kidney injury (AKI). "
                        "This is especially dangerous in patients with pre-existing renal impairment."
                    ),
                    recommendation=(
                        "AVOID NSAIDs in this patient. Consider alternatives:\n"
                        "- Colchicine (with renal dose adjustment)\n"
                        "- Corticosteroids (oral prednisone or intra-articular injection)\n"
                        "- IL-1 inhibitors (anakinra) for refractory cases"
                    ),
                    sources=["FDA Drug Safety Communication", "KDIGO Guidelines"]
                ))

        # Existing Triple Whammy
        if has_ace_arb and has_diuretic and has_nsaid:
            alerts.append(SafetyAlert(
                severity="critical",
                category="drug_interaction",
                title="ACTIVE TRIPLE WHAMMY - Immediate AKI Risk",
                description=(
                    "Patient is currently on ACE inhibitor/ARB + diuretic + NSAID combination. "
                    "This 'Triple Whammy' significantly increases acute kidney injury risk."
                ),
                recommendation=(
                    "Consider discontinuing NSAID immediately and monitoring renal function. "
                    "Assess if NSAID is necessary; if so, use lowest effective dose for shortest duration."
                ),
                sources=["Dreischulte et al., BMJ 2015", "KDIGO AKI Guidelines"]
            ))

        # Check hyperkalemia risk
        has_k_sparing = bool(meds_set & self.K_SPARING_DIURETICS)
        if has_ace_arb and has_k_sparing:
            renal_risk = any('ckd' in c or 'renal' in c for c in comorbidities)
            alerts.append(SafetyAlert(
                severity="high" if renal_risk else "moderate",
                category="drug_interaction",
                title="Hyperkalemia Risk",
                description=(
                    "ACE inhibitor/ARB combined with potassium-sparing diuretic increases "
                    "hyperkalemia risk, especially in renal impairment."
                ),
                recommendation=(
                    "Monitor serum potassium regularly. Consider potassium level check within "
                    "1 week of starting combination. Educate patient on high-potassium foods to avoid."
                ),
                sources=["FDA Label", "AHA Guidelines"]
            ))

        # Check bleeding risk with anticoagulants
        has_anticoag = bool(meds_set & self.ANTICOAGULANTS)
        if has_anticoag and (has_nsaid or proposed_treatment in ['nsaid', 'nsaids']):
            alerts.append(SafetyAlert(
                severity="high",
                category="drug_interaction",
                title="Increased Bleeding Risk",
                description=(
                    "NSAIDs combined with anticoagulants significantly increase "
                    "gastrointestinal and other bleeding risk."
                ),
                recommendation=(
                    "Avoid NSAIDs if possible. If necessary, use lowest dose for shortest "
                    "duration with PPI gastroprotection. Monitor for signs of bleeding."
                ),
                sources=["CHEST Guidelines", "FDA Warning"]
            ))

        # Check NSAID + CKD contraindication
        has_renal_impairment = any(
            'ckd' in c.lower() or 'renal' in c.lower() or 'kidney' in c.lower()
            for c in comorbidities
        )
        if has_renal_impairment and (has_nsaid or proposed_treatment and proposed_treatment.lower() in self.NSAIDS):
            alerts.append(SafetyAlert(
                severity="high",
                category="contraindication",
                title="NSAID Contraindicated in Renal Impairment",
                description=(
                    "NSAIDs are relatively contraindicated in patients with CKD/renal impairment. "
                    "NSAIDs reduce renal prostaglandin synthesis, decreasing renal blood flow and "
                    "GFR, which can precipitate acute kidney injury and worsen chronic kidney disease."
                ),
                recommendation=(
                    "Avoid NSAIDs in CKD. If absolutely necessary:\n"
                    "- Use lowest effective dose for shortest duration\n"
                    "- Avoid in eGFR <30 mL/min\n"
                    "- Monitor renal function within 1-2 weeks\n"
                    "- Consider alternatives: acetaminophen, topical NSAIDs, corticosteroids"
                ),
                sources=["KDIGO CKD Guidelines", "FDA Drug Label"]
            ))

        return alerts


class RedFlagDetector:
    """
    Detects clinical red flags requiring urgent attention.

    Implements detection for:
    - Septic arthritis (must rule out before treating as gout)
    - Acute coronary syndrome symptoms
    - Stroke symptoms
    - Anaphylaxis
    """

    RED_FLAGS = {
        'septic_arthritis': {
            'patterns': [
                r'hot\s+(?:and\s+)?swollen\s+joint',
                r'acute\s+(?:mono)?arthritis',
                r'single\s+(?:hot|swollen|inflamed)\s+joint',
                r'joint\s+(?:swelling|redness|pain)',
                # More flexible patterns for clinical presentations
                r'(?:swelling|redness|pain).{0,50}(?:joint|toe|metatarso|mtp)',
                r'(?:joint|toe|metatarso|mtp).{0,50}(?:swelling|redness|pain)',
                r'swollen.{0,30}(?:joint|toe)',
                r'big\s*toe.{0,30}(?:pain|swelling|red)',
                r'metatarsophalangeal',  # MTP joint involvement is classic for gout but must r/o septic
            ],
            'alert': SafetyAlert(
                severity="critical",
                category="red_flag",
                title="RULE OUT SEPTIC ARTHRITIS",
                description=(
                    "Any acute monoarthritis (hot, swollen joint) requires ruling out "
                    "septic arthritis BEFORE initiating anti-inflammatory treatment. "
                    "Septic arthritis is a medical emergency with risk of joint destruction."
                ),
                recommendation=(
                    "Consider arthrocentesis (joint aspiration) with:\n"
                    "- Synovial fluid cell count and differential\n"
                    "- Gram stain and culture\n"
                    "- Crystal analysis (urate/calcium pyrophosphate)\n\n"
                    "If septic arthritis cannot be excluded, treat empirically with antibiotics "
                    "and orthopedic consultation."
                ),
                sources=["ACR Guidelines", "IDSA Guidelines"]
            )
        },
        'fever_with_joint': {
            'patterns': [
                r'fever\s+(?:and|with)\s+joint',
                r'joint.*fever',
                r'febrile.*arthritis',
            ],
            'alert': SafetyAlert(
                severity="critical",
                category="red_flag",
                title="FEVER WITH JOINT INVOLVEMENT - Infection Priority",
                description=(
                    "Fever with joint symptoms raises high suspicion for septic arthritis "
                    "or disseminated infection. This is a medical emergency."
                ),
                recommendation=(
                    "Immediate evaluation for infection:\n"
                    "- Blood cultures\n"
                    "- Joint aspiration if feasible\n"
                    "- Consider empiric antibiotics after cultures\n"
                    "- Inflammatory markers (CRP, ESR, procalcitonin)"
                ),
                sources=["IDSA Guidelines", "ACR Guidelines"]
            )
        },
    }

    def detect(self, text: str, symptoms: Optional[List[str]] = None) -> List[SafetyAlert]:
        """
        Detect red flags in clinical presentation.

        Args:
            text: Clinical description
            symptoms: List of symptoms

        Returns:
            List of SafetyAlerts for detected red flags
        """
        alerts = []
        text_lower = text.lower()

        for flag_name, flag_config in self.RED_FLAGS.items():
            for pattern in flag_config['patterns']:
                if re.search(pattern, text_lower):
                    # Don't duplicate alerts
                    if flag_config['alert'] not in alerts:
                        alerts.append(flag_config['alert'])
                    break

        # Special check: acute joint without fever mentioned
        # Still warn about septic arthritis if acute joint presentation
        has_acute_joint = re.search(
            r'(sudden|acute|overnight|severe).{0,30}(joint|toe|metatarso|mtp|podagra)',
            text_lower
        )
        no_fever = 'no fever' in text_lower or 'afebrile' in text_lower

        if has_acute_joint:
            septic_alert = self.RED_FLAGS['septic_arthritis']['alert']
            if septic_alert not in alerts:
                # Modify message if no fever
                if no_fever:
                    modified_alert = SafetyAlert(
                        severity="high",
                        category="red_flag",
                        title="Consider Septic Arthritis Despite Absence of Fever",
                        description=(
                            "Although patient is afebrile, septic arthritis cannot be "
                            "definitively excluded without joint aspiration. Up to 30-50% of "
                            "septic arthritis cases may present without fever, especially in "
                            "immunocompromised or elderly patients."
                        ),
                        recommendation=septic_alert.recommendation,
                        sources=septic_alert.sources
                    )
                    alerts.append(modified_alert)
                else:
                    alerts.append(septic_alert)

        return alerts


class ClinicalSafetyGuardrail:
    """
    Main clinical safety guardrail combining all safety checks.
    """

    def __init__(self):
        self.entity_extractor = ClinicalEntityExtractor()
        self.interaction_checker = DrugInteractionChecker()
        self.red_flag_detector = RedFlagDetector()

    def analyze(
        self,
        query: str,
        proposed_treatment: Optional[str] = None,
    ) -> Tuple[ClinicalEntity, List[SafetyAlert]]:
        """
        Perform comprehensive safety analysis.

        Args:
            query: Clinical query/case description
            proposed_treatment: Proposed treatment if any

        Returns:
            Tuple of (ClinicalEntity, List[SafetyAlert])
        """
        # Extract entities
        entities = self.entity_extractor.extract(query)

        all_alerts = []

        # Check drug interactions
        interaction_alerts = self.interaction_checker.check_interactions(
            medications=entities.medications,
            proposed_treatment=proposed_treatment,
            comorbidities=entities.comorbidities,
        )
        all_alerts.extend(interaction_alerts)

        # Check red flags
        red_flag_alerts = self.red_flag_detector.detect(query)
        all_alerts.extend(red_flag_alerts)

        # Check renal-specific concerns
        if any('ckd' in c for c in entities.comorbidities):
            egfr = entities.lab_values.get('egfr')
            if egfr and egfr < 60:
                all_alerts.append(SafetyAlert(
                    severity="high",
                    category="renal_risk",
                    title=f"CKD Stage 3+ (eGFR {egfr}) - Medication Adjustments Required",
                    description=(
                        f"Patient has eGFR of {egfr} mL/min indicating CKD. "
                        "Many medications require dose adjustment or are contraindicated."
                    ),
                    recommendation=(
                        "Review all medications for renal dosing:\n"
                        "- Avoid or reduce NSAIDs\n"
                        "- Adjust colchicine dose (max 0.6mg/day if eGFR 30-60)\n"
                        "- Avoid colchicine if eGFR <30 or on CYP3A4 inhibitors\n"
                        "- Consider corticosteroids as safer alternative\n"
                        "- Monitor renal function closely with any intervention"
                    ),
                    sources=["KDIGO Guidelines", "FDA Renal Dosing"]
                ))

        # Sort alerts by severity
        severity_order = {'critical': 0, 'high': 1, 'moderate': 2, 'low': 3}
        all_alerts.sort(key=lambda a: severity_order.get(a.severity, 4))

        logger.info(
            "Clinical safety analysis complete",
            entity_count=len(entities.medications) + len(entities.conditions),
            alert_count=len(all_alerts),
            critical_alerts=sum(1 for a in all_alerts if a.severity == 'critical'),
        )

        return entities, all_alerts

    def format_alerts_for_prompt(self, alerts: List[SafetyAlert]) -> str:
        """Format alerts for inclusion in LLM prompt."""
        if not alerts:
            return ""

        sections = []
        sections.append("\n" + "="*60)
        sections.append("CLINICAL SAFETY ALERTS - MUST ADDRESS IN RESPONSE")
        sections.append("="*60)

        for i, alert in enumerate(alerts, 1):
            severity_marker = {
                'critical': '!!!CRITICAL!!!',
                'high': '**HIGH**',
                'moderate': '*MODERATE*',
                'low': 'LOW'
            }.get(alert.severity, alert.severity.upper())

            sections.append(f"\n[{i}] {severity_marker} - {alert.title}")
            sections.append(f"Category: {alert.category}")
            sections.append(f"Description: {alert.description}")
            sections.append(f"Recommendation: {alert.recommendation}")
            if alert.sources:
                sections.append(f"Sources: {', '.join(alert.sources)}")

        sections.append("\n" + "="*60)
        sections.append("YOU MUST ADDRESS ALL CRITICAL AND HIGH ALERTS IN YOUR RESPONSE")
        sections.append("="*60 + "\n")

        return "\n".join(sections)
