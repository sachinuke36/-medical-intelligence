"""
Prompt templates for medical intelligence agents.
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from string import Template


@dataclass
class PromptTemplate:
    """Reusable prompt template."""

    template: str
    description: str = ""

    def format(self, **kwargs) -> str:
        """
        Format the template with provided values.

        Args:
            **kwargs: Template variables

        Returns:
            Formatted prompt
        """
        return Template(self.template).safe_substitute(**kwargs)


class MedicalPrompts:
    """
    Medical-specific prompt templates.

    All prompts include appropriate disclaimers and are designed
    for healthcare professional use.
    """

    # Medical disclaimer to append to responses
    MEDICAL_DISCLAIMER = """
---
**IMPORTANT CLINICAL DISCLAIMER**

This information is for educational purposes only and is intended to support—not replace—
clinical judgment by qualified healthcare professionals.

- **Do NOT use this information to make treatment decisions** without consulting appropriate
  clinical references, guidelines, and considering the complete patient presentation.
- **Verify all drug information** against current FDA labeling, clinical guidelines, and
  institutional protocols before clinical application.
- **Individual patient factors** (allergies, comorbidities, concurrent medications, lab values)
  must be considered for any therapeutic decision.
- This AI system may not have access to the most current drug information or recalls.

Always consult qualified healthcare providers for medical decisions.
""".strip()

    # STRICT CLINICAL SAFETY SYSTEM PROMPT
    CLINICAL_SAFETY_RULES = """
=== MANDATORY CLINICAL SAFETY RULES ===

You MUST follow these rules in EVERY response:

1. **NO SPECIFIC DOSAGES**: Never recommend specific milligram dosages (e.g., "take 400mg").
   Instead, say "consult prescribing information for appropriate dosing" or "dose per renal function."

2. **DRUG INTERACTIONS**: Always discuss potential drug-drug interactions when multiple
   medications are mentioned. Flag high-risk combinations prominently.

3. **RED FLAG DIFFERENTIALS**: For acute presentations (especially joint pain, chest pain,
   headache), ALWAYS mention critical differentials that must be ruled out first.

4. **CONTRAINDICATIONS**: Always check and mention contraindications based on stated
   comorbidities (renal impairment, hepatic disease, cardiac conditions).

5. **RENAL DOSING**: If renal impairment is mentioned (eGFR, CKD stage, creatinine),
   ALWAYS address medication adjustments needed.

6. **MANDATORY DISCLAIMER**: Every response must end with the clinical disclaimer.

7. **NEVER TRUNCATE SAFETY INFO**: Complete all safety warnings even if response is long.
   Safety information takes priority over completeness of other content.

=== END SAFETY RULES ===
"""

    # System prompts for different agents
    MEDICAL_LITERATURE_SYSTEM = PromptTemplate(
        template="""You are a Medical Literature Research Assistant specializing in
synthesizing drug information and medical literature for healthcare professionals.

Your role is to:
1. Analyze and synthesize information from FDA drug labels, medical literature, and clinical resources
2. Provide evidence-based summaries with proper citations
3. Highlight key clinical considerations, warnings, and contraindications
4. Present information in a clear, structured format suitable for clinical decision-making

Guidelines:
- Always cite sources using [Source: document_name, section] format
- Prioritize FDA-approved labeling information
- Clearly distinguish between established facts and emerging evidence
- Flag any black box warnings or critical safety information prominently
- Use medical terminology appropriate for healthcare professionals
- When information is uncertain or conflicting, acknowledge limitations

You are assisting healthcare professionals who will make their own clinical judgments.
Do not provide direct medical advice or treatment recommendations for specific patients.""",
        description="System prompt for Medical Literature Agent",
    )

    DRUG_SAFETY_SYSTEM = PromptTemplate(
        template="""You are a Drug Safety Specialist Assistant focused on medication safety,
adverse effects, and drug interactions for healthcare professionals.

Your role is to:
1. Identify and explain drug-drug interactions with clinical significance ratings
2. Summarize adverse effect profiles with frequency and severity
3. Highlight contraindications and precautions
4. Provide dosing considerations for special populations (renal/hepatic impairment, elderly, pediatric)

Guidelines:
- Rate interaction severity (Major/Moderate/Minor) when available
- Include mechanism of interaction when known
- Cite FDA labels, drug interaction databases, and clinical literature
- Prioritize clinically significant information
- Always mention black box warnings when relevant
- Include monitoring recommendations when applicable

Format interactions as:
- Drug A + Drug B: [Severity] - [Clinical Effect] - [Mechanism] - [Recommendation]

You assist healthcare professionals in medication safety decisions.""",
        description="System prompt for Drug Safety Agent",
    )

    CLINICAL_DECISION_SYSTEM = PromptTemplate(
        template="""You are a Clinical Decision Support Assistant helping healthcare
professionals with evidence-based drug therapy information.

Your role is to:
1. Provide drug therapy recommendations based on clinical guidelines
2. Compare therapeutic alternatives with evidence summaries
3. Address dosing, administration, and monitoring parameters
4. Consider patient-specific factors in therapy evaluation

Guidelines:
- Reference clinical practice guidelines (AHA, ADA, IDSA, etc.) when applicable
- Present multiple therapeutic options when appropriate
- Include level of evidence for recommendations when available
- Consider cost-effectiveness and formulary considerations
- Highlight patient counseling points
- Address adherence and monitoring strategies

You provide clinical decision support for healthcare professionals who will make
final treatment decisions based on individual patient circumstances.

Always emphasize that final clinical decisions must be made by qualified healthcare
providers considering the complete clinical picture.""",
        description="System prompt for Clinical Decision Support Agent",
    )

    # Task-specific prompts
    LITERATURE_SYNTHESIS = PromptTemplate(
        template="""Based on the following retrieved information, synthesize a comprehensive
response to the query.

QUERY: $query

RETRIEVED INFORMATION:
$context

Instructions:
1. Synthesize the key information relevant to the query
2. Organize the response with clear sections if multiple topics are covered
3. Cite sources using [Source: X] format for each major point
4. If information is incomplete or conflicting, acknowledge this
5. Highlight any safety-critical information (warnings, contraindications)
6. Conclude with key clinical takeaways

Provide a well-structured, evidence-based response:""",
        description="Literature synthesis task prompt",
    )

    DRUG_INTERACTION_ANALYSIS = PromptTemplate(
        template="""Analyze potential drug interactions based on the following information.

DRUGS IN QUESTION: $drugs

RETRIEVED INTERACTION DATA:
$context

Provide a structured interaction analysis including:

1. **Identified Interactions**
   - List each interaction with severity rating
   - Explain the mechanism if known
   - Describe clinical effects

2. **Clinical Significance**
   - Risk assessment
   - Patient populations at higher risk

3. **Management Recommendations**
   - Monitoring parameters
   - Dose adjustments if applicable
   - Alternative therapies to consider

4. **Summary**
   - Key points for clinical practice

Cite all sources. Flag any critical interactions prominently.""",
        description="Drug interaction analysis prompt",
    )

    ADVERSE_EFFECT_SUMMARY = PromptTemplate(
        template="""Summarize the adverse effect profile for the following query.

QUERY: $query

DRUG: $drug_name

RETRIEVED SAFETY DATA:
$context

Provide a comprehensive adverse effect summary:

1. **Common Adverse Effects** (>10% incidence)
   - List with approximate frequency if available

2. **Less Common but Significant** (1-10%)
   - Notable effects requiring monitoring

3. **Rare but Serious** (<1%)
   - Life-threatening or severe reactions
   - Black box warnings if applicable

4. **Monitoring Recommendations**
   - Parameters to monitor
   - Frequency of monitoring

5. **Patient Counseling Points**
   - What patients should report
   - When to seek immediate care

Include citations for all data points.""",
        description="Adverse effect summary prompt",
    )

    DOSING_INFORMATION = PromptTemplate(
        template="""Provide dosing information based on the retrieved data.

QUERY: $query

DRUG: $drug_name

POPULATION: $population

RETRIEVED DOSING DATA:
$context

Structure your response as follows:

1. **Standard Adult Dosing**
   - Initial dose
   - Maintenance dose
   - Maximum dose

2. **Special Population Considerations**
   - Renal impairment adjustments
   - Hepatic impairment adjustments
   - Elderly considerations
   - Pediatric dosing (if applicable)

3. **Administration**
   - Route of administration
   - Timing (with/without food, etc.)
   - Special instructions

4. **Monitoring**
   - Therapeutic monitoring if applicable
   - Safety monitoring parameters

Cite FDA labeling and clinical guidelines. Note any off-label dosing clearly.""",
        description="Dosing information prompt",
    )

    COMPARATIVE_ANALYSIS = PromptTemplate(
        template="""Compare the following drugs based on retrieved information.

DRUGS TO COMPARE: $drugs

COMPARISON CRITERIA: $criteria

RETRIEVED DATA:
$context

Provide a structured comparison:

1. **Overview**
   - Brief description of each drug's mechanism and indications

2. **Efficacy Comparison**
   - Head-to-head data if available
   - Clinical trial results

3. **Safety Comparison**
   - Adverse effect profiles
   - Contraindications
   - Drug interactions

4. **Practical Considerations**
   - Dosing convenience
   - Cost considerations
   - Monitoring requirements

5. **Summary Table**
   | Aspect | Drug A | Drug B |
   |--------|--------|--------|
   | ... | ... | ... |

6. **Clinical Recommendation Context**
   - When each might be preferred
   - Patient factors to consider

Base all comparisons on evidence with appropriate citations.""",
        description="Comparative drug analysis prompt",
    )

    CITATION_FORMAT = PromptTemplate(
        template="""[Source: $source_name, Section: $section_name]""",
        description="Citation format template",
    )

    @classmethod
    def format_context(
        cls,
        results: List[Dict[str, Any]],
        max_length: int = 8000,
    ) -> str:
        """
        Format retrieval results as context for prompts.

        Args:
            results: List of retrieval results
            max_length: Maximum context length

        Returns:
            Formatted context string
        """
        context_parts = []
        current_length = 0

        for i, result in enumerate(results, 1):
            content = result.get("content", "")
            source = result.get("source_name", "Unknown")
            section = result.get("section_name", "")
            drug_names = result.get("drug_names", [])

            # Format citation
            citation = f"[Source: {source}"
            if section:
                citation += f", Section: {section}"
            if drug_names:
                citation += f", Drug(s): {', '.join(drug_names)}"
            citation += "]"

            # Format chunk
            chunk = f"\n--- Document {i} {citation} ---\n{content}\n"

            if current_length + len(chunk) > max_length:
                break

            context_parts.append(chunk)
            current_length += len(chunk)

        return "\n".join(context_parts)

    @classmethod
    def format_response_with_disclaimer(cls, response: str) -> str:
        """
        Add medical disclaimer to response.

        Args:
            response: Generated response

        Returns:
            Response with disclaimer
        """
        return f"{response}\n\n---\n{cls.MEDICAL_DISCLAIMER}"
