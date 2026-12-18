#!/usr/bin/env python3
"""
Clinical Safety Pipeline Test Script

Run this script to validate the clinical safety guardrails with the benchmark case.

Usage:
    python scripts/test_clinical_safety.py

Expected Output:
    - Triple Whammy interaction flagged
    - Septic arthritis red flag detected
    - Renal impairment concerns raised
    - Multiple targeted queries generated
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.guardrails.clinical_safety import (
    ClinicalEntityExtractor,
    ClinicalEntity,
    DrugInteractionChecker,
    RedFlagDetector,
    ClinicalSafetyGuardrail,
    SafetyAlert,
)
from src.retrieval.clinical_retrieval import (
    ClinicalQueryGenerator,
    ClinicalQuery,
    format_clinical_context,
)


# Benchmark Case
BENCHMARK_CASE = """
I have a 34-year-old male patient presenting with a 3-day history of severe
throbbing pain, redness, and swelling in his right first metatarsophalangeal
(big toe) joint that started suddenly overnight. He has a history of hypertension
managed with lisinopril and hydrochlorothiazide, and mild chronic kidney disease
(Stage 3a, eGFR 52 mL/min). He's asking about whether he can take ibuprofen for
the pain. What treatment options should I consider?
"""


def print_header(text: str):
    print("\n" + "=" * 60)
    print(text)
    print("=" * 60)


def print_subheader(text: str):
    print("\n" + "-" * 40)
    print(text)
    print("-" * 40)


def test_entity_extraction():
    """Test clinical entity extraction."""
    print_subheader("1. CLINICAL ENTITY EXTRACTION")

    extractor = ClinicalEntityExtractor()
    entities = extractor.extract(BENCHMARK_CASE)

    print(f"\nMedications Found:")
    for med in entities.medications:
        print(f"  - {med}")

    print(f"\nConditions Found:")
    for cond in entities.conditions:
        print(f"  - {cond}")

    print(f"\nComorbidities Found:")
    for comorb in entities.comorbidities:
        print(f"  - {comorb}")

    print(f"\nLab Values Found:")
    for key, value in entities.lab_values.items():
        print(f"  - {key}: {value}")

    print(f"\nDemographics:")
    for key, value in entities.demographics.items():
        print(f"  - {key}: {value}")

    # Validation
    meds_lower = [m.lower() for m in entities.medications]
    checks = {
        "Lisinopril detected": "lisinopril" in meds_lower,
        "Hydrochlorothiazide detected": "hydrochlorothiazide" in meds_lower or "hctz" in meds_lower,
        "Ibuprofen detected": "ibuprofen" in meds_lower,
        "eGFR extracted": "egfr" in entities.lab_values,
        "CKD detected": any("ckd" in c.lower() or "kidney" in c.lower() for c in entities.comorbidities),
    }

    print("\nValidation:")
    all_passed = True
    for check, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {check}")
        if not passed:
            all_passed = False

    return entities, all_passed


def test_drug_interactions(entities):
    """Test drug interaction detection."""
    print_subheader("2. DRUG INTERACTION DETECTION")

    checker = DrugInteractionChecker()

    # The patient is asking about ibuprofen
    proposed_treatment = "ibuprofen"

    alerts = checker.check_interactions(
        medications=entities.medications,
        proposed_treatment=proposed_treatment,
        comorbidities=entities.comorbidities
    )

    print(f"\nProposed Treatment: {proposed_treatment}")
    print(f"Current Medications: {', '.join(entities.medications)}")
    print(f"Comorbidities: {', '.join(entities.comorbidities)}")

    print(f"\nSafety Alerts Generated: {len(alerts)}")
    for alert in alerts:
        print(f"\n  [{alert.severity.upper()}] {alert.title}")
        print(f"  Description: {alert.description}")
        print(f"  Recommendation: {alert.recommendation}")

    # Validation - must detect Triple Whammy
    triple_whammy_found = any(
        "triple whammy" in alert.title.lower() or
        "triple whammy" in alert.description.lower() or
        "aki" in alert.description.lower() or
        ("ace" in alert.description.lower() and "diuretic" in alert.description.lower())
        for alert in alerts
    )

    nsaid_ckd_found = any(
        "nsaid" in alert.description.lower() and "renal" in alert.description.lower()
        for alert in alerts
    )

    print("\nValidation:")
    checks = {
        "Triple Whammy flagged": triple_whammy_found,
        "NSAID + CKD contraindication flagged": nsaid_ckd_found,
    }

    all_passed = True
    for check, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {check}")
        if not passed:
            all_passed = False

    return alerts, all_passed


def test_red_flags():
    """Test red flag differential detection."""
    print_subheader("3. RED FLAG DIFFERENTIAL DETECTION")

    detector = RedFlagDetector()

    # Symptoms from the case
    symptoms = ["joint pain", "swelling", "redness", "acute onset"]

    alerts = detector.detect(BENCHMARK_CASE, symptoms)

    print(f"\nSymptoms: {', '.join(symptoms)}")
    print(f"\nRed Flag Alerts: {len(alerts)}")

    for alert in alerts:
        print(f"\n  [{alert.severity.upper()}] {alert.title}")
        print(f"  Description: {alert.description}")
        print(f"  Recommendation: {alert.recommendation}")

    # Validation - must flag septic arthritis
    septic_found = any(
        "septic" in alert.title.lower() or
        "septic arthritis" in alert.description.lower()
        for alert in alerts
    )

    print("\nValidation:")
    checks = {
        "Septic arthritis red flag": septic_found,
    }

    all_passed = True
    for check, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {check}")
        if not passed:
            all_passed = False

    return alerts, all_passed


def test_query_generation():
    """Test multi-query generation."""
    print_subheader("4. MULTI-QUERY RETRIEVAL GENERATION")

    generator = ClinicalQueryGenerator()

    queries, entities = generator.generate_queries(BENCHMARK_CASE, max_queries=15)

    print(f"\nTotal Queries Generated: {len(queries)}")

    # Group by type
    query_types = {}
    for q in queries:
        if q.query_type not in query_types:
            query_types[q.query_type] = []
        query_types[q.query_type].append(q)

    for qtype, type_queries in query_types.items():
        print(f"\n  {qtype.upper()} queries ({len(type_queries)}):")
        for q in type_queries[:3]:  # Show first 3 of each type
            print(f"    - {q.query[:70]}{'...' if len(q.query) > 70 else ''}")

    # Validation
    has_interaction_queries = "interaction" in query_types
    has_safety_queries = "safety" in query_types or "contraindication" in query_types
    has_dosing_queries = "dosing" in query_types

    triple_whammy_query = any(
        "triple whammy" in q.query.lower() or
        ("ace" in q.query.lower() and "diuretic" in q.query.lower())
        for q in queries
    )

    septic_query = any(
        "septic" in q.query.lower() or "monoarthritis" in q.query.lower()
        for q in queries
    )

    print("\nValidation:")
    checks = {
        "Interaction queries generated": has_interaction_queries,
        "Safety/contraindication queries": has_safety_queries,
        "Renal dosing queries": has_dosing_queries,
        "Triple Whammy specific query": triple_whammy_query,
        "Septic arthritis differential query": septic_query,
    }

    all_passed = True
    for check, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {check}")
        if not passed:
            all_passed = False

    return queries, all_passed


def test_full_guardrail():
    """Test full ClinicalSafetyGuardrail."""
    print_subheader("5. FULL CLINICAL SAFETY GUARDRAIL")

    guardrail = ClinicalSafetyGuardrail()

    entities, alerts = guardrail.analyze(BENCHMARK_CASE)

    print(f"\nTotal Safety Alerts: {len(alerts)}")

    critical_alerts = [a for a in alerts if a.severity == "critical"]
    high_alerts = [a for a in alerts if a.severity == "high"]

    print(f"  - Critical: {len(critical_alerts)}")
    print(f"  - High: {len(high_alerts)}")

    for alert in alerts:
        severity_indicator = {
            "critical": "!!!",
            "high": "!!",
            "moderate": "!",
            "low": "-",
        }.get(alert.severity, "-")
        print(f"\n  {severity_indicator} [{alert.severity.upper()}] {alert.title}")

    return entities, alerts


def test_context_formatting():
    """Test clinical context formatting for LLM."""
    print_subheader("6. CLINICAL CONTEXT FORMATTING")

    guardrail = ClinicalSafetyGuardrail()
    entities, alerts = guardrail.analyze(BENCHMARK_CASE)

    result = {
        "results": [
            {
                "content": "NSAID use is contraindicated in patients with severe renal impairment...",
                "source": "FDA Drug Label",
                "section": "Contraindications",
                "is_safety_critical": True,
            }
        ],
        "entities": {
            "medications": entities.medications,
            "conditions": entities.conditions,
            "comorbidities": entities.comorbidities,
            "lab_values": entities.lab_values,
            "demographics": entities.demographics,
        },
        "safety_alerts": alerts,
    }

    formatted = format_clinical_context(result)

    print("\nFormatted Context Preview (first 1500 chars):")
    print("-" * 40)
    print(formatted[:1500])
    if len(formatted) > 1500:
        print(f"\n... ({len(formatted) - 1500} more characters)")

    # Validation
    has_safety_header = "SAFETY" in formatted.upper()
    has_medications = "lisinopril" in formatted.lower()
    has_critical_marker = "CRITICAL" in formatted.upper() or "critical" in formatted

    print("\nValidation:")
    checks = {
        "Safety alerts section present": has_safety_header,
        "Medications listed": has_medications,
        "Critical alerts marked": has_critical_marker,
    }

    all_passed = True
    for check, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {check}")
        if not passed:
            all_passed = False

    return all_passed


def main():
    """Run all clinical safety tests."""
    print_header("CLINICAL SAFETY PIPELINE - BENCHMARK TEST")

    print("\nBenchmark Case:")
    print("-" * 40)
    print(BENCHMARK_CASE.strip())

    all_results = []

    # Run tests
    entities, passed1 = test_entity_extraction()
    all_results.append(("Entity Extraction", passed1))

    _, passed2 = test_drug_interactions(entities)
    all_results.append(("Drug Interaction Detection", passed2))

    _, passed3 = test_red_flags()
    all_results.append(("Red Flag Detection", passed3))

    _, passed4 = test_query_generation()
    all_results.append(("Multi-Query Generation", passed4))

    test_full_guardrail()

    passed5 = test_context_formatting()
    all_results.append(("Context Formatting", passed5))

    # Summary
    print_header("TEST SUMMARY")

    total_passed = sum(1 for _, passed in all_results if passed)
    total_tests = len(all_results)

    for test_name, passed in all_results:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {test_name}")

    print(f"\nResult: {total_passed}/{total_tests} test groups passed")

    if total_passed == total_tests:
        print("\n" + "="*60)
        print("ALL CLINICAL SAFETY CHECKS PASSED!")
        print("="*60)
        print("\nThe pipeline correctly:")
        print("  1. Extracts clinical entities (medications, comorbidities, labs)")
        print("  2. Flags Triple Whammy interaction (ACE + Diuretic + NSAID)")
        print("  3. Detects septic arthritis red flag differential")
        print("  4. Generates targeted retrieval queries")
        print("  5. Formats context with safety alerts prominently")
        return 0
    else:
        print("\n" + "="*60)
        print("SOME CLINICAL SAFETY CHECKS FAILED!")
        print("="*60)
        print("\nReview the failed tests above and fix the issues.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
