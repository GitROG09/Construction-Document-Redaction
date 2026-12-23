"""
Test script to test rule-based detection and clustering without LLM.
"""
import os
import sys
from src.spec_redaction.ingestion.extractor import extract_text_with_coordinates
from src.spec_redaction.detection.rule_detector import RuleDetector
from src.spec_redaction.clustering.clusterer import EntityClusterer
from src.spec_redaction.policy.engine import PolicyEngine
from src.spec_redaction.models.finding import EntityType

def main():
    """Test rule-based detection and clustering."""
    input_file = "data/input/092900 gypsum board.pdf"
    if not os.path.exists(input_file):
        input_file = "data/input/034500 precast architectural concrete.pdf"
        if not os.path.exists(input_file):
            input_file = "Specification_Files/Architecture_Interiors/034500 precast architectural concrete.pdf"
            if not os.path.exists(input_file):
                print("No input file found.")
                return 1

    print(f"Testing rule-based detection on: {input_file}")

    try:
        # Step 1: Extract text
        print("\n1. Extracting text from PDF...")
        document = extract_text_with_coordinates(input_file)
        print(f"   [OK] Extracted {len(document.spans)} text spans from {document.page_count} pages")

        # Step 2: Run rule-based detection
        print("\n2. Running rule-based detection...")
        rule_detector = RuleDetector("configs/rules.yaml")
        findings = rule_detector.detect(document)
        print(f"   [OK] Found {len(findings)} potential entities")

        # Show some findings
        if findings:
            print("\n   Sample findings:")
            for i, finding in enumerate(findings[:5]):  # Show first 5
                # Debug: print the type
                print(f"     Type of entity_type: {type(finding.entity_type)}")
                print(f"     Value: {finding.entity_type}")
                # Try to get value safely
                et_value = finding.entity_type.value if hasattr(finding.entity_type, 'value') else str(finding.entity_type)
                print(f"     {i+1}. [{et_value}] '{finding.entity_text}' (confidence: {finding.confidence:.2f})")
            if len(findings) > 5:
                print(f"     ... and {len(findings) - 5} more")
        else:
            print("   [WARN] No findings detected")

        # Step 3: Apply policy engine
        print("\n3. Applying policy engine...")
        policy_engine = PolicyEngine(
            policy_path="configs/policy.yaml",
            rules_path="configs/rules.yaml",
            settings_path="configs/settings.yaml"
        )

        # For testing, we'll treat all findings as rule-based (since we're not using LLM)
        rule_findings = findings
        llm_findings = []  # No LLM findings in this test

        combined_findings = policy_engine.combine_detections(rule_findings, llm_findings)
        print(f"   [OK] Combined {len(combined_findings)} findings after policy application")

        # Step 4: Cluster findings
        print("\n4. Clustering similar entities...")
        clusterer = EntityClusterer(similarity_threshold=0.85)
        clusters = clusterer.cluster_findings(combined_findings)
        print(f"   [OK] Formed {len(clusters)} entity clusters")

        # Show some clusters
        if clusters:
            print("\n   Sample clusters:")
            for i, cluster in enumerate(clusters[:5]):  # Show first 5
                et_value = cluster.entity_type.value if hasattr(cluster.entity_type, 'value') else str(cluster.entity_type)
                print(f"     {i+1}. [{et_value}] '{cluster.canonical_text}'")
                print(f"         Variants: {cluster.variants[:3]}{'...' if len(cluster.variants) > 3 else ''}")
                print(f"         Occurrences: {cluster.total_occurrences} on pages {cluster.pages[:5]}{'...' if len(cluster.pages) > 5 else ''}")
                pa_value = cluster.proposed_action.value if hasattr(cluster.proposed_action, 'value') else str(cluster.proposed_action)
                print(f"         Proposed action: {pa_value} (confidence: {cluster.confidence:.2f})")
                if cluster.reason:
                    print(f"         Reason: {cluster.reason}")
                print()
            if len(clusters) > 5:
                print(f"     ... and {len(clusters) - 5} more clusters")
        else:
            print("   [WARN] No clusters formed")

        # Step 5: Test pseudonymizer
        print("\n5. Testing pseudonymizer...")
        from src.spec_redaction.pseudonymize.mapper import Pseudonymizer
        pseudonymizer = Pseudonymizer()

        if clusters:
            test_cluster = clusters[0]
            et = test_cluster.entity_type
            pseudonym = pseudonymizer.get_pseudonym(test_cluster.canonical_text, et)
            print(f"   [OK] Pseudonym for '{test_cluster.canonical_text}': '{pseudonym}'")

            # Test consistency
            pseudonym2 = pseudonymizer.get_pseudonym(test_cluster.canonical_text, et)
            print(f"   [OK] Consistent pseudonym: '{pseudonym2}' (same: {pseudonym == pseudonym2})")

            # Test reverse lookup
            real_name = pseudonymizer.get_real_name(pseudonym)
            print(f"   [OK] Reverse lookup: '{pseudonym}' -> '{real_name}' (correct: {real_name == test_cluster.canonical_text})")

        print("\n[OK] All tests completed successfully!")
        return 0

    except Exception as e:
        print(f"\n[ERROR] Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())