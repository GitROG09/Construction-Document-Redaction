"""
Test the pipeline in autonomous mode.
"""
import os
import sys
from src.spec_redaction.pipeline import run_pipeline

def main():
    """Run the pipeline in autonomous mode on a sample file."""
    input_file = "data/input/092900 gypsum board.pdf"
    output_file = "data/output/092900 gypsum board_REDACTED_auto.pdf"

    if not os.path.exists(input_file):
        input_file = "data/input/034500 precast architectural concrete.pdf"
        output_file = "data/output/034500 precast architectural concrete_REDACTED_auto.pdf"
        if not os.path.exists(input_file):
            input_file = "Specification_Files/Architecture_Interiors/034500 precast architectural concrete.pdf"
            output_file = "data/output/034500 precast architectural concrete_REDACTED_auto.pdf"
            if not os.path.exists(input_file):
                print("No input file found.")
                return 1

    print(f"Processing: {input_file}")
    print(f"Output: {output_file}")

    # Run in autonomous mode
    print("\n=== Running in autonomous mode ===")
    results = run_pipeline(
        input_pdf=input_file,
        output_pdf=output_file,
        mode="autonomous",
        verbose=True
    )

    if results['success']:
        print("\n✅ Pipeline completed successfully!")
        print(f"Redacted file saved to: {output_file}")

        # Show some basic stats
        stages = results.get('stages', {})
        if 'detection' in stages:
            det = stages['detection']
            print(f"Detected {det.get('rule_count', 0)} rule-based entities")
            print(f"Detected {det.get('llm_count', 0)} LLM-based entities")
        if 'clustering' in stages:
            print(f"Formed {stages['clustering'].get('count', 0)} entity clusters")
        if 'review' in stages:
            rev = stages['review']
            print(f"Made {rev.get('auto_count', 0)} automatic decisions")
            print(f"Made {rev.get('human_count', 0)} human-reviewed decisions")
            print(f"Made {rev.get('llm_autonomous_count', 0)} LLM-autonomous decisions")
    else:
        print("\n❌ Pipeline failed!")
        for error in results.get('errors', []):
            print(f"  - {error}")
        return 1

    return 0

if __name__ == "__main__":
    sys.exit(main())