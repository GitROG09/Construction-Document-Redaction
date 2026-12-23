"""Run autonomous redaction on the two specified project manuals using 2 parallel workers."""
import logging
import sys
from pathlib import Path

# Ensure workspace root is in sys.path
workspace_root = Path(__file__).parent.resolve()
if str(workspace_root) not in sys.path:
    sys.path.insert(0, str(workspace_root))

from spec_redaction.cli import _parallel_batch_results

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("batch_2_workers")

def main():
    jobs = [
        (
            Path(r"C:\Users\giteshp\OneDrive - DPR Construction\Specifications\D0-A18017-00 ARE 751 Gateway NDA Construction\Project Specs All Volumes.pdf"),
            Path(r"C:\Users\giteshp\OneDrive - DPR Construction\Specifications\D0-A18017-00 ARE 751 Gateway NDA Construction\Done\Project Specs All Volumes_redacted.pdf"),
            "autonomous",
            "configs",
            True,   # verbose
            False,  # no_cache
            1,
            2,
        ),
        (
            Path(r"C:\Users\giteshp\OneDrive - DPR Construction\Specifications\D0-A21016-00 Facebook 2021 CCT Portfolio Classic Campus Construction\FACEBOOK CLASSIC CAMPUS PROJECT MANUAL .pdf"),
            Path(r"C:\Users\giteshp\OneDrive - DPR Construction\Specifications\D0-A21016-00 Facebook 2021 CCT Portfolio Classic Campus Construction\Done\FACEBOOK CLASSIC CAMPUS PROJECT MANUAL _redacted.pdf"),
            "autonomous",
            "configs",
            True,   # verbose
            False,  # no_cache
            2,
            2,
        ),
    ]

    logger.info("Starting parallel processing of 2 files with 2 workers...")
    for job in jobs:
        logger.info("  Worker Target: %s -> %s", job[0], job[1])

    for input_pdf, result in _parallel_batch_results(jobs, workers=2, verbose=True):
        if result.get('success'):
            logger.info("SUCCESS: %s completed successfully", input_pdf.name)
        else:
            errors = result.get('errors') or ['Process failed or quarantined']
            logger.warning("RESULT for %s: %s", input_pdf.name, '; '.join(str(e) for e in errors))

if __name__ == '__main__':
    main()
