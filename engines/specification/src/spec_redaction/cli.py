"""
Command-line interface for the specification redaction system.
"""
import click
import logging
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from logging.handlers import QueueHandler, QueueListener
from pathlib import Path
from .concurrency import configure_process_lock
from .pipeline import run_pipeline
from .pipeline import RedactionPipeline
from .review.session import ReviewSession, ReviewSessionError
from .review.quarantine import prepare_release_report, release_quarantined_report

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class _BatchFileFormatter(logging.Formatter):
    def __init__(self, formatter, label):
        super().__init__()
        self.formatter = formatter or logging.Formatter()
        self.label = label

    def format(self, record):
        return f"[{self.label}] {self.formatter.format(record)}"


@contextmanager
def _batch_file_logging(input_pdf, index, total):
    handlers = [(handler, handler.formatter) for handler in logging.getLogger().handlers]
    try:
        for handler, formatter in handlers:
            handler.setFormatter(
                _BatchFileFormatter(formatter, f"{index}/{total}: {input_pdf.name}")
            )
        yield
    finally:
        for handler, formatter in handlers:
            handler.setFormatter(formatter)


def _initialize_batch_worker(state_lock, log_queue, verbose, api_retry_until=None):
    configure_process_lock(state_lock, api_retry_until)
    root = logging.getLogger()
    root.handlers = [QueueHandler(log_queue)]
    root.setLevel(logging.DEBUG if verbose else logging.INFO)


def _process_batch_pdf(
    input_pdf, output_pdf, mode, config_dir, verbose, no_cache, index, total,
    redaction_style=None, visual_llm=False,
):
    with _batch_file_logging(input_pdf, index, total):
        logger.info("Processing %s -> %s", input_pdf, output_pdf)
        try:
            result = run_pipeline(
                input_pdf=str(input_pdf), output_pdf=str(output_pdf),
                mode=mode, config_dir=config_dir, verbose=verbose,
                use_cache=not no_cache,
                **({'redaction_style': redaction_style} if redaction_style else {}),
                **({'visual_llm': True} if visual_llm else {}),
            )
            if result.get("cost_tracking_error"):
                logger.warning(
                    "Redaction continued for %s, but LLM usage was not saved: %s",
                    input_pdf, result["cost_tracking_error"],
                )
        except Exception as exc:
            logger.exception("Unhandled failure while processing %s", input_pdf)
            return {"success": False, "errors": [str(exc)]}

        if result.get("success"):
            if result.get("pending_review"):
                logger.info("HITL review session prepared: %s", result.get("session_dir"))
                logger.info(
                    'Review the session, then run: python -m spec_redaction.cli finalize "%s"',
                    result.get("session_dir"),
                )
            else:
                logger.info("Completed %s", input_pdf.name)
        else:
            logger.error("Failed %s: %s", input_pdf.name, result.get("errors"))
        return {
            "success": bool(result.get("success")),
            "errors": result.get("errors") or ["Redaction process failed"],
            "pending_review": bool(result.get("pending_review")),
            "visual_llm": bool(result.get("visual_llm", visual_llm)),
            "session_dir": result.get("session_dir"),
            "candidate_csv_path": result.get("candidate_csv_path"),
            "candidate_csv_error": result.get("candidate_csv_error"),
            "pseudonym_csv_path": result.get("pseudonym_csv_path"),
            "pseudonym_csv_error": result.get("pseudonym_csv_error"),
            "failed_stage": result.get("failed_stage"),
            "outcome": result.get("outcome"),
            "failure_report_path": result.get("failure_report_path"),
            "failure_report_error": result.get("failure_report_error"),
        }


def _parallel_batch_results(jobs, workers, verbose):
    context = multiprocessing.get_context("spawn")
    state_lock = context.RLock()
    api_retry_until = context.Value('d', 0.0)
    log_queue = context.Queue()
    listener = QueueListener(log_queue, *logging.getLogger().handlers, respect_handler_level=True)
    listener.start()
    try:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)), mp_context=context,
            initializer=_initialize_batch_worker,
            initargs=(state_lock, log_queue, verbose, api_retry_until),
        ) as executor:
            futures = {
                executor.submit(_process_batch_pdf, *job): job[0]
                for job in jobs
            }
            for future in as_completed(futures):
                input_pdf = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    logger.exception("Worker failed while processing %s", input_pdf)
                    result = {"success": False, "errors": [str(exc)]}
                yield input_pdf, result
    finally:
        listener.stop()
        log_queue.close()
        log_queue.join_thread()


@click.group()
@click.version_option(version='0.1.0')
def cli():
    """Construction specification redaction system."""
    pass


@cli.command()
@click.argument('input_pdf', type=click.Path(exists=True))
@click.argument('output_pdf', type=click.Path())
@click.option(
    '--mode',
    type=click.Choice(['hitl', 'autonomous']),
    default='hitl',
    help='Processing mode: hitl (human-in-the-loop) or autonomous'
)
@click.option(
    '--config-dir',
    type=click.Path(exists=True),
    default='configs',
    help='Directory containing configuration files'
)
@click.option(
    '--verbose',
    is_flag=True,
    help='Enable verbose logging'
)
@click.option(
    '--no-cache',
    is_flag=True,
    help='Disable profile and LLM response caches for this run'
)
@click.option(
    '--workers', type=click.IntRange(1, 61), default=1, show_default=True,
    help='Maximum PDFs processed concurrently for directory input',
)
@click.option(
    '--redact', 'redaction_style', type=click.Choice(['blackout']), default=None,
    help='Autonomous only: use black boxes for all sensitive findings.',
)
@click.option(
    '--visual_LLM', '--visual-llm', 'visual_llm', type=click.Choice(['on', 'off'], case_sensitive=False),
    default='off', show_default=True,
    help='Opt in to graphical identity detection/removal and source/output visual LLM review.',
)
def redact(
    input_pdf, output_pdf, mode, config_dir, verbose, no_cache, workers=1,
    redaction_style=None, visual_llm='off',
):
    """Redact one PDF, or every PDF in an input directory."""
    if redaction_style and mode != 'autonomous':
        raise click.UsageError('--redact blackout is only available with --mode autonomous')
    if Path(input_pdf).is_dir():
        output_dir = Path(output_pdf)
        if output_dir.exists() and not output_dir.is_dir():
            raise click.ClickException(
                "Directory input requires an output directory."
            )

        return click.get_current_context().invoke(
            batch,
            input_dir=Path(input_pdf),
            output_dir=output_dir,
            mode=mode,
            config_dir=config_dir,
            verbose=verbose,
            no_cache=no_cache,
            workers=workers,
            redaction_style=redaction_style,
            visual_llm=visual_llm,
        )

    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if workers > 1:
        logger.info("--workers applies to folders; processing this PDF with one worker")
    logger.info(f"Starting redaction in {mode} mode")
    logger.info(f"Input: {input_pdf}")
    logger.info(f"Output: {output_pdf}")

    result = run_pipeline(
        input_pdf=input_pdf,
        output_pdf=output_pdf,
        mode=mode,
        config_dir=config_dir,
        verbose=verbose,
        use_cache=not no_cache,
        **({'redaction_style': redaction_style} if redaction_style else {}),
        **({'visual_llm': True} if visual_llm == 'on' else {}),
    )

    if result.get("cost_tracking_error"):
        logger.warning(
            "Redaction continued, but LLM usage was not saved: %s",
            result["cost_tracking_error"],
        )

    if result['success']:
        if result.get("pending_review"):
            logger.info(
                "HITL review session prepared: %s",
                result.get("session_dir"),
            )
            logger.info(
                "Review the session, then run: "
                "python -m spec_redaction.cli finalize "
                "\"%s\"",
                result.get("session_dir"),
            )
            return
        logger.info("Redaction completed successfully!")
        # Show some statistics
        stages = result.get('stages', {})
        if 'detection' in stages:
            det = stages['detection']
            logger.info(f"Detected {det.get('rule_count', 0)} rule-based and {det.get('llm_count', 0)} LLM-based entities")
        if 'clustering' in stages:
            logger.info(f"Clustered into {stages['clustering'].get('count', 0)} entity groups")
        if 'review' in stages:
            rev = stages['review']
            logger.info(f"Decisions: {rev.get('auto_count', 0)} auto, {rev.get('human_count', 0)} human, {rev.get('llm_autonomous_count', 0)} LLM-autonomous")
    else:
        logger.error("Redaction failed!")
        for error in result.get('errors', []):
            logger.error(f"  - {error}")
        raise click.ClickException("Redaction process failed")


@cli.command('prepare-release')
@click.argument('quarantined_pdf', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option('--original-pdf', required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option('--output-pdf', required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option('--report', type=click.Path(dir_okay=False, path_type=Path), help='New approval JSON path')
@click.option('--verification-report', type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help='Optional existing diagnostics; must name this exact quarantine file')
def prepare_release(quarantined_pdf, original_pdf, output_pdf, report, verification_report):
    """Prepare human acceptance for an existing quarantined PDF, without Azure."""
    try:
        verification = None
        if verification_report:
            verification = json.loads(verification_report.read_text(encoding='utf-8'))
            reported_path = (verification.get('quarantine_path') or verification.get('quarantine_output')) if isinstance(verification, dict) else None
            if not isinstance(reported_path, str) or Path(reported_path).resolve() != quarantined_pdf.resolve():
                raise ValueError('Verification report belongs to a different quarantine file')
        path = prepare_release_report(
            quarantined_pdf, original_pdf, output_pdf, report_path=report, verification=verification,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f'Approval report (not approved): {path}')


@cli.command('release')
@click.argument('report', type=click.Path(exists=True, dir_okay=False, path_type=Path))
def release(report):
    """Release an explicitly human-approved PDF; automated failures stay recorded."""
    try:
        result = release_quarantined_report(report)
    except (OSError, ValueError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Released with human acceptance, NOT an automated verification pass: {result['output_pdf']}")
    if result['release'].get('quarantine_copy_retained'):
        click.echo('Warning: output was released, but the quarantine copy could not be removed.')


@cli.command()
@click.argument(
    'session_dir',
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
)
@click.option(
    '--output-pdf',
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help='Optional output path overriding the path stored in the session',
)
@click.option('--config-dir', type=click.Path(exists=True), default='configs')
@click.option('--verbose', is_flag=True, help='Enable verbose logging')
def finalize(session_dir, output_pdf, config_dir, verbose):
    """Finalize a prepared HITL review session."""
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    try:
        session = ReviewSession.load(session_dir)
        metadata = session.load_metadata()
        pipeline = RedactionPipeline(config_dir=config_dir, use_cache=True)
        result = pipeline.finalize_session(
            str(session_dir),
            output_pdf=str(output_pdf) if output_pdf else None,
            verbose=verbose,
        )
    except ReviewSessionError as exc:
        raise click.ClickException(str(exc)) from exc

    if not result.get("success"):
        raise click.ClickException(
            result.get("error", "HITL finalization failed")
        )
    if result.get("cost_tracking_error"):
        logger.warning(
            "Final PDF is ready, but LLM usage was not saved: %s",
            result["cost_tracking_error"],
        )
    logger.info("HITL finalization completed: %s", result["output_pdf"])


@cli.command()
@click.argument(
    'session_dir',
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
)
@click.option('--config-dir', type=click.Path(exists=True), default='configs')
@click.option('--summary', is_flag=True, help='Print a summary instead of launching Streamlit')
def review(session_dir, config_dir, summary):
    """Open the Streamlit reviewer for a prepared HITL session."""
    try:
        session = ReviewSession.load(session_dir)
        metadata = session.load_metadata()
        clusters = session.load_clusters()
        decisions = session.load_decisions()
    except ReviewSessionError as exc:
        raise click.ClickException(str(exc)) from exc

    if summary:
        pending = [cluster for cluster in clusters if cluster.cluster_id not in decisions]
        click.echo(f"Session: {metadata['session_id']}")
        click.echo(f"Status: {metadata['status']}")
        click.echo(f"Clusters: {len(clusters)}")
        click.echo(f"Decisions: {len(decisions)}")
        click.echo(f"Pending decisions: {len(pending)}")
        return

    import subprocess
    import sys

    app_path = Path(__file__).resolve().parents[2] / "review_app" / "app.py"
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--",
        "--session",
        str(session_dir.resolve()),
        "--config-dir",
        str(Path(config_dir).resolve()),
    ]
    logger.info("Launching Streamlit review application")
    completed = subprocess.run(command, check=False)
    if completed.returncode:
        raise click.ClickException(
            f"Streamlit reviewer exited with code {completed.returncode}"
        )


@cli.command()
@click.argument(
    'input_dir',
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
)
@click.argument(
    'output_dir',
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
)
@click.option(
    '--mode',
    type=click.Choice(['hitl', 'autonomous']),
    default='hitl',
    help='Processing mode: hitl (human-in-the-loop) or autonomous',
)
@click.option(
    '--config-dir',
    type=click.Path(exists=True, file_okay=False, dir_okay=True),
    default='configs',
    help='Directory containing configuration files',
)
@click.option(
    '--verbose',
    is_flag=True,
    help='Enable verbose logging',
)
@click.option(
    '--no-cache',
    is_flag=True,
    help='Disable profile and LLM response caches for this run',
)
@click.option(
    '--workers', type=click.IntRange(1, 61), default=1, show_default=True,
    help='Maximum PDFs processed concurrently',
)
@click.option(
    '--redact', 'redaction_style', type=click.Choice(['blackout']), default=None,
    help='Autonomous only: use black boxes for all sensitive findings.',
)
@click.option(
    '--visual_LLM', '--visual-llm', 'visual_llm', type=click.Choice(['on', 'off'], case_sensitive=False),
    default='off', show_default=True,
    help='Opt in to graphical identity detection/removal and source/output visual LLM review.',
)
def batch(
    input_dir, output_dir, mode, config_dir, verbose, no_cache, workers=1,
    redaction_style=None, visual_llm='off',
):
    """Redact every PDF in INPUT_DIR into OUTPUT_DIR.

    Output names use the input stem plus ``_redacted.pdf``. Use --workers to
    process multiple PDFs concurrently; the default is sequential.
    """
    if redaction_style and mode != 'autonomous':
        raise click.UsageError('--redact blackout is only available with --mode autonomous')

    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    input_dir = input_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    input_files = sorted(
        path for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() == '.pdf'
    )

    if not input_files:
        raise click.ClickException(f"No PDF files found in {input_dir}")

    successes = []
    failures = []
    logger.info(
        "Starting batch redaction of %d PDF files in %s with %d worker(s)",
        len(input_files), input_dir, min(workers, len(input_files)),
    )
    jobs = [
        (input_pdf, output_dir / f"{input_pdf.stem}_redacted.pdf", mode,
         config_dir, verbose, no_cache, index, len(input_files))
        + ((redaction_style, True) if visual_llm == 'on' else ((redaction_style,) if redaction_style else ()))
        for index, input_pdf in enumerate(input_files, start=1)
    ]
    results = (
        ((job[0], _process_batch_pdf(*job)) for job in jobs)
        if workers == 1
        else _parallel_batch_results(jobs, workers, verbose)
    )
    for input_pdf, result in results:
        if result.get('success'):
            successes.append(input_pdf)
        else:
            errors = result.get('errors') or ['Redaction process failed']
            failures.append((input_pdf, '; '.join(str(error) for error in errors)))

    logger.info(
        "Batch redaction complete: %d succeeded, %d failed",
        len(successes),
        len(failures),
    )
    if failures:
        for input_pdf, error in failures:
            logger.error("FAILED %s: %s", input_pdf.name, error)
        raise click.ClickException(
            f"Batch redaction failed for {len(failures)} of {len(input_files)} files"
        )


@cli.command()
@click.argument('input_pdf', type=click.Path(exists=True))
def info(input_pdf):
    """Show information about a PDF file."""
    from .ingestion.extractor import extract_text_with_coordinates
    from .ingestion.metadata import MetadataScrubber
    from .ingestion.preflight import check_pdf_quality

    logger.info(f"Analyzing PDF: {input_pdf}")

    # Basic info
    doc = extract_text_with_coordinates(input_pdf)
    logger.info(f"Pages: {doc.page_count}")
    logger.info(f"Text blocks: {len(doc.text_blocks)}")
    logger.info(f"Text spans: {len(doc.spans)}")

    # Metadata info
    metadata_scrubber = MetadataScrubber()
    metadata_report = metadata_scrubber.get_metadata_report(input_pdf)
    logger.info(f"Metadata fields: {list(metadata_report.get('info_dict', {}).keys())}")
    logger.info(f"Has XMP: {metadata_report.get('has_xmp', False)}")
    logger.info(f"Annotation count: {metadata_report.get('annotation_count', 0)}")
    logger.info(f"Bookmark count: {metadata_report.get('bookmark_count', 0)}")
    logger.info(f"Embedded file count: {metadata_report.get('embedded_file_count', 0)}")

    # Quality check
    quality = check_pdf_quality(input_pdf)
    logger.info(f"Text ratio: {quality.get('text_ratio', 0):.2f}")
    logger.info(f"Is scanned: {quality.get('is_scanned', False)}")
    if quality.get('warnings'):
        logger.warning(f"Quality warnings: {quality['warnings']}")


@cli.command()
def configs():
    """Show current configuration."""
    import yaml
    from pathlib import Path

    config_dir = Path('configs')
    if not config_dir.exists():
        logger.error("Configs directory not found")
        return

    for config_file in ['policy.yaml', 'rules.yaml', 'settings.yaml']:
        config_path = config_dir / config_file
        if config_path.exists():
            logger.info(f"\n=== {config_file} ===")
            with open(config_path, 'r') as f:
                content = f.read()
                # Show first few lines
                lines = content.split('\n')[:20]
                for line in lines:
                    logger.info(line)
                if len(lines) >= 20:
                    logger.info("...")
        else:
            logger.warning(f"{config_file} not found")


if __name__ == '__main__':
    cli()