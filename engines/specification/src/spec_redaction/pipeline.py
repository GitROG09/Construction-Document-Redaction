"""
Main pipeline orchestrator for the redaction system.
"""
from typing import List, Dict, Any, Optional, Tuple
from .ingestion.extractor import extract_text_with_coordinates
from .ingestion.metadata import MetadataScrubber
from .ingestion.preflight import check_pdf_quality, needs_ocr_preprocessing
from .detection.rule_detector import RuleDetector
from .detection.llm_detector import LLMDetector
from .detection.profiler import DocumentProfiler
from .detection.visual_identity import VisualIdentityDetector
from .detection.propagator import AliasPropagator
from .detection.lexicon import LearnedLexicon
from .detection.supplier_candidates import generic_technical_locations, is_common_identity_candidate
from .models.finding import Finding
from .models.cluster import EntityCluster
from .models.document import SpanCoverageIndex
from .llm.client import LLMClient
from .llm.costing import UsageCostLedger
from .policy.engine import PolicyEngine
from .clustering.clusterer import EntityClusterer
from .pseudonymize.mapper import Pseudonymizer
from .review.queue import ReviewQueue
from .review.session import ReviewSession, ReviewSessionError
from .review.quarantine import prepare_release_report
from .review.candidates import CandidateCSVReport, PseudonymCSVReport
from .apply.redactor import Redactor
from .apply.metadata_scrub import MetadataScrubber as ApplyMetadataScrubber
from .verify.verifier import Verifier
from .models.enums import (
    ActionType,
    DecisionMaker,
    DetectionSource,
    EntityType,
    PROTECTION_RANK,
    more_protective_action,
)
from .clustering.overlap import build_overlap_groups, span_keys
from .concurrency import atomic_write_text
import json
import logging
from bisect import bisect_right
import re
import yaml
import os
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime

logger = logging.getLogger(__name__)


class ConfigurationError(ValueError):
    """Raised when required redaction safety configuration is incomplete."""


class RedactionPipeline:
    """Main pipeline orchestrating the redaction process."""

    def __init__(self, config_dir: str = "configs", use_cache: bool = True):
        """
        Initialize the redaction pipeline.

        Args:
            config_dir: Directory containing configuration files
        """
        self.config_dir = config_dir
        self.use_cache = use_cache
        self._load_configurations()
        self._initialize_components()
        logger.info("RedactionPipeline initialized")

    def _load_configurations(self) -> None:
        """Load all configuration files."""
        policy_path = os.path.join(self.config_dir, "policy.yaml")
        rules_path = os.path.join(self.config_dir, "rules.yaml")
        settings_path = os.path.join(self.config_dir, "settings.yaml")

        with open(policy_path, 'r') as f:
            self.policy_config = yaml.safe_load(f)

        with open(rules_path, 'r') as f:
            self.rules_config = yaml.safe_load(f)

        with open(settings_path, 'r') as f:
            self.settings_config = yaml.safe_load(f)
        policy_entity_types = self.policy_config.get("entity_types", {})
        if not isinstance(policy_entity_types, dict):
            raise ConfigurationError("policy.yaml entity_types must be a mapping")
        flag_types = {
            entity_type
            for entity_type, config in policy_entity_types.items()
            if isinstance(config, dict)
            if config.get("action") == ActionType.FLAG.value
        }
        autonomous_actions = self.settings_config.get("safety", {}).get(
            "autonomous_actions", {}
        )
        detection_settings = self.settings_config.get("detection", {})
        lexicon_scope = detection_settings.get("learned_lexicon_scope")
        if lexicon_scope not in {None, "document", "project", "global"}:
            raise ConfigurationError(
                "detection.learned_lexicon_scope must be document, project, or global"
            )
        if (
            lexicon_scope == "project"
            and not detection_settings.get("learned_lexicon_project_id")
        ):
            raise ConfigurationError(
                "detection.learned_lexicon_project_id is required for project scope"
            )
        if not isinstance(autonomous_actions, dict):
            raise ConfigurationError(
                "settings.yaml safety.autonomous_actions must be a mapping"
            )
        missing = sorted(flag_types - set(autonomous_actions))
        invalid = sorted(
            entity_type
            for entity_type in flag_types & set(autonomous_actions)
            if autonomous_actions[entity_type]
            not in {
                ActionType.REMOVE.value,
                ActionType.PSEUDONYMIZE.value,
                ActionType.GENERALIZE.value,
            }
        )
        if missing or invalid:
            details = []
            if missing:
                details.append(f"missing fallback for: {', '.join(missing)}")
            if invalid:
                details.append(f"invalid fallback for: {', '.join(invalid)}")
            raise ConfigurationError(
                "Invalid autonomous flag-action configuration: " + "; ".join(details)
            )

    def _initialize_components(self) -> None:
        """Initialize all pipeline components."""
        # Initialize LLM client
        llm_settings = self.settings_config.get('llm', {})
        self.llm_client = LLMClient(llm_settings)
        pricing = llm_settings.get("pricing", {})
        self.usage_ledger = UsageCostLedger(
            csv_path=self.settings_config.get("paths", {}).get(
                "llm_costing_csv", "./llm_costing/usage.csv"
            ),
            pricing=pricing,
            currency=pricing.get("currency", "USD"),
        )

        # Initialize detectors
        self.rule_detector = RuleDetector(
            rules_path=os.path.join(self.config_dir, "rules.yaml"),
            rule_confidence=self.settings_config.get("detection", {}).get(
                "rule_confidence", 0.95
            ),
        )
        self.llm_detector = LLMDetector(
            llm_client=self.llm_client,
            policy_config=self.policy_config,
            max_text_length=self.settings_config.get('safety', {}).get(
                'max_text_length_per_call', 5000
            ),
            cache_dir=os.path.join(
                self.settings_config.get('paths', {}).get(
                    'intermediate_dir', './data/intermediate'
                ),
                'llm_cache',
            ),
            cache_enabled=self.use_cache,
            candidate_batch_size=self.settings_config.get("detection", {}).get("candidate_batch_size", 20),
        )
        self.profiler = DocumentProfiler(
            llm_client=self.llm_client,
            policy_config=self.policy_config,
            cache_dir=os.path.join(
                self.settings_config.get("paths", {}).get(
                    "intermediate_dir", "./data/intermediate"
                ),
                "profile_cache",
            ),
            cache_enabled=self.use_cache,
        )
        self.learned_lexicon = LearnedLexicon(
            self.settings_config.get("paths", {}).get(
                "learned_lexicon", "./data/intermediate/learned_lexicon.jsonl"
            ),
            min_support=self.settings_config.get("detection", {}).get(
                "candidate_min_support", 2
            ),
        )
        self.alias_propagator = AliasPropagator()

        # Initialize policy engine
        self.policy_engine = PolicyEngine(
            policy_path=os.path.join(self.config_dir, "policy.yaml"),
            rules_path=os.path.join(self.config_dir, "rules.yaml"),
            settings_path=os.path.join(self.config_dir, "settings.yaml")
        )

        # Initialize other components
        self.clusterer = EntityClusterer(
            similarity_threshold=self.settings_config.get('clustering', {}).get('similarity_threshold', 0.85)
        )
        self.pseudonymizer = Pseudonymizer(
            namespace_prefix=self.settings_config.get('pseudonymization', {}).get('namespace_prefix', 'Entity'),
            scope=self.settings_config.get('pseudonymization', {}).get('consistency_scope', 'project'),
            labels=self.settings_config.get('pseudonymization', {}).get('labels', {}),
            mapping_file_path=os.path.join(
                self.settings_config.get('paths', {}).get('intermediate_dir', './data/intermediate'),
                'pseudonym_mapping.json'
            )
        )
        self.review_queue = ReviewQueue(self.policy_engine)
        self.redactor = Redactor(self.pseudonymizer)
        self.metadata_scrubber = ApplyMetadataScrubber()
        self.verifier = Verifier()
        self.ingestion_metadata_scrubber = MetadataScrubber()

    def _begin_usage_tracking(self, input_pdf, mode, operation, results):
        self.llm_client.reset_usage()
        record = {
            "run_id": str(uuid.uuid4()), "input_pdf": input_pdf,
            "mode": mode, "operation": operation,
            "deployment": self.llm_client.deployment_name,
            "api_version": self.llm_client.api_version,
        }
        self._active_usage_record = record
        self.llm_client.usage_callback = lambda: self._checkpoint_usage(record, results, "in_progress")
        self._checkpoint_usage(record, results, "in_progress")
        return record

    def _checkpoint_usage(self, record, results, status):
        usage = self.llm_client.usage_snapshot()
        results["llm_usage"] = usage
        cost_record = dict(record, usage=usage,
                           success=status == "completed",
                           status=status,
                           error="; ".join(results.get("errors", [])) or results.get("error", ""))
        results["llm_cost_record"] = cost_record
        try:
            results["llm_usage_record"] = self.usage_ledger.append_run(**cost_record)
            results.pop("cost_tracking_error", None)
        except (OSError, ValueError) as exc:
            logger.error("LLM usage could not be saved for %s: %s", record["input_pdf"], exc)
            results["cost_tracking_error"] = str(exc)

    def _finish_usage_tracking(self, record, results):
        self.llm_client.usage_callback = None
        exception = sys.exc_info()[0]
        if exception and issubclass(exception, (KeyboardInterrupt, SystemExit)):
            status = "interrupted"
        elif results.get("quarantine_output"):
            status = "quarantined"
        elif results.get("pending_review"):
            status = "pending_review"
        else:
            status = "completed" if results.get("success") else "failed"
        self._checkpoint_usage(record, results, status)

    def _review_visual_identities(self, input_pdf, document, page_numbers=None, review_context=None):
        logger.info("Reviewing rendered pages for graphical identities using the configured Azure deployment")
        return VisualIdentityDetector(
            self.llm_client,
            self.settings_config.get("paths", {}).get("intermediate_dir", "data/intermediate"),
            cache_enabled=self.use_cache and (not review_context or review_context.get("purpose") == "residual_graphics"),
        ).detect(input_pdf, document, page_numbers=page_numbers, review_context=review_context)

    def _start_candidate_report(self, input_pdf, output_pdf, mode, operation, run_id, results):
        self._candidate_csv_report = None
        self._pseudonym_csv_report = None
        self._candidate_csv_results = results
        if not isinstance(run_id, str) or not run_id:
            return
        reports_dir = Path(getattr(self, "settings_config", {}).get("paths", {}).get("reports_dir", "data/reports"))
        path = reports_dir / "candidates" / f"{Path(input_pdf).stem[:100]}_candidates_{run_id}.csv"
        self._candidate_csv_report = CandidateCSVReport(
            path, input_pdf=input_pdf, output_pdf=output_pdf, run_id=run_id,
            mode=mode, operation=operation,
        )
        self._pseudonym_csv_report = PseudonymCSVReport(
            reports_dir / "mappings" / f"{Path(input_pdf).stem[:100]}_mappings_{run_id}.csv",
            input_pdf=input_pdf, output_pdf=output_pdf, run_id=run_id,
            mode=mode, operation=operation,
        )
        self._checkpoint_candidate_report()

    def _checkpoint_candidate_report(self, findings=(), *, stage="detection", kept=(), clusters=None, decisions=None, status="in_progress"):
        report = getattr(self, "_candidate_csv_report", None)
        if report is None:
            return
        results = self._candidate_csv_results
        try:
            report.add_findings(findings, stage=stage)
            report.add_kept(kept)
            if clusters is not None:
                report.add_clusters(clusters)
            if decisions is not None:
                decisions = self._output_decisions(decisions)
            results["candidate_csv_path"] = report.write(status=status, clusters=clusters, decisions=decisions)
            results.pop("candidate_csv_error", None)
        except (OSError, ValueError) as exc:
            results["candidate_csv_error"] = str(exc)
            logger.error("Candidate CSV could not be saved: %s", exc)
        self._checkpoint_pseudonym_report(status=status)

    def _checkpoint_pseudonym_report(self, *, status="in_progress"):
        report = getattr(self, "_pseudonym_csv_report", None)
        if report is None:
            return
        results = self._candidate_csv_results
        try:
            results["pseudonym_csv_path"] = report.write(status=status)
            results.pop("pseudonym_csv_error", None)
        except (OSError, ValueError) as exc:
            results["pseudonym_csv_error"] = str(exc)
            logger.error("Pseudonym mapping CSV could not be saved: %s", exc)

    def _record_pseudonym_mapping(self, cluster, pseudonym, page_number):
        report = getattr(self, "_pseudonym_csv_report", None)
        if report is None:
            return
        mapper = self.redactor.pseudonymizer
        report.record_mapping(
            cluster, pseudonym, page_number,
            original_identity=mapper.get_real_name(pseudonym) if mapper else None,
        )
        self._checkpoint_pseudonym_report()

    def _finish_candidate_report(self, results):
        exception = sys.exc_info()[0]
        if exception and issubclass(exception, (KeyboardInterrupt, SystemExit)):
            status = "interrupted"
        elif results.get("quarantine_output"):
            status = "quarantined"
        elif results.get("pending_review"):
            status = "pending_review"
        else:
            status = "completed" if results.get("success") else "failed"
        self._checkpoint_candidate_report(status=status)
        if results.get("candidate_csv_path"):
            logger.info("Sensitive candidate CSV: %s", results["candidate_csv_path"])
        if results.get("pseudonym_csv_path"):
            logger.info("Pseudonym mapping CSV: %s", results["pseudonym_csv_path"])
        self._candidate_csv_report = None
        self._pseudonym_csv_report = None

    def _save_early_failure_report(self, results, failed_stage, run_id):
        exception = sys.exc_info()[0]
        interrupted = bool(exception and issubclass(exception, (KeyboardInterrupt, SystemExit)))
        outcome = "interrupted_before_output_creation" if interrupted else "failed_before_output_creation"
        results["failed_stage"] = failed_stage
        results["outcome"] = outcome
        try:
            reports_dir = Path(self.settings_config.get("paths", {}).get("reports_dir", "data/reports"))
            report_path = reports_dir / "runs" / (
                f"{Path(results['input_pdf']).stem[:100]}_failure_{run_id or uuid.uuid4()}.json"
            )
            report = {
                "schema_version": 1, "run_id": run_id,
                "status": "interrupted" if interrupted else "failed", "outcome": outcome,
                "visual_llm": results.get("visual_llm", False),
                "failed_stage": failed_stage, "input_pdf": results["input_pdf"],
                "requested_output_pdf": results["output_pdf"],
                "output_created": False, "quarantine_output": None,
                "errors": list(results["errors"]), "recorded_stages": list(results["stages"]),
                "visual_identity": results["stages"].get("visual_identity"),
                "candidate_csv_path": results.get("candidate_csv_path"),
                "pseudonym_csv_path": results.get("pseudonym_csv_path"),
                "llm_usage": results.get("llm_usage", {}),
            }
            atomic_write_text(report_path, json.dumps(report, indent=2, ensure_ascii=True) + "\n")
            results["failure_report_path"] = str(report_path)
            logger.error("Failed before output creation (%s); diagnostic report: %s", failed_stage, report_path)
        except (OSError, ValueError, TypeError) as exc:
            results["failure_report_error"] = str(exc)
            logger.error("Early-failure diagnostic report could not be saved: %s", exc)

    def process_document(self, input_pdf: str, output_pdf: str,
                        mode: str = "hitl",  # "hitl" or "autonomous"
                        verbose: bool = False,
                        redaction_style: Optional[str] = None) -> Dict[str, Any]:
        """
        Process a single PDF document through the redaction pipeline.

        Args:
            input_pdf: Path to input PDF
            output_pdf: Path to output PDF
            mode: Processing mode - "hitl" (human-in-the-loop) or "autonomous"
            verbose: Whether to log detailed information

        Returns:
            Processing results
        """
        if redaction_style not in {None, "blackout"}:
            raise ValueError("Unsupported redaction style")
        if redaction_style and mode != "autonomous":
            raise ValueError("Blackout redaction is only available in autonomous mode")
        self.redaction_style = redaction_style
        self._required_graphic_regions = []
        self._lexicon_document = None
        self._lexicon_document_id = input_pdf

        if verbose:
            logger.setLevel(logging.DEBUG)

        results = {
            'success': False,
            'input_pdf': input_pdf,
            'output_pdf': output_pdf,
            'mode': mode,
            'visual_llm': bool(self.settings_config.get("detection", {}).get("visual_identity_enabled", False)),
            'stages': {},
            'errors': []
        }
        usage_record = self._begin_usage_tracking(input_pdf, mode, "process_document", results)
        self._start_candidate_report(input_pdf, output_pdf, mode, "process_document", usage_record.get("run_id"), results)
        active_stage = "preflight"
        application_started = False
        if results["visual_llm"]:
            logger.info("Visual LLM mode ON: text and graphic redaction with source/output visual review")
        else:
            logger.warning("Visual LLM mode OFF: text-only redaction; graphical identities are retained and not visually verified")

        try:
            # Stage 0: Pre-flight checks
            logger.info("Stage 0: Pre-flight checks")
            preflight_results = self._run_preflight(input_pdf)
            results['stages']['preflight'] = preflight_results

            if preflight_results.get('needs_ocr') and mode == "hitl":
                results['stages']['preflight']['recommendation'] = "OCR preprocessing recommended"

            # Stage 1: Ingestion and metadata handling
            logger.info("Stage 1: Ingestion and metadata handling")
            active_stage = "ingestion"
            ingestion_results = self._run_ingestion(input_pdf)
            results['stages']['ingestion'] = ingestion_results

            if not ingestion_results['success']:
                results['errors'].append("Ingestion failed")
                return results

            document = ingestion_results['document']
            self._lexicon_document = document
            self._required_graphic_regions = [span for span in document.spans if span.image_kind is not None]
            if not document.spans:
                raise RuntimeError(
                    "Document contains no extractable text; OCR is required before redaction."
                )

            # Stage 2: Detection (rules + LLM)
            logger.info("Stage 2: Entity detection")
            active_stage = "detection"
            detection_results = self._run_detection(document)
            results['stages']['detection'] = detection_results
            self._checkpoint_candidate_report(
                detection_results.get("findings", []),
                kept=detection_results.get("considered_but_kept", []),
            )
            if detection_results.get("success"):
                self._checkpoint_detected_decisions(
                    document, detection_results.get("findings", []),
                    detection_results.get("considered_but_kept", []),
                )
            if detection_results.get("success") and self.settings_config.get("detection", {}).get("visual_identity_enabled", False):
                active_stage = "visual_identity"
                visual = self._review_visual_identities(input_pdf, document)
                results["stages"]["visual_identity"] = {key: value for key, value in visual.items() if key != "findings"}
                self._checkpoint_candidate_report(visual.get("findings", []), stage="visual_identity")
                if not visual["success"]:
                    raise RuntimeError(f"Visual identity review incomplete; release blocked: {visual['failures']}")
                detection_results["findings"].extend(visual["findings"])
                self._required_graphic_regions.extend(span for finding in visual["findings"] for span in finding.spans)
                active_stage = "detection"
            if mode == "autonomous" and detection_results.get('llm_failures'):
                raise RuntimeError(
                    f"LLM detection failed for chunks: "
                    f"{detection_results['llm_failures']}"
                )
            if (
                detection_results.get('success')
                and not detection_results.get('findings')
                and not self.settings_config.get("detection", {}).get(
                    "rule_first_enabled", False
                )
            ):
                raise RuntimeError(
                    "Text-bearing document produced no findings; refusing to report success."
                )

            if not detection_results['success']:
                results['errors'].append("Detection failed")
                return results

            active_stage = "policy"
            findings = self.policy_engine.preserve_standard_references(
                detection_results['findings'],
                self.rule_detector._get_full_text(document),
                document.spans,
            )
            findings = self.policy_engine.preserve_form_labels(findings, document)
            findings = self.policy_engine.preserve_generic_technical_usage(findings, document)
            findings = self.policy_engine.preserve_masterformat_headings(findings, document)
            findings = self.policy_engine.preserve_index_dates(findings, document)
            detection_results['findings'] = findings

            # Stage 3: Policy application and combining detections
            logger.info("Stage 3: Policy application")
            policy_results = self._run_policy_application(findings)
            results['stages']['policy'] = policy_results

            if not policy_results['success']:
                results['errors'].append("Policy application failed")
                return results

            combined_findings = policy_results['combined_findings']

            # Stage 4: Clustering
            logger.info("Stage 4: Entity clustering")
            active_stage = "clustering"
            clustering_results = self._run_clustering(
                combined_findings, detection_results.get("profile")
            )
            results['stages']['clustering'] = clustering_results

            if not clustering_results['success']:
                results['errors'].append("Clustering failed")
                return results

            clusters = clustering_results['clusters']
            self._checkpoint_candidate_report(clusters=clusters)

            # Stage 5: Review and decision making
            logger.info("Stage 5: Review and decision making")
            active_stage = "review"
            if mode == "hitl":
                session_results = self._prepare_hitl_session(
                    input_pdf=input_pdf,
                    output_pdf=output_pdf,
                    clusters=clusters,
                    considered_but_kept=detection_results.get(
                        "considered_but_kept", []
                    ),
                    llm_usage=self.llm_client.usage_snapshot(),
                    verbose=verbose,
                )
                results['stages']['review'] = session_results
                results['session_dir'] = session_results.get("session_dir")
                results['pending_review'] = session_results.get("pending_review", False)
                results['success'] = session_results.get("success", False)
                self._checkpoint_candidate_report(decisions=session_results.get("decisions", []))
                return results

            review_results = self._run_review_and_decision(
                clusters, mode, verbose
            )
            results['stages']['review'] = review_results

            if not review_results['success']:
                results['errors'].append("Review and decision making failed")
                return results

            decisions = review_results['decisions']
            self._checkpoint_candidate_report(clusters=clusters, decisions=decisions)
            if self.settings_config.get("detection", {}).get("rule_first_enabled", False):
                self._learn_confirmed_decisions(
                    document, clusters, decisions,
                    detection_results.get("considered_but_kept", []),
                    document_id=input_pdf,
                )

            semantic_ids = [
                cluster.cluster_id for cluster in clusters
                if cluster.policy_action == ActionType.FLAG
                and cluster.llm_action in {None, ActionType.FLAG}
            ]
            if semantic_ids:
                semantic_review = self._review_verification_issues(
                    input_pdf, output_pdf, document, clusters, decisions,
                    {"issues": ["Resolve policy FLAGs using source and document semantics"],
                     "repair_diagnostics": [{"cluster_id": cluster_id} for cluster_id in semantic_ids]},
                    detection_results.get("profile", {}),
                )
                results["stages"]["semantic_review"] = {
                    key: value for key, value in semantic_review.items()
                    if key not in {"clusters", "decisions"}
                }
                if semantic_review.get("success"):
                    clusters, decisions = semantic_review["clusters"], semantic_review["decisions"]
                    results["stages"]["clustering"]["clusters"] = clusters
                    results["stages"]["review"]["decisions"] = decisions
                    self._checkpoint_candidate_report(clusters=clusters, decisions=decisions)

            if self.settings_config.get("detection", {}).get("rule_first_enabled", False):
                self._learn_confirmed_decisions(
                    document, clusters, decisions,
                    detection_results.get("considered_but_kept", []),
                    document_id=input_pdf,
                )

            # Stage 6: Application (redaction, pseudonymization, metadata scrubbing)
            logger.info("Stage 6: Application")
            output_state_before = self._output_signature(output_pdf)
            application_started = True
            application_results = self._run_application(
                input_pdf, output_pdf, clusters, decisions
            )
            results['stages']['application'] = application_results

            if not application_results['success'] and mode == "autonomous":
                skipped = application_results.get("redaction", {}).get("skipped", [])
                repair = self._run_autonomous_repair(
                    input_pdf, output_pdf, document, clusters, decisions,
                    application_results,
                    {"success": False, "coverage_ok": False,
                     "issues": [application_results.get("error", "Application failed")],
                     "repair_diagnostics": skipped},
                    detection_results.get("profile", {}),
                )
                clusters, decisions = repair["clusters"], repair["decisions"]
                application_results = repair["application"]
                results["stages"]["application_repair"] = repair["attempts"]
                results["stages"]["clustering"]["clusters"] = clusters
                results["stages"]["review"]["decisions"] = decisions
                results["stages"]["application"] = application_results

            if not application_results['success']:
                results['errors'].append("Application failed")
                if mode == "autonomous":
                    output_state_after = self._output_signature(output_pdf)
                    quarantine_path = (
                        self._quarantine_output(output_pdf)
                        if output_state_after is not None
                        and output_state_after != output_state_before
                        else None
                    )
                    if quarantine_path:
                        results["quarantine_output"] = quarantine_path
                return results

            # Stage 7: Verification
            logger.info("Stage 7: Verification")
            verification_results = self._run_verification(
                input_pdf, output_pdf, clusters, decisions, application_results
            )
            results['stages']['verification'] = verification_results

            if not verification_results['success'] and mode == "autonomous":
                repair = self._run_autonomous_repair(
                    input_pdf, output_pdf, document, clusters, decisions,
                    application_results, verification_results,
                    detection_results.get("profile", {}),
                )
                clusters, decisions = repair["clusters"], repair["decisions"]
                application_results = repair["application"]
                verification_results = repair["verification"]
                results["stages"]["autonomous_repair"] = repair["attempts"]
                results["stages"]["clustering"]["clusters"] = clusters
                results["stages"]["review"]["decisions"] = decisions
                results["stages"]["application"] = application_results
                results["stages"]["verification"] = verification_results

            if not verification_results['success']:
                results['errors'].append("Verification failed")
                for issue in verification_results.get('issues', []):
                    logger.error("Verification issue: %s", issue)
                quarantine_path = self._quarantine_output(output_pdf)
                if quarantine_path:
                    results['quarantine_output'] = quarantine_path
                return results

            if self.settings_config.get("detection", {}).get(
                "rule_first_enabled", False
            ):
                self._learn_confirmed_decisions(
                    document,
                    clusters,
                    decisions,
                    detection_results.get("considered_but_kept", []),
                    document_id=input_pdf,
                )

            results['success'] = True
            logger.info(f"Successfully processed {input_pdf} -> {output_pdf}")

        except Exception as e:
            logger.error(f"Pipeline failed with error: {e}")
            results['errors'].append(f"Pipeline error: {str(e)}")
            results['success'] = False
        finally:
            self._lexicon_document = None
            self._finish_candidate_report(results)
            self._finish_usage_tracking(usage_record, results)
            if not results.get("success") and not application_started:
                self._save_early_failure_report(results, active_stage, usage_record.get("run_id"))

            if mode == "autonomous" and results.get("quarantine_output"):
                try:
                    reports_dir = Path(self.settings_config.get("paths", {}).get("reports_dir", "data/reports"))
                    report_path = reports_dir / "quarantine_reviews" / (
                        f"{Path(output_pdf).stem[:100]}_quarantine_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json"
                    )
                    diagnostics = {
                        "success": False, "errors": list(results["errors"]),
                        "stages": {name: stage for name, stage in results["stages"].items()
                                   if name in {"application", "verification"} or "repair" in name},
                    }
                    results["release_report_path"] = prepare_release_report(
                        results["quarantine_output"], input_pdf, output_pdf,
                        report_path=report_path, verification=diagnostics,
                    )
                    logger.error("Human acceptance report (not approved): %s", results["release_report_path"])
                except (OSError, ValueError) as exc:
                    results["release_report_error"] = str(exc)
                    logger.error("PDF remains quarantined, but its approval report could not be saved: %s", exc)

        return results

    def _prepare_hitl_session(
        self,
        input_pdf: str,
        output_pdf: str,
        clusters,
        considered_but_kept,
        llm_usage,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        """Persist detected clusters and auto-tier decisions for human review."""
        try:
            tiers = self.review_queue.build_review_queue(clusters)
            auto_decisions = self.review_queue.bulk_process_auto_tier(
                tiers, self.pseudonymizer
            )
            sessions_root = Path(
                self.settings_config.get("paths", {}).get(
                    "sessions_dir", "./data/sessions"
                )
            )
            session_dir = sessions_root / (
                f"{Path(input_pdf).stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
            session = ReviewSession.create(
                session_dir,
                input_path=input_pdf,
                output_path=output_pdf,
                pipeline_version="0.1.0",
                visual_llm=bool(self.settings_config.get("detection", {}).get("visual_identity_enabled", False)),
            )
            session.save_clusters(clusters, considered_but_kept)
            session.save_llm_usage(
                llm_usage,
                self.llm_client.deployment_name,
                self.llm_client.api_version,
                run_id=self._active_usage_record["run_id"],
            )
            for decision in auto_decisions:
                session.save_decision(decision["cluster_id"], decision)

            if verbose:
                logger.info(
                    "HITL session prepared at %s (%d auto, %d awaiting review)",
                    session_dir,
                    len(auto_decisions),
                    len(tiers["quick-confirm"]) + len(tiers["review"]),
                )
            return {
                "success": True,
                "pending_review": True,
                "session_dir": str(session_dir),
                "tiers": {
                    "auto": len(auto_decisions),
                    "quick-confirm": len(tiers["quick-confirm"]),
                    "review": len(tiers["review"]),
                },
                "decisions": auto_decisions,
                "auto_count": len(auto_decisions),
                "human_count": 0,
                "llm_autonomous_count": 0,
            }
        except Exception as exc:
            logger.error("Unable to prepare HITL session: %s", exc)
            return {"success": False, "pending_review": False, "error": str(exc)}

    def finalize_session(
        self,
        session_dir: str,
        output_pdf: Optional[str] = None,
        verbose: bool = False,
        defer_cost_recording: bool = False,
    ) -> Dict[str, Any]:
        """Finalize review with immediate accounting, even if deferral was requested."""
        result = {"success": False}
        self._candidate_csv_report = None
        self._pseudonym_csv_report = None
        usage_record = self._begin_usage_tracking(session_dir, "hitl", "hitl_finalize", result)
        input_pdf_for_cost = None
        detection_settings = self.settings_config.setdefault("detection", {})
        previous_visual_mode = detection_settings.get("visual_identity_enabled", False)
        try:
            session = ReviewSession.load(session_dir)
            metadata = session.load_metadata()
            input_pdf_for_cost = metadata["input_path"]
            self._start_candidate_report(
                input_pdf_for_cost, output_pdf or metadata["output_path"], "hitl",
                "hitl_finalize", usage_record.get("run_id"), result,
            )
            usage_record["input_pdf"] = input_pdf_for_cost
            self._checkpoint_usage(usage_record, result, "in_progress")
            if not metadata.get("llm_usage_run_id") and metadata.get("llm_usage") and metadata.get("status") != "finalized":
                preparation_id = str(uuid.uuid5(uuid.NAMESPACE_URL, str(Path(session_dir).resolve()) + ":preparation"))
                self.usage_ledger.append_run(
                    input_pdf=input_pdf_for_cost, mode="hitl", operation="hitl_preparation",
                    deployment=metadata.get("llm_deployment", self.llm_client.deployment_name),
                    api_version=metadata.get("llm_api_version", self.llm_client.api_version),
                    usage=metadata["llm_usage"], success=False, status="pending_review", run_id=preparation_id,
                )
                session.save_llm_usage(metadata["llm_usage"],
                                       metadata.get("llm_deployment", self.llm_client.deployment_name),
                                       metadata.get("llm_api_version", self.llm_client.api_version), run_id=preparation_id)
            clusters = session.load_clusters()
            detection_settings["visual_identity_enabled"] = metadata.get("visual_llm",
                bool(previous_visual_mode or any(span.image_kind is not None for cluster in clusters for span in cluster.spans)))
            result["visual_llm"] = bool(detection_settings["visual_identity_enabled"])
            self._required_graphic_regions = [span for cluster in clusters for span in cluster.spans if span.image_kind is not None]
            decisions_by_id = session.load_decisions()
            self._checkpoint_candidate_report(
                clusters=clusters, decisions=list(decisions_by_id.values()),
                kept=session.load_considered_but_kept(),
            )
            self._lexicon_document_id = input_pdf_for_cost
            learned_document = None
            if self.settings_config.get("detection", {}).get("rule_first_enabled", False):
                learned_document = self._run_ingestion(input_pdf_for_cost)
                if learned_document.get("success"):
                    self._learn_confirmed_decisions(
                        learned_document["document"], clusters, list(decisions_by_id.values()),
                        session.load_considered_but_kept(), document_id=input_pdf_for_cost,
                    )
            if self.settings_config.get("detection", {}).get("visual_identity_enabled", False):
                ingestion = self._run_ingestion(input_pdf_for_cost)
                if not ingestion.get("success"):
                    raise ReviewSessionError("Cannot inspect source pages for visual identity review")
                visual = self._review_visual_identities(input_pdf_for_cost, ingestion["document"])
                result["visual_identity"] = {key: value for key, value in visual.items() if key != "findings"}
                self._checkpoint_candidate_report(visual.get("findings", []), stage="visual_identity")
                if not visual["success"]:
                    raise ReviewSessionError(f"Visual identity review incomplete; release blocked: {visual['failures']}")
                locations = {(span.page_number, tuple(round(value, 2) for value in span.bbox))
                             for span in self._required_graphic_regions}
                for finding in visual["findings"]:
                    span = finding.spans[0]
                    self._required_graphic_regions.append(span)
                    key = (span.page_number, tuple(round(value, 2) for value in span.bbox))
                    if key in locations:
                        continue
                    locations.add(key)
                    cluster = EntityCluster(cluster_id=f"visual_finalize_{uuid.uuid4()}",
                        canonical_text=finding.entity_text, entity_type=EntityType(finding.entity_type),
                        confidence=1.0, proposed_action=ActionType.REMOVE, spans=finding.spans,
                        occurrences=finding.occurrences, total_occurrences=1, pages=[span.page_number], review_tier="auto")
                    clusters.append(cluster)
                    decision = {"cluster_id": cluster.cluster_id, "action": "remove", "decision_maker": "auto"}
                    decisions_by_id[cluster.cluster_id] = decision
                    session.save_decision(cluster.cluster_id, decision)
                session.save_clusters(clusters, session.load_considered_but_kept())
            unresolved = [
                cluster.cluster_id
                for cluster in clusters
                if cluster.review_tier != "auto"
                and cluster.cluster_id not in decisions_by_id
            ]
            if unresolved:
                raise ReviewSessionError(
                    "Review is incomplete; decisions are missing for clusters: "
                    + ", ".join(unresolved)
                )

            decisions = self._resolve_flag_decisions(
                clusters, list(decisions_by_id.values())
            )
            decisions = self._refresh_superseded_decisions(clusters, decisions)
            self._checkpoint_candidate_report(clusters=clusters, decisions=decisions)
            if learned_document and learned_document.get("success"):
                self._learn_confirmed_decisions(
                    learned_document["document"], clusters, decisions,
                    session.load_considered_but_kept(), document_id=input_pdf_for_cost,
                )

            target_output = output_pdf or metadata["output_path"]
            session.update_status("finalizing")
            application_results = self._run_application(
                metadata["input_path"], target_output, clusters, decisions
            )
            if not application_results.get("success"):
                session.update_status("verification_failed")
                result.update({
                    "success": False,
                    "error": application_results.get(
                        "error", "Redaction application failed."
                    ),
                    "application": application_results,
                })
                return result

            verification_results = self._run_verification(
                metadata["input_path"], target_output, clusters, decisions,
                application_results,
            )
            if not verification_results.get("success"):
                session.update_status("verification_failed")
                result.update({
                    "success": False,
                    "error": "Release gate failed; the finalized PDF is not available.",
                    "application": application_results,
                    "verification": verification_results,
                })
                return result

            if not Path(target_output).is_file() or Path(target_output).stat().st_size == 0:
                session.update_status("verification_failed")
                result.update({
                    "success": False,
                    "error": f"Finalized PDF is missing or empty: {target_output}",
                })
                return result

            if self.settings_config.get("detection", {}).get(
                "rule_first_enabled", False
            ):
                learned_document = self._run_ingestion(input_pdf_for_cost)
                if learned_document.get("success"):
                    self._learn_confirmed_decisions(
                        learned_document["document"],
                        clusters,
                        decisions,
                        session.load_considered_but_kept(),
                        document_id=input_pdf_for_cost,
                    )

            session.update_status("finalized")
            result.update({
                "success": True,
                "output_pdf": target_output,
                "application": application_results,
                "verification": verification_results,
            })
            return result
        except (ReviewSessionError, KeyError, OSError) as exc:
            logger.error("Unable to finalize HITL session: %s", exc)
            result.update(success=False, error=str(exc))
            return result
        except Exception as exc:
            result.update(success=False, error=str(exc))
            raise
        finally:
            self._finish_candidate_report(result)
            self._finish_usage_tracking(usage_record, result)
            detection_settings["visual_identity_enabled"] = previous_visual_mode

    def resolve_flag(
        self,
        cluster,
        *,
        prefer_llm_recommendation: bool = False,
    ) -> ActionType:
        """Resolve a FLAG from a concrete LLM or policy action, then fallback."""
        if prefer_llm_recommendation and cluster.llm_action:
            try:
                llm_action = ActionType(cluster.llm_action)
            except ValueError:
                llm_action = ActionType.FLAG
            if llm_action != ActionType.FLAG:
                return llm_action

        policy_recommendation = getattr(cluster, "policy_action", None)
        if policy_recommendation:
            try:
                policy_action = ActionType(policy_recommendation)
            except ValueError:
                policy_action = ActionType.FLAG
            if policy_action != ActionType.FLAG:
                return policy_action

        entity_type = getattr(cluster.entity_type, "value", cluster.entity_type)
        autonomous_actions = self.settings_config.get("safety", {}).get(
            "autonomous_actions", {}
        )
        if entity_type not in autonomous_actions:
            raise ConfigurationError(
                f"No autonomous fallback configured for FLAG entity type "
                f"{entity_type!r}"
            )
        action = autonomous_actions[entity_type]
        return ActionType(action)

    def _resolve_flag_decisions(self, clusters, decisions):
        """Resolve reviewer FLAG requests with the stored LLM recommendation."""
        clusters_by_id = {cluster.cluster_id: cluster for cluster in clusters}
        resolved = []
        for decision in decisions:
            if decision.get("action") != ActionType.FLAG.value:
                resolved.append(decision)
                continue

            cluster = clusters_by_id.get(decision.get("cluster_id"))
            if cluster is None:
                raise ReviewSessionError(
                    f"Decision references unknown cluster: {decision.get('cluster_id')}"
                )
            llm_action = self.resolve_flag(
                cluster, prefer_llm_recommendation=True
            ).value
            resolved_decision = dict(decision)
            resolved_decision["action"] = llm_action
            resolved_decision["decision_maker"] = DecisionMaker.LLM_AUTONOMOUS.value
            resolved_decision["reason"] = (
                f"Reviewer requested LLM decision. "
                f"Resolved from the LLM recommendation: {llm_action}."
            )
            resolved_decision["overridden"] = True
            resolved.append(resolved_decision)
        return resolved

    def _run_preflight(self, input_pdf: str) -> Dict[str, Any]:
        """Run pre-flight checks on the input PDF."""
        try:
            quality_check = check_pdf_quality(input_pdf)
            needs_ocr = needs_ocr_preprocessing(input_pdf)
            hidden_content = self.ingestion_metadata_scrubber.get_metadata_report(input_pdf)

            return {
                'success': True,
                'quality_check': quality_check,
                'needs_ocr': needs_ocr,
                'hidden_content': hidden_content
            }
        except Exception as e:
            logger.error(f"Pre-flight check failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }

    def _run_ingestion(self, input_pdf: str) -> Dict[str, Any]:
        """Run ingestion: extract text and handle metadata."""
        try:
            # Extract text with coordinates
            document = extract_text_with_coordinates(
                input_pdf,
                ocr_identity_images=self.settings_config.get("detection", {}).get("visual_identity_enabled", False)
                and self.settings_config.get("detection", {}).get(
                    "ocr_identity_images", False
                ),
                detect_graphics=self.settings_config.get("detection", {}).get("visual_identity_enabled", False),
            )

            # Optionally scrub metadata from working copy (we'll do final scrubbing later)
            # For now, we keep the original and will scrub at the end

            return {
                'success': True,
                'document': document,
                'page_count': document.page_count,
                'text_block_count': len(document.text_blocks),
                'span_count': len(document.spans)
            }
        except Exception as e:
            logger.error(f"Ingestion failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }

    def _run_detection(self, document) -> Dict[str, Any]:
        """Run detection using both rule and LLM detectors."""
        previous_callback = getattr(self.llm_detector, "progress_callback", None)

        def checkpoint_findings(findings, kept):
            self._checkpoint_candidate_report(findings, stage="llm_review", kept=kept)
            self._checkpoint_detected_decisions(document, findings, kept)

        self.llm_detector.progress_callback = checkpoint_findings
        try:
            if self.settings_config.get("detection", {}).get(
                "rule_first_enabled", False
            ):
                return self._run_rule_first_detection(document)

            if not self.llm_detector.entity_detector.selfcheck():
                raise RuntimeError(
                    "LLM canary failed: model found nothing in a synthetic example"
                )
            profile = self.profiler.profile(document)
            self.llm_detector.profile = profile

            # Run rule-based detection
            rule_findings = self.rule_detector.detect(document)
            for finding in rule_findings:
                logger.info(
                    "RULE finding: %s | %r | pages=%s",
                    getattr(finding.entity_type, "value", finding.entity_type),
                    finding.entity_text[:60],
                    sorted({span.page_number for span in finding.spans}),
                )

            profile_findings = self.alias_propagator.propagate(document, profile)
            rule_findings.extend(profile_findings)
            self._checkpoint_candidate_report(rule_findings, stage="rule_candidates")

            # Run LLM-based detection
            llm_findings = self.llm_detector.detect(document)
            considered_but_kept = list(
                getattr(self.llm_detector, "considered_but_kept", [])
            )
            candidate_coverage = [
                finding
                for finding in rule_findings + llm_findings
                if self.policy_engine.get_action_for_finding(finding)
                != ActionType.KEEP
            ]
            auto_threshold = self.settings_config.get("detection", {}).get(
                "confidence_threshold_auto_apply", 0.9
            )
            explicit_keep = [
                finding
                for finding in rule_findings + llm_findings
                if self.policy_engine.get_action_for_finding(finding)
                == ActionType.KEEP
                and finding.confidence >= auto_threshold
            ]
            uncovered_findings = self.rule_detector.detect_uncovered_candidates(
                document,
                candidate_coverage,
                profile=profile,
                considered_but_kept=considered_but_kept,
                explicit_keep=explicit_keep,
            )
            rule_findings.extend(uncovered_findings)
            self._checkpoint_candidate_report(uncovered_findings, stage="uncovered_candidates")

            return {
                'success': True,
                'rule_findings': rule_findings,
                'llm_findings': llm_findings,
                'profile': profile,
                'profile_findings': profile_findings,
                'considered_but_kept': considered_but_kept,
                'uncovered_candidate_count': len(uncovered_findings),
                'findings': rule_findings + llm_findings,  # Combined for policy stage
                'rule_count': len(rule_findings),
                'llm_count': len(llm_findings),
                'llm_failures': list(getattr(self.llm_detector, 'failures', [])),
            }
        except Exception as e:
            logger.error(f"Detection failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
        finally:
            self.llm_detector.progress_callback = previous_callback

    def _run_rule_first_detection(self, document) -> Dict[str, Any]:
        """Run exact rules first and LLM verification only for ambiguous candidates."""
        full_text = self.rule_detector._get_full_text(document)
        document_hash = self.learned_lexicon.document_hash(full_text)
        detection_settings = self.settings_config.get("detection", {})
        project_id = detection_settings.get("learned_lexicon_project_id")
        active_entries = self.learned_lexicon.active_entries(
            document_hash=document_hash,
            project_id=project_id,
        )
        known_terms = [
            value
            for entry in active_entries
            for value in [entry.get("text", ""), *entry.get("aliases", [])]
            if value
        ]
        rule_findings = self.rule_detector.detect(document)
        rule_findings.extend(
            self.rule_detector.detect_lexicon_matches(
                document,
                self.learned_lexicon.find_matches(
                    full_text,
                    document_hash=document_hash,
                    project_id=project_id,
                ),
            )
        )
        self._checkpoint_candidate_report(rule_findings, stage="rule_candidates")
        profiler = getattr(self, "profiler", None)
        profile = profiler.cached_profile(document) if profiler is not None else {}
        if profiler is not None and detection_settings.get("semantic_identity_enabled", False):
            identity_profile = profiler.profile_identity(
                document,
                max_chars=detection_settings.get("semantic_identity_max_chars", 24000),
            )
            profile = profiler._merge_profiles([profile, identity_profile])
            logger.info("Semantic document identity: %d entities", len(profile["entities"]))
        profile_findings = (
            self.alias_propagator.propagate(document, profile) if profile else []
        )
        rule_findings.extend(profile_findings)
        semantic_types = {
            "owner_client_name", "architect_firm_name", "engineer_firm_name",
            "consultant_firm_name", "cm_gc_firm_name", "commissioning_agent_name",
            "named_subcontractor", "named_supplier", "basis_of_design", "materials_products",
        }
        human_terms = {
            (entry.get("entity_type"), " ".join(term.split()).casefold().rstrip("."))
            for entry in active_entries if entry.get("source") == "human"
            for term in [entry.get("text", ""), *entry.get("aliases", [])]
            if term
        }

        def needs_semantic_review(finding):
            entity_type = str(getattr(finding.entity_type, "value", finding.entity_type))
            key = (entity_type, " ".join(finding.entity_text.split()).casefold().rstrip("."))
            if finding.evidence.get("licensed_professional"):
                return False
            return (
                (entity_type in semantic_types or is_common_identity_candidate(finding.entity_text))
                and key not in human_terms
                and self.policy_engine.get_action_for_finding(finding) != ActionType.KEEP
            )

        for finding in rule_findings:
            if needs_semantic_review(finding):
                finding.evidence = {**finding.evidence, "route": "verify", "semantic_identity_review": True}
                finding.rule_auto_eligible = False
                finding.learned_action = None
        candidates_to_verify = [
            finding
            for finding in rule_findings
            if finding.evidence.get("route") == "verify"
        ]
        rule_findings = [
            finding
            for finding in rule_findings
            if finding.evidence.get("route") != "verify"
        ]
        candidate_coverage_findings = rule_findings + candidates_to_verify
        coverage_index = SpanCoverageIndex(
            span for finding in candidate_coverage_findings for span in finding.spans
        )

        auto_threshold = self.settings_config.get("detection", {}).get(
            "candidate_auto_threshold", 0.85
        )
        drop_threshold = self.settings_config.get("detection", {}).get(
            "candidate_drop_threshold", 0.25
        )
        scored_candidates = self.rule_detector.detect_scored_candidates(
            document,
            known_terms=known_terms,
            auto_threshold=auto_threshold,
            drop_threshold=drop_threshold,
        )
        self._checkpoint_candidate_report(scored_candidates, stage="scored_candidates")
        for finding in scored_candidates:
            if any(coverage_index.overlaps(span) for span in finding.spans):
                continue
            if finding.evidence.get("route") == "auto":
                if needs_semantic_review(finding):
                    finding.evidence = {**finding.evidence, "route": "verify", "semantic_identity_review": True}
                    candidates_to_verify.append(finding)
                    candidate_coverage_findings.append(finding)
                    coverage_index.add(finding.spans)
                else:
                    finding.rule_auto_eligible = True
                    rule_findings.append(finding)
            elif finding.evidence.get("route") == "verify":
                candidates_to_verify.append(finding)
                candidate_coverage_findings.append(finding)
                coverage_index.add(finding.spans)

        explicit_keep = [
            finding for finding in rule_findings
            if self.policy_engine.get_action_for_finding(finding) == ActionType.KEEP
            and finding.confidence >= detection_settings.get("confidence_threshold_auto_apply", 0.9)
        ]
        uncovered_findings = self.rule_detector.detect_uncovered_candidates(
            document, rule_findings + candidates_to_verify, profile=profile,
            explicit_keep=explicit_keep,
        )
        for finding in uncovered_findings:
            if needs_semantic_review(finding):
                finding.evidence = {**finding.evidence, "route": "verify", "semantic_identity_review": True}
                finding.learned_action = None
                candidates_to_verify.append(finding)
            else:
                rule_findings.append(finding)

        protected_generic = generic_technical_locations(
            document, rule_findings + candidates_to_verify,
        )
        generic_types = {
            "named_supplier", "masterformat_structure", "materials_products",
            "execution_requirements", "generic_submittals", "code_standards",
            "definitions_abbreviations", "role_references", "generic_manufacturers",
            "astm_ansi_references",
        }
        unresolved = []
        for finding in candidates_to_verify:
            entity_type = str(getattr(finding.entity_type, "value", finding.entity_type))
            if (
                finding.spans and entity_type in generic_types
                and self.policy_engine.get_action_for_finding(finding) != ActionType.FLAG
                and all(
                (span.page_number, span.start_char, span.end_char) in protected_generic
                for span in finding.spans
                )
            ):
                rule_findings.append(finding.model_copy(update={
                    "entity_type": EntityType.EXECUTION_REQUIREMENTS, "entity_id": None,
                    "source": DetectionSource.RULE, "confidence": 1.0,
                    "learned_action": ActionType.KEEP, "llm_action": None,
                    "rule_auto_eligible": True,
                    "reason": "Native technical usage already protected by policy",
                    "evidence": {**finding.evidence, "route": "auto", "protected_generic_usage": True},
                }))
            else:
                unresolved.append(finding)
        logger.info("Native technical policy bypass: %d candidates; %d remain for review", len(candidates_to_verify) - len(unresolved), len(unresolved))
        candidates_to_verify = unresolved

        grouped_candidates = {}
        for finding in candidates_to_verify:
            key = (str(getattr(finding.entity_type, "value", finding.entity_type)),
                   " ".join(finding.entity_text.split()).casefold())
            previous = grouped_candidates.get(key)
            spans = finding.spans if previous is None else previous.spans + finding.spans
            unique_spans = {
                (span.page_number, span.start_char, span.end_char): span for span in spans
            }
            grouped_candidates[key] = finding.model_copy(update={
                "spans": list(unique_spans.values()),
                "occurrences": (previous.occurrences if previous else []) + finding.occurrences,
                "evidence": {**(previous.evidence if previous else {}), **finding.evidence},
            })
        candidates_to_verify = list(grouped_candidates.values())
        self._checkpoint_candidate_report(
            rule_findings + candidates_to_verify, stage="rule_candidates",
        )
        semantic_review = any(
            finding.evidence.get("semantic_identity_review") for finding in candidates_to_verify
        )
        if semantic_review:
            for finding in candidates_to_verify:
                contexts = []
                for occurrence in finding.occurrences or [finding.spans]:
                    if not occurrence:
                        continue
                    start = min(span.start_char for span in occurrence)
                    end = max(span.end_char for span in occurrence)
                    context = full_text[max(0, start - 200):end + 300]
                    if context not in contexts:
                        contexts.append(context)
                    if len(contexts) == 3:
                        break
                finding.context_snippet = "\n...\n".join(contexts)[:2000]
            llm_findings = self.llm_detector.verify_candidates(
                candidates_to_verify,
                document_context={
                    "review_purpose": "semantic_identity_gate",
                    "front_matter": full_text[:6000],
                    "named_supplier_scope": self.settings_config.get("redaction_scope", {}).get("named_suppliers", "all_named"),
                },
            )
        else:
            llm_findings = self.llm_detector.verify_candidates(candidates_to_verify)
        considered_but_kept = [
            item for item in self.llm_detector.considered_but_kept
            if item.get("confidence") == "high"
            and item.get("entity_type") in {entity_type.value for entity_type in EntityType}
            and self.policy_engine.get_default_action(item["entity_type"]) == ActionType.KEEP
        ]
        verified_keys = {
            (str(finding.evidence.get("original_entity_type", getattr(
                finding.entity_type, "value", finding.entity_type
            ))), " ".join(finding.entity_text.split()).casefold())
            for finding in llm_findings
        }
        kept_by_id = {item.get("candidate_id"): item for item in considered_but_kept}
        accepted_keeps = []
        for candidate_id, finding in enumerate(candidates_to_verify):
            key = (str(getattr(finding.entity_type, "value", finding.entity_type)),
                   " ".join(finding.entity_text.split()).casefold())
            item = kept_by_id.get(candidate_id)
            if (
                key not in verified_keys and item is not None
                and " ".join(item.get("entity_text", "").split()).casefold() == key[1]
                and item.get("original_entity_type", key[0]) == key[0]
            ):
                llm_findings.append(finding.model_copy(update={
                    "entity_type": EntityType(item["entity_type"]),
                    "entity_id": None, "source": DetectionSource.LLM,
                    "confidence": 0.9, "llm_confidence": "high",
                    "llm_action": ActionType.KEEP, "learned_action": None,
                    "rule_auto_eligible": False, "reason": item.get("reason"),
                    "evidence": {**finding.evidence, "llm_verdict": "keep"},
                }))
                accepted_keeps.append(item)
            elif finding.evidence.get("semantic_identity_review") and key not in verified_keys:
                llm_findings.append(finding.model_copy(update={
                    "source": "llm", "llm_action": ActionType.FLAG,
                    "confidence": 0.4, "rule_auto_eligible": False,
                    "reason": "Semantic identity review did not confidently resolve this candidate",
                }))
        considered_but_kept = accepted_keeps
        self.llm_detector.failures = list(self.llm_detector.failures)
        return {
            "success": True,
            "rule_findings": rule_findings,
            "llm_findings": llm_findings,
            "profile": profile,
            "profile_findings": profile_findings,
            "considered_but_kept": considered_but_kept,
            "uncovered_candidate_count": len(uncovered_findings),
            "candidate_verification_count": len(candidates_to_verify),
            "findings": rule_findings + llm_findings,
            "rule_count": len(rule_findings),
            "llm_count": len(llm_findings),
            "llm_failures": list(self.llm_detector.failures),
        }

    def _checkpoint_detected_decisions(self, document, findings, considered_but_kept):
        if not self.settings_config.get("detection", {}).get("rule_first_enabled", False):
            return
        threshold = self.settings_config.get("detection", {}).get("confidence_threshold_auto_apply", 0.9)
        clusters = []
        decisions = []
        for finding in PolicyEngine.preserve_masterformat_headings(findings, document):
            if (
                finding.source != DetectionSource.LLM or finding.confidence < threshold
                or not finding.spans or any(span.image_kind is not None for span in finding.spans)
            ):
                continue
            action = self.policy_engine.get_action_for_finding(finding)
            if action == ActionType.FLAG:
                continue
            cluster_id = f"learning_{len(clusters)}"
            clusters.append(EntityCluster(
                cluster_id=cluster_id, canonical_text=finding.entity_text,
                variants=[finding.entity_text], entity_type=EntityType(finding.entity_type),
                confidence=finding.confidence, proposed_action=action,
                spans=finding.spans, occurrences=finding.occurrences,
                total_occurrences=len(finding.occurrences) or 1,
                pages=sorted({span.page_number for span in finding.spans}),
            ))
            decisions.append({"cluster_id": cluster_id, "action": action.value,
                              "decision_maker": DecisionMaker.LLM_AUTONOMOUS.value})
        kept = [item for item in considered_but_kept
                if isinstance(item, dict) and item.get("confidence") == "high"
                and self.policy_engine.get_default_action(item.get("entity_type")) == ActionType.KEEP]
        if clusters or kept:
            self._learn_confirmed_decisions(
                document, clusters, decisions, kept,
                document_id=getattr(self, "_lexicon_document_id", document.filename),
            )

    def _learn_confirmed_decisions(
        self, document, clusters, decisions, considered_but_kept=None,
        document_id=None,
    ) -> None:
        """Persist reviewed decisions and probationary LLM decisions."""
        text = self.rule_detector._get_full_text(document)
        detection_settings = self.settings_config.get("detection", {})
        scope = detection_settings.get("learned_lexicon_scope")
        project_id = detection_settings.get("learned_lexicon_project_id")
        run_id = getattr(self, "_active_usage_record", {}).get("run_id")
        clusters_by_id = {cluster.cluster_id: cluster for cluster in clusters}
        pending = []
        for decision in decisions:
            cluster = clusters_by_id.get(decision.get("cluster_id"))
            if cluster is None:
                continue
            if any(span.image_kind is not None for span in cluster.spans):
                continue
            maker = str(decision.get("decision_maker", ""))
            if maker not in {"human", "llm_autonomous"}:
                continue
            if maker == "llm_autonomous" and (
                getattr(cluster, "llm_action", None) == ActionType.FLAG
                or getattr(cluster, "classification_uncertain", False)
            ):
                continue
            action = decision.get("semantic_action", decision.get("action"))
            if action not in {"remove", "pseudonymize", "generalize", "keep"}:
                continue
            pending.append({
                "text": cluster.canonical_text, "entity_type": cluster.entity_type,
                "action": action, "source": "human" if maker == "human" else "llm",
                "document_text": text, "aliases": cluster.variants,
                "document_id": document_id, "scope": scope,
                "project_id": project_id, "run_id": run_id,
            })

        for item in considered_but_kept or []:
            if not isinstance(item, dict):
                continue
            if item.get("confidence") in {"low", "medium"} or item.get("classification_rejected"):
                continue
            value = item.get("entity_text")
            entity_type = item.get("entity_type", "materials_products")
            if not isinstance(value, str) or not value.strip():
                continue
            pending.append({
                "text": value, "entity_type": entity_type, "action": "keep", "source": "llm",
                "document_text": text, "document_id": document_id,
                "scope": scope, "project_id": project_id, "run_id": run_id,
            })
        if pending:
            self.learned_lexicon.record_decisions(pending)

    def _run_policy_application(self, findings) -> Dict[str, Any]:
        """Apply policy engine to combine detections and assign actions."""
        try:
            # Combine detections using policy engine (rules-win logic)
            rule_findings = [f for f in findings if f.source == 'rule']
            llm_findings = [f for f in findings if f.source == 'llm']

            combined_findings = self.policy_engine.combine_detections(
                rule_findings, llm_findings
            )

            # Apply policy to get recommended actions
            for finding in combined_findings:
                # The policy engine doesn't modify the finding directly
                # We'll add the recommended action as an attribute
                finding.policy_action = self.policy_engine.get_default_action(
                    finding.entity_type
                )
                finding.recommended_action = self.policy_engine.get_action_for_finding(
                    finding
                )
                if finding.llm_action:
                    finding.action_conflict = (
                        finding.llm_action != finding.policy_action.value
                    )
                finding.needs_review = self.policy_engine.needs_human_review(finding)
                finding.should_auto_apply = self.policy_engine.should_auto_apply(finding)

            return {
                'success': True,
                'combined_findings': combined_findings,
                'count': len(combined_findings)
            }
        except Exception as e:
            logger.error(f"Policy application failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }

    def _run_clustering(self, findings, profile=None) -> Dict[str, Any]:
        """Run entity clustering."""
        try:
            finding_overlap_groups = build_overlap_groups(findings)
            clusters = self.clusterer.cluster_findings(findings)
            canonical_by_id = {
                entity["id"]: entity["canonical"]
                for entity in (profile or {}).get("entities", [])
                if isinstance(entity, dict) and entity.get("id") and entity.get("canonical")
            }
            for cluster in clusters:
                if cluster.entity_id in canonical_by_id:
                    cluster.canonical_text = canonical_by_id[cluster.entity_id]
            self._reconcile_cluster_overlaps(clusters)
            for cluster in clusters:
                logger.info(
                    "CLUSTER %s | %r | action=%s conf=%.2f occ=%d pages=%s variants=%s",
                    cluster.entity_type.value,
                    cluster.canonical_text,
                    cluster.proposed_action.value,
                    cluster.confidence,
                    cluster.total_occurrences,
                    cluster.pages,
                    cluster.variants[:3],
                )

            return {
                'success': True,
                'clusters': clusters,
                'count': len(clusters),
                'overlap_groups': len(finding_overlap_groups),
            }
        except Exception as e:
            logger.error(f"Clustering failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }

    def _run_review_and_decision(self, clusters, mode, verbose) -> Dict[str, Any]:
        """Run review queue and decision making."""
        try:
            # Build the review queue
            tiers = self.review_queue.build_review_queue(clusters)

            decisions = []

            if mode == "autonomous":
                # Process auto tier automatically
                auto_decisions = self.review_queue.bulk_process_auto_tier(
                    tiers, None if getattr(self, "redaction_style", None) == "blackout" else self.pseudonymizer
                )
                decisions.extend(auto_decisions)

                # In autonomous mode, we also process quick-confirm and review tiers
                # but with the LLM's recommendations (conservative approach)
                # For safety, we'll treat everything as needing review in autonomous mode
                # but apply conservative defaults
                remaining_clusters = tiers['quick-confirm'] + tiers['review']
                for cluster in remaining_clusters:
                    # Make conservative decision: if uncertain, redact/pseudonymize
                    action = cluster.proposed_action
                    if cluster.action_conflict:
                        if action == ActionType.FLAG:
                            action = self.resolve_flag(cluster)
                        llm_action = cluster.llm_action or action
                        if llm_action == ActionType.FLAG:
                            llm_action = self.resolve_flag(
                                cluster, prefer_llm_recommendation=True
                            )
                        action = more_protective_action(action, llm_action)
                    if action == ActionType.FLAG:
                        action = self.resolve_flag(cluster)
                    if cluster.confidence < 0.7:  # Low confidence
                        # Default to more protective action
                        if action in [ActionType.KEEP, ActionType.GENERALIZE, ActionType.FLAG]:
                            action = ActionType.REMOVE

                    decision = self.review_queue.apply_human_decision(
                        cluster, action, DecisionMaker.LLM_AUTONOMOUS,
                        pseudonym=self.pseudonymizer.get_pseudonym(
                            cluster.canonical_text, cluster.entity_type, cluster.entity_id
                        ) if action == ActionType.PSEUDONYMIZE and getattr(self, "redaction_style", None) != "blackout" else None,
                        reason=f"Autonomous mode: {cluster.reason}",
                        overridden=(action != cluster.proposed_action)
                    )
                    decisions.append(decision)
                    document = getattr(self, "_lexicon_document", None)
                    if document is not None and self.settings_config.get("detection", {}).get("rule_first_enabled", False):
                        self._learn_confirmed_decisions(
                            document, clusters, [decision],
                            document_id=self._lexicon_document_id,
                        )

            else:  # HITL mode
                # In HITL mode, we process auto tier automatically
                auto_decisions = self.review_queue.bulk_process_auto_tier(
                    tiers, self.pseudonymizer
                )
                decisions.extend(auto_decisions)

                # For quick-confirm and review tiers, we would present to human
                # For now, we'll simulate by auto-processing with logging
                # In a real implementation, this would launch the Streamlit UI
                quick_confirm_decisions = []
                review_decisions = []

                # Process quick-confirm tier (auto-accept LLM recommendation with logging)
                for cluster in tiers['quick-confirm']:
                    decision = self.review_queue.apply_human_decision(
                        cluster, cluster.proposed_action, DecisionMaker.AUTO,
                        pseudonym=self.pseudonymizer.get_pseudonym(
                            cluster.canonical_text, cluster.entity_type, cluster.entity_id
                        ) if cluster.proposed_action == ActionType.PSEUDONYMIZE else None,
                        reason=f"Quick-confirm: {cluster.reason}",
                        overridden=False
                    )
                    quick_confirm_decisions.append(decision)

                # Process review tier (would require human input)
                # For now, we'll auto-process but flag for manual review
                for cluster in tiers['review']:
                    decision = self.review_queue.apply_human_decision(
                        cluster, ActionType.REMOVE, DecisionMaker.AUTO,
                        reason=f"Requires human review; protective default: {cluster.reason}",
                        overridden=True
                    )
                    review_decisions.append(decision)

                decisions.extend(quick_confirm_decisions)
                decisions.extend(review_decisions)

                if verbose:
                    logger.info(f"HITL mode: {len(auto_decisions)} auto, "
                              f"{len(quick_confirm_decisions)} quick-confirm, "
                              f"{len(review_decisions)} review items")

            return {
                'success': True,
                'tiers': tiers,
                'decisions': self._output_decisions(decisions),
                'auto_count': len([d for d in decisions if d['decision_maker'] == 'auto']),
                'human_count': len([d for d in decisions if d['decision_maker'] == 'human']),
                'llm_autonomous_count': len([d for d in decisions if d['decision_maker'] == 'llm_autonomous'])
            }
        except Exception as e:
            logger.error(f"Review and decision making failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }

    def _reconcile_cluster_overlaps(self, clusters) -> None:
        """Resolve overlapping detection actions before review and application."""
        for cluster in clusters:
            proposed = cluster.proposed_action
            if proposed == ActionType.FLAG:
                proposed = self.resolve_flag(cluster)
            llm_action = cluster.llm_action
            if llm_action == ActionType.FLAG:
                llm_action = self.resolve_flag(
                    cluster, prefer_llm_recommendation=True
                )
            if cluster.action_conflict and llm_action:
                proposed = more_protective_action(proposed, llm_action)
            cluster.pre_overlap_action = proposed
            cluster.resolved_action = proposed
            cluster.superseded_by = None
            cluster.resolution_reason = None
            cluster.overlap_requires_review = False

        for group in build_overlap_groups(clusters):
            if len(group) < 2:
                continue
            winner = max(
                group,
                key=lambda cluster: (
                    PROTECTION_RANK[cluster.resolved_action],
                    cluster.confidence,
                    cluster.cluster_id,
                ),
            )
            winner_action = winner.resolved_action
            winner_keys = span_keys(winner)
            auto_threshold = self.settings_config.get("detection", {}).get(
                "confidence_threshold_auto_apply", 0.9
            )
            winner_trusted = winner.confidence >= auto_threshold
            for cluster in group:
                if cluster is winner:
                    continue
                cluster_action = cluster.resolved_action
                cluster_keys = span_keys(cluster)
                cluster.resolution_reason = (
                    f"{winner.entity_type.value} ({winner_action.value}) overrides "
                    f"{cluster.entity_type.value} ({cluster_action.value}) "
                    "where source spans overlap."
                )
                if (
                    PROTECTION_RANK[cluster_action]
                    < PROTECTION_RANK[winner_action]
                    and cluster_keys
                    and cluster_keys <= winner_keys
                ):
                    if winner_trusted:
                        cluster.resolved_action = winner_action
                        cluster.superseded_by = winner.cluster_id
                        cluster.review_tier = "auto"
                    else:
                        cluster.overlap_requires_review = True
                        winner.overlap_requires_review = True
                        cluster.review_tier = "review"
                        winner.review_tier = "review"
                        cluster.resolution_reason += (
                            " The overlap winner is below the auto-apply "
                            "confidence threshold; both detections require review."
                        )
            winner.resolution_reason = (
                f"Selected as the most protective action in an overlap group: "
                f"{winner_action.value}."
            )

    def _refresh_superseded_decisions(self, clusters, decisions):
        """Reconcile hidden overlap decisions with each winner's final review action."""
        decisions_by_id = {
            decision["cluster_id"]: dict(decision) for decision in decisions
        }
        for cluster in clusters:
            if not cluster.superseded_by:
                continue
            own_action = cluster.pre_overlap_action or cluster.proposed_action
            if own_action == ActionType.FLAG:
                own_action = self.resolve_flag(cluster)
            winner_decision = decisions_by_id.get(cluster.superseded_by)
            if winner_decision is not None:
                winner_action = ActionType(winner_decision["action"])
                effective_action = more_protective_action(
                    own_action, winner_action
                )
            else:
                effective_action = cluster.resolved_action or own_action

            decision = decisions_by_id.get(cluster.cluster_id)
            if decision is None:
                raise ReviewSessionError(
                    f"Superseded cluster has no saved decision: {cluster.cluster_id}"
                )
            decision["action"] = effective_action.value
            decision["pseudonym"] = (
                winner_decision.get("pseudonym")
                if winner_decision
                and effective_action == ActionType.PSEUDONYMIZE
                and winner_action == ActionType.PSEUDONYMIZE
                else None
            )
            decision["reason"] = (
                f"Follows {cluster.superseded_by}: "
                f"most protective of own={own_action.value} and "
                f"winner={winner_decision['action'] if winner_decision else 'unavailable'}"
            )
        return list(decisions_by_id.values())

    def _review_verification_issues(
        self, input_pdf, output_pdf, document, clusters, decisions, verification, profile,
    ) -> Dict[str, Any]:
        graphic_pages = set()
        for issue in verification.get("issues", []):
            if any(marker in str(issue).casefold() for marker in ("graphic", "professional_seal", "identity image", "logo")):
                match = re.search(r"\bpage\s+(\d+)\b", str(issue))
                if match:
                    graphic_pages.add(int(match.group(1)))
        if graphic_pages and self.settings_config.get("detection", {}).get("visual_identity_enabled", False):
            return self._repair_graphic_regions(input_pdf, document, clusters, decisions, verification, graphic_pages)
        normalize = lambda value: " ".join(str(value).split()).casefold()
        diagnostics = verification.get("repair_diagnostics", [])
        leaked = (verification.get("verification_details", {}).get("details", {}).get(
            "entity_check",
        ) or {}).get("leaked_entities", [])
        terms = {
            normalize(item["entity"]): item["entity"]
            for item in [*leaked, *diagnostics]
            if item.get("entity") and not re.search(r"\b[A-Z]+_\d+\b", item["entity"])
        }
        affected_pages = {
            item["page"] for item in diagnostics if item.get("page")
        }
        failed_ids = {item["cluster_id"] for item in diagnostics if item.get("cluster_id")}
        by_id = {decision["cluster_id"]: decision for decision in decisions}
        protected = {
            normalize(value)
            for cluster in clusters
            if by_id.get(cluster.cluster_id, {}).get("decision_maker") == "human"
            for value in [cluster.canonical_text, *cluster.variants]
        }
        text = self.rule_detector._get_full_text(document)
        lexicon = getattr(self, "learned_lexicon", None)
        if lexicon is not None:
            protected.update(
                normalize(value)
                for entry in lexicon.active_entries(
                    document_hash=lexicon.document_hash(text),
                    project_id=self.settings_config.get("detection", {}).get("learned_lexicon_project_id"),
                )
                if entry.get("source") == "human"
                for value in [entry.get("text", ""), *entry.get("aliases", [])]
            )
        groups = {}
        for cluster in clusters:
            decision = by_id.get(cluster.cluster_id, {})
            if decision.get("action") not in {*self.verifier.REDACTING, "flag"}:
                continue
            values = [cluster.canonical_text, *cluster.variants]
            implicated = (
                any(normalize(value) in terms for value in values)
                or bool(set(cluster.pages) & affected_pages)
                or cluster.cluster_id in failed_ids
                or decision.get("action") == "flag"
                or (not verification.get("coverage_ok", True) and not failed_ids)
            )
            if not implicated:
                continue
            if any(normalize(value) in protected for value in values):
                return {"success": False, "error": "Repair cannot override a human-confirmed decision"}
            key = (cluster.entity_type.value, normalize(cluster.canonical_text))
            groups.setdefault(key, {"text": cluster.canonical_text, "parents": []})["parents"].append(cluster)
        represented = {
            normalize(value)
            for group in groups.values() for parent in group["parents"]
            for value in [parent.canonical_text, *parent.variants]
        }
        for normalized, value in terms.items():
            if normalized in protected:
                return {"success": False, "error": "Repair cannot override a human-confirmed decision"}
            if normalized not in represented:
                groups.setdefault(("named_supplier", normalized), {"text": value, "parents": []})
        if not groups:
            return {"success": False, "error": "No source-backed semantic repair candidates"}
        if len(groups) > 50:
            return {"success": False, "error": "Semantic repair exceeds the bounded candidate budget"}

        ordered = sorted(document.spans, key=lambda span: span.start_char)
        starts = [span.start_char for span in ordered]
        candidates = []
        selected_groups = []
        date_types = {"dates_identifying", "revision_dates", "header_footer_revision_info"}
        for (entity_type, normalized), group in groups.items():
            values = list(dict.fromkeys([
                group["text"],
                *[value for parent in group["parents"] for value in parent.variants],
            ]))
            occurrences, snippets, seen = [], [], set()
            target_keys = {
                (span.page_number, span.start_char, span.end_char)
                for parent in group["parents"] for span in parent.spans
            }
            for value in values:
                for match in self.alias_propagator._alias_pattern(value).finditer(text):
                    occurrence = []
                    for position in range(max(0, bisect_right(starts, match.start()) - 1), len(ordered)):
                        span = ordered[position]
                        if span.start_char >= match.end():
                            break
                        if span.end_char > match.start():
                            occurrence.append(span)
                    key = tuple((span.page_number, span.start_char, span.end_char) for span in occurrence)
                    if not occurrence or key in seen or len({span.page_number for span in occurrence}) != 1:
                        continue
                    if entity_type in date_types and group["parents"] and not set(key) <= target_keys:
                        continue
                    seen.add(key)
                    occurrences.append(occurrence)
                    if len(snippets) < 3:
                        snippets.append(text[max(0, match.start() - 400):match.end() + 400])
            if not occurrences:
                return {"success": False, "error": f"Cannot relocate repair target {group['text']!r} in source"}
            candidates.append(Finding(
                entity_text=group["text"], entity_type=EntityType(entity_type),
                source=DetectionSource.RULE, confidence=0.9,
                spans=[span for occurrence in occurrences for span in occurrence],
                occurrences=occurrences, context_snippet="\n\n".join(snippets),
                evidence={"verification_repair": True, "pages": sorted({
                    span.page_number for occurrence in occurrences for span in occurrence
                })},
            ))
            selected_groups.append(group)
        context = {
            "document_identities": profile.get("entities", []),
            "front_matter": " ".join(span.text for span in ordered if span.page_number <= 3)[:6000],
            "supplier_scope": self.settings_config.get("redaction_scope", {}).get("named_suppliers", "all_named"),
            "issues": verification.get("issues", [])[:30],
            "diagnostics": diagnostics[:30],
            "date_policy": "Redact cover/project-information and header/footer dates; preserve index-body dates.",
            "repair_attempt": verification.get("repair_attempt", 0),
            "previous_review_errors": verification.get("previous_review_errors", []),
        }
        reviewed = self.llm_detector.verify_candidates(candidates, document_context=context)
        kept = {
            item["candidate_id"]: item for item in self.llm_detector.considered_but_kept
            if "candidate_id" in item
        }
        sensitive = {normalize(finding.entity_text): finding for finding in reviewed}
        replacements, replacement_decisions, superseded = [], [], set()
        unresolved = []
        for index, (candidate, group) in enumerate(zip(candidates, selected_groups)):
            parent = group["parents"][0] if group["parents"] else None
            if index in kept:
                verdict = kept[index]
                entity_type = EntityType(verdict["entity_type"])
                if verdict.get("confidence") != "high" or self.policy_engine.get_default_action(entity_type) != ActionType.KEEP:
                    unresolved.append({"candidate": candidate.entity_text, "error": "LLM KEEP lacks confidence or source evidence, or conflicts with policy"})
                    continue
                action, confidence, reason = ActionType.KEEP, 0.9, verdict.get("reason", "Semantic KEEP")
            else:
                finding = sensitive.get(normalize(candidate.entity_text))
                if finding is not None and finding.evidence.get("llm_verdict") == "keep":
                    unresolved.append({"candidate": candidate.entity_text, "error": "LLM KEEP lacks confidence or source evidence, or conflicts with policy"})
                    continue
                if finding is None or finding.llm_action == ActionType.FLAG.value or finding.confidence < 0.7:
                    unresolved.append({"candidate": candidate.entity_text, "error": (
                        "LLM repair review was incomplete" if finding is None and self.llm_detector.failures
                        else "LLM could not confidently resolve a repair candidate"
                    )})
                    continue
                entity_type = EntityType(finding.entity_type)
                action = self.policy_engine.get_action_for_finding(finding)
                if action == ActionType.FLAG:
                    action = self.resolve_flag(SimpleNamespace(
                        entity_type=entity_type, llm_action=finding.llm_action,
                        policy_action=self.policy_engine.get_default_action(entity_type),
                    ), prefer_llm_recommendation=True)
                confidence, reason = finding.confidence, finding.reason
            semantic_action = action
            if getattr(self, "redaction_style", None) == "blackout" and action != ActionType.KEEP:
                action = ActionType.REMOVE
            cluster_id = parent.cluster_id if parent else f"repair-{index}-{len(clusters)}"
            entity_id = parent.entity_id if parent and parent.entity_type == entity_type else None
            cluster = EntityCluster(
                cluster_id=cluster_id, canonical_text=candidate.entity_text,
                variants=list(dict.fromkeys([candidate.entity_text, *[
                    value for original in group["parents"] for value in original.variants
                ]])), entity_type=entity_type, entity_id=entity_id,
                total_occurrences=len(candidate.occurrences),
                pages=sorted({span.page_number for span in candidate.spans}),
                proposed_action=action, proposed_by=DecisionMaker.LLM_AUTONOMOUS,
                confidence=confidence, reason=reason, spans=candidate.spans,
                occurrences=candidate.occurrences, sources=[DetectionSource.LLM],
                llm_action=action, policy_action=self.policy_engine.get_default_action(entity_type),
            )
            pseudonym = self.pseudonymizer.get_pseudonym(
                cluster.canonical_text, entity_type, entity_id,
            ) if action == ActionType.PSEUDONYMIZE else None
            replacements.append(cluster)
            replacement_decisions.append({
                "cluster_id": cluster_id, "action": action.value,
                "decision_maker": "llm_autonomous", "pseudonym": pseudonym,
                "scope": "all", "reason": reason,
                **({"semantic_action": semantic_action.value} if getattr(self, "redaction_style", None) == "blackout" else {}),
            })
            superseded.update(original.cluster_id for original in group["parents"])
        if not replacements:
            return {"success": False, "error": unresolved[0]["error"] if unresolved else "No usable repair decisions",
                    "unresolved": unresolved, "failures": list(self.llm_detector.failures)}
        return {
            "success": True, "reviewed_candidates": len(candidates),
            "partial": bool(unresolved or self.llm_detector.failures), "unresolved": unresolved,
            "failures": list(self.llm_detector.failures),
            "clusters": [cluster for cluster in clusters if cluster.cluster_id not in superseded] + replacements,
            "decisions": [decision for decision in decisions if decision["cluster_id"] not in superseded] + replacement_decisions,
            "corrections": [{"text": cluster.canonical_text, "action": cluster.proposed_action.value} for cluster in replacements],
        }

    def _repair_graphic_regions(self, input_pdf, document, clusters, decisions, verification, pages):
        previous = [cluster for cluster in clusters if any(
            span.image_kind is not None and span.text.startswith("[visual_")
            and span.page_number in pages for span in cluster.spans)]
        replaced_ids = {cluster.cluster_id for cluster in previous}
        if any(decision.get("decision_maker") == "human" and decision["cluster_id"] in replaced_ids
               for decision in decisions):
            return {"success": False, "error": "Graphic repair cannot override a human-confirmed decision"}
        context = {"issues": verification.get("issues", [])[:50],
                   "previous_regions": [{"page": span.page_number, "bbox_pdf_points": span.image_bbox}
                                        for cluster in previous for span in cluster.spans],
                   "remaining_regions": [item for item in verification.get("repair_diagnostics", [])
                                         if item.get("graphic_bbox")],
                   "attempt": verification.get("repair_attempt", 1)}
        visual = self._review_visual_identities(input_pdf, document, page_numbers=pages, review_context=context)
        if not visual["success"]:
            return {"success": False, "error": "Graphic correction incomplete", "failures": visual["failures"]}
        updated_clusters = []
        removed_ids = set()
        for cluster in clusters:
            if cluster.cluster_id not in replaced_ids:
                updated_clusters.append(cluster)
                continue
            retained = [span for span in cluster.spans if not (
                span.image_kind is not None and span.text.startswith("[visual_") and span.page_number in pages)]
            if not retained:
                removed_ids.add(cluster.cluster_id)
                continue
            updated = cluster.model_copy(deep=True)
            updated.spans = retained
            updated.occurrences = [[span for span in occurrence if span in retained]
                                   for occurrence in (cluster.occurrences or Redactor._occurrence_groups(cluster.spans))]
            updated.occurrences = [occurrence for occurrence in updated.occurrences if occurrence]
            updated.total_occurrences = len(updated.occurrences)
            updated.pages = sorted({span.page_number for span in retained})
            updated_clusters.append(updated)
        updated_decisions = [decision for decision in decisions if decision["cluster_id"] not in removed_ids]
        for finding in visual["findings"]:
            cluster = EntityCluster(cluster_id=f"visual_repair_{uuid.uuid4().hex}",
                canonical_text=finding.entity_text, entity_type=finding.entity_type, confidence=1.0,
                proposed_action=ActionType.REMOVE, spans=finding.spans, occurrences=finding.occurrences,
                total_occurrences=len(finding.occurrences), pages=sorted({span.page_number for span in finding.spans}))
            updated_clusters.append(cluster)
            updated_decisions.append({"cluster_id": cluster.cluster_id, "action": "remove",
                                      "decision_maker": "auto", "reason": "Source-grounded visual verification repair"})
        self._required_graphic_regions = [span for span in getattr(self, "_required_graphic_regions", [])
            if not (span.page_number in pages and span.text.startswith("[visual_"))]
        self._required_graphic_regions.extend(span for finding in visual["findings"] for span in finding.spans)
        return {"success": True, "clusters": updated_clusters, "decisions": updated_decisions,
                "repair_kind": "graphic", "reviewed_pages": visual["reviewed_pages"]}

    def _run_autonomous_repair(
        self, input_pdf, output_pdf, document, clusters, decisions,
        application_results, verification_results, profile,
    ) -> Dict[str, Any]:
        attempts = []
        limit = min(3, max(0, int(self.settings_config.get("safety", {}).get(
            "autonomous_repair_max_attempts", 2,
        ))))
        for attempt_number in range(1, limit + 1):
            if verification_results.get("success"):
                break
            attempt = {
                "attempt": attempt_number,
                "issues_before": list(verification_results.get("issues", [])),
            }
            attempts.append(attempt)
            try:
                review = self._review_verification_issues(
                    input_pdf, output_pdf, document, clusters, decisions,
                    {**verification_results, "repair_attempt": attempt_number,
                     "previous_review_errors": [entry["review"] for entry in attempts[:-1] if "review" in entry][-1:]},
                    profile,
                )
                attempt["review"] = {
                    key: value for key, value in review.items()
                    if key not in {"clusters", "decisions"}
                }
                if not review.get("success"):
                    continue
                clusters, decisions = review["clusters"], review["decisions"]
                self._checkpoint_candidate_report(clusters=clusters, decisions=decisions)
                if self.settings_config.get("detection", {}).get("rule_first_enabled", False):
                    self._learn_confirmed_decisions(
                        document, clusters, decisions, document_id=input_pdf,
                    )
                application_results = self._run_application(
                    input_pdf, output_pdf, clusters, decisions,
                )
                if not application_results.get("success"):
                    verification_results = {
                        "success": False, "release_ready": False,
                        "issues": [application_results.get("error", "Repair application failed")],
                    }
                    attempt["application_error"] = application_results.get("error")
                    continue
                verification_results = self._run_verification(
                    input_pdf, output_pdf, clusters, decisions, application_results,
                )
                attempt["issues_after"] = list(verification_results.get("issues", []))
                attempt["success"] = verification_results.get("success", False)
            except Exception as exc:
                logger.exception("Autonomous repair attempt %d failed", attempt_number)
                attempt["error"] = str(exc)
                continue
        return {
            "clusters": clusters, "decisions": decisions,
            "application": application_results, "verification": verification_results,
            "attempts": attempts,
        }

    def _output_decisions(self, decisions):
        if getattr(self, "redaction_style", None) != "blackout":
            return decisions
        effective = []
        for decision in decisions:
            updated = dict(decision)
            if updated.get("action") in {"remove", "pseudonymize", "generalize"}:
                updated.setdefault("semantic_action", updated["action"])
                updated["action"] = "remove"
                updated["pseudonym"] = None
            effective.append(updated)
        return effective

    def _run_application(self, input_pdf, output_pdf, clusters, decisions) -> Dict[str, Any]:
        """Run application: redaction, pseudonymization, and metadata scrubbing."""
        previous_callback = getattr(self.redactor, "pseudonym_callback", None)
        report = getattr(self, "_pseudonym_csv_report", None)
        if report is not None:
            report.begin_application()
            self._checkpoint_pseudonym_report()
            self.redactor.pseudonym_callback = self._record_pseudonym_mapping
        try:
            redaction_result = self.redactor.redact_document(
                input_pdf, output_pdf, clusters, self._output_decisions(decisions)
            )

            if (
                not redaction_result.get("success")
                or redaction_result.get("skipped")
            ):
                details = redaction_result.get("skipped", [])
                return {
                    'success': False,
                    'error': redaction_result.get(
                        "error",
                        f"Redactor could not safely apply all targets: {details}",
                    ),
                    'redaction': redaction_result,
                }

            # Scrub metadata and hidden data
            metadata_scrubber_success = self.metadata_scrubber.scrub_all_metadata(
                output_pdf,
                **({"preserve_graphics": True}
                   if not self.settings_config.get("detection", {}).get("visual_identity_enabled", False) else {}),
            )

            if not metadata_scrubber_success:
                return {
                    'success': False,
                    'error': "Metadata scrubber failed"
                }

            return {
                'success': True,
                'redaction_applied': redaction_result,
                'metadata_scrubbed': metadata_scrubber_success
            }
        except Exception as e:
            logger.error(f"Application failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
        finally:
            if report is not None:
                self.redactor.pseudonym_callback = previous_callback

    @staticmethod
    def _output_signature(output_pdf: str) -> Optional[Tuple[int, int]]:
        output_path = Path(output_pdf)
        try:
            stat = output_path.stat()
        except FileNotFoundError:
            return None
        return stat.st_mtime_ns, stat.st_size

    @staticmethod
    def _quarantine_output(output_pdf: str) -> Optional[str]:
        """Move a failed autonomous output aside without overwriting quarantine data."""
        output_path = Path(output_pdf)
        if not output_path.is_file():
            return None
        quarantine_dir = output_path.parent / "quarantine"
        quarantine_dir.mkdir(parents=True, exist_ok=True)
        quarantine_path = quarantine_dir / output_path.name
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        suffix = 1
        while quarantine_path.exists():
            quarantine_path = quarantine_dir / (
                f"{output_path.stem}_{timestamp}_{suffix}"
                f"{output_path.suffix}"
            )
            suffix += 1
        os.replace(output_path, quarantine_path)
        logger.error("Moved failed autonomous output to quarantine: %s", quarantine_path)
        return str(quarantine_path)

    def _run_verification(
        self, input_pdf, output_pdf, clusters, decisions, application_results=None
    ) -> Dict[str, Any]:
        """Run global and scope-aware verification."""
        decisions = self._output_decisions(decisions)
        try:
            original_text = (
                self.verifier._document_text(input_pdf)
                if Path(input_pdf).is_file()
                else None
            )

            def fully_targeted(cluster, value):
                if original_text is None:
                    return True
                pattern = re.compile(
                    r"(?<!\w)" + re.escape(value.casefold()) + r"(?!\w)"
                )
                source_count = len(pattern.findall(original_text.casefold()))
                if not source_count:
                    return True
                occurrences = cluster.occurrences
                if not occurrences:
                    for span in sorted(
                        cluster.spans,
                        key=lambda item: (
                            item.page_number,
                            item.block_number,
                            item.line_number,
                            item.word_number,
                        ),
                    ):
                        previous = occurrences[-1][-1] if occurrences else None
                        if (
                            previous is None
                            or span.page_number != previous.page_number
                            or span.block_number != previous.block_number
                            or span.line_number != previous.line_number
                            or span.word_number != previous.word_number + 1
                        ):
                            occurrences.append([])
                        occurrences[-1].append(span)
                targeted_count = sum(
                    1
                    for occurrence in occurrences
                    if pattern.search(
                        " ".join(span.text for span in occurrence).casefold()
                    )
                )
                return targeted_count >= source_count

            expected_entities = [
                variant
                for cluster in clusters
                if cluster.entity_type.value != "headers_footers"
                # Version tokens are too generic for a document-wide text
                # search: the same value may legitimately occur in standards
                # or product references outside the targeted header/footer.
                and cluster.entity_type.value != "template_versions"
                for variant in cluster.variants
                if self._decision_for_cluster(cluster, decisions) in {
                    ActionType.REMOVE.value,
                    ActionType.PSEUDONYMIZE.value,
                    ActionType.GENERALIZE.value,
                }
                and fully_targeted(cluster, variant)
            ]
            run_redacted_sources = {
                " ".join(value.split()).casefold()
                for cluster in clusters
                if self._decision_for_cluster(cluster, decisions) in {
                    ActionType.REMOVE.value,
                    ActionType.PSEUDONYMIZE.value,
                    ActionType.GENERALIZE.value,
                }
                for value in [cluster.canonical_text, *cluster.variants]
                if fully_targeted(cluster, value)
            }
            base = self.verifier.verify_redaction(
                input_pdf, output_pdf, expected_entities=expected_entities
            )
            repair_diagnostics = []
            issues = (
                list(base.get("issues", []))
                + self.verifier.verify_graphic_regions(output_pdf, getattr(self, "_required_graphic_regions", []),
                                                      clusters, decisions, original_pdf=input_pdf)
                + self.verifier.verify_occurrences(output_pdf, clusters, decisions, original_pdf=input_pdf)
                + self.verifier.verify_action_fidelity(output_pdf, clusters, decisions)
                + self.verifier.find_collateral_loss(input_pdf, output_pdf, clusters, decisions, repair_diagnostics)
                + self.verifier.verify_named_supplier_scope(
                    input_pdf,
                    output_pdf,
                    self.settings_config.get("redaction_scope", {}).get(
                        "named_suppliers", "all_named"
                    ),
                    clusters,
                    decisions,
                    self.settings_config.get("redaction_scope", {}).get(
                        "named_supplier_allowlist", []
                    ),
                    repair_diagnostics,
                )
                + self.verifier.verify_standards_preserved(
                    input_pdf, output_pdf, clusters, decisions
                )
                + self.verifier.verify_mapping_leaks(
                    output_pdf,
                    {
                        pseudonym: source
                        for pseudonym, source in self.pseudonymizer.reverse_map.items()
                        if " ".join(source.split()).casefold()
                        in run_redacted_sources
                    },
                )
            )
            redaction_result = (
                (application_results or {}).get("redaction_applied", {})
            )
            coverage_ok = (
                redaction_result.get("success") is True
                and not redaction_result.get("skipped")
                and redaction_result.get("coverage", {}).get("complete") is True
                and redaction_result.get("coverage", {}).get("planned_words")
                == redaction_result.get("coverage", {}).get("emitted_words")
            )
            if not coverage_ok:
                issues.append("Redaction plan coverage is incomplete.")
            decision_by_id = {
                item.get("cluster_id"): item for item in decisions
            }
            unresolved_flags = [
                cluster.cluster_id
                for cluster in clusters
                if (
                    decision_by_id.get(cluster.cluster_id, {}).get("action")
                    in {ActionType.FLAG, ActionType.FLAG.value}
                    or (
                        cluster.proposed_action == ActionType.FLAG
                        and cluster.cluster_id not in decision_by_id
                    )
                )
            ]
            if unresolved_flags:
                issues.append(
                    "Unresolved FLAG decisions remain: "
                    + ", ".join(unresolved_flags)
                )
            visual_output_review = None
            if not issues and self.settings_config.get("detection", {}).get("visual_identity_enabled", False):
                output_document = extract_text_with_coordinates(output_pdf, ocr_identity_images=False)
                visual = self._review_visual_identities(output_pdf, output_document,
                    review_context={"purpose": "residual_graphics", "crop_review_version": 2})
                visual_output_review = {key: value for key, value in visual.items() if key != "findings"}
                if not visual["success"]:
                    for failure in visual["failures"]:
                        issues.append(f"Output graphic review incomplete on page {failure.get('page')}: {failure['error']}")
                for finding in visual.get("findings", []):
                    for span in finding.spans:
                        issues.append(f"Visible identity graphic remains on page {span.page_number} at {span.image_bbox}")
                        repair_diagnostics.append({"page": span.page_number, "graphic_bbox": span.image_bbox,
                                                   "kind": finding.evidence.get("visual_kind")})
            release_ready = not issues
            return {
                "success": release_ready,
                "release_ready": release_ready,
                "coverage_ok": coverage_ok,
                "unresolved_flags": unresolved_flags,
                "repair_diagnostics": repair_diagnostics,
                "issues": issues,
                "warnings": base.get("warnings", []),
                "verification_details": base,
                "visual_output_review": visual_output_review,
            }
        except Exception as e:
            logger.error(f"Verification failed: {e}")
            return {"success": False, "issues": [f"Verification error: {e}"], "error": str(e)}

    @staticmethod
    def _decision_for_cluster(cluster, decisions):
        for decision in decisions:
            if decision.get("cluster_id") == cluster.cluster_id:
                return decision.get("action")
        return None


def run_pipeline(input_pdf: str, output_pdf: str, mode: str = "hitl",
                 config_dir: str = "configs",
                 verbose: bool = False,
                 use_cache: bool = True,
                 redaction_style: Optional[str] = None,
                 visual_llm: bool = False) -> Dict[str, Any]:
    """
    Convenience function to run the redaction pipeline.

    Args:
        input_pdf: Path to input PDF
        output_pdf: Path to output PDF
        mode: Processing mode - "hitl" (human-in-the-loop) or "autonomous"
        verbose: Whether to log detailed information
        visual_llm: Opt in to graphic identity removal and source/output visual review.

    Returns:
        Processing results
    """
    if redaction_style and mode != "autonomous":
        raise ValueError("Blackout redaction is only available in autonomous mode")
    pipeline = RedactionPipeline(config_dir=config_dir, use_cache=use_cache)
    pipeline.settings_config.setdefault("detection", {})["visual_identity_enabled"] = visual_llm
    return pipeline.process_document(
        input_pdf, output_pdf, mode, verbose,
        **({"redaction_style": redaction_style} if redaction_style else {}),
    )