"""Per-run CSV snapshots of candidates, review outcomes, and pseudonym mappings."""
import csv
import io
import json
from pathlib import Path

from ..concurrency import atomic_write_text
from ..models.enums import ActionType, DetectionSource, EntityType
from ..models.finding import Finding


def _value(value):
    return str(getattr(value, "value", value)) if value is not None else ""


def _span_key(span):
    return (
        span.page_number, span.start_char, span.end_char,
        tuple(span.bbox), _value(span.image_kind),
    )


def _safe_cell(value):
    if isinstance(value, str) and (
        value.lstrip().startswith(("=", "+", "-", "@"))
        or value.startswith(("\t", "\r", "\n"))
    ):
        return "'" + value
    return value


class CandidateCSVReport:
    """Keep raw detections independent of later policy mutations."""

    fields = (
        "run_id", "input_pdf", "output_pdf", "mode", "operation", "run_status",
        "candidate_id", "entity_text", "entity_type", "detection_source",
        "candidate_stage", "confidence", "llm_confidence", "pages",
        "occurrence_count", "context", "proposed_action", "llm_action",
        "learned_action", "rule_id", "reason", "evidence", "locations",
        "cluster_ids", "decision_status", "final_action", "semantic_action",
        "decision_maker", "replacement_text",
    )

    def __init__(self, path, *, input_pdf, output_pdf, run_id, mode, operation):
        self.path = Path(path)
        self.metadata = {
            "run_id": run_id, "input_pdf": str(input_pdf),
            "output_pdf": str(output_pdf), "mode": mode, "operation": operation,
        }
        self._findings = {}
        self._clusters = None
        self._decisions = {}

    def add_findings(self, findings, *, stage):
        for finding in findings:
            key = (
                finding.entity_text, _value(finding.entity_type), _value(finding.source),
                tuple(sorted({_span_key(span) for span in finding.spans})),
            )
            previous = self._findings.get(key)
            stages = set(previous[1]) if previous else set()
            stages.add(stage)
            self._findings[key] = (finding.model_copy(deep=True), stages)

    def add_kept(self, items):
        for item in items:
            if not isinstance(item, dict) or not item.get("entity_text"):
                continue
            try:
                entity_type = EntityType(item["entity_type"])
            except (KeyError, ValueError):
                continue
            if any(
                finding.entity_text == item["entity_text"]
                and _value(finding.entity_type) == entity_type.value
                and _value(finding.source) == DetectionSource.LLM.value
                for finding, _stages in self._findings.values()
            ):
                continue
            self.add_findings([Finding(
                entity_text=item["entity_text"], entity_type=entity_type,
                source=DetectionSource.LLM, llm_action=ActionType.KEEP,
                confidence={"high": 0.9, "medium": 0.7, "low": 0.4}.get(item.get("confidence"), 0.4),
                llm_confidence=item.get("confidence"), reason=item.get("reason"),
                evidence={"considered_but_kept": True},
            )], stage="llm_considered_keep")

    def add_clusters(self, clusters):
        for cluster in clusters:
            sources = cluster.sources or [DetectionSource.HUMAN]
            for source in sources:
                covered = set()
                for finding, _stages in self._findings.values():
                    if _value(finding.entity_type) == _value(cluster.entity_type) and _value(finding.source) == _value(source):
                        covered.update(_span_key(span) for span in finding.spans)
                keys = {_span_key(span) for span in cluster.spans}
                if keys and keys <= covered:
                    continue
                self.add_findings([Finding(
                    entity_text=cluster.canonical_text, entity_type=cluster.entity_type,
                    source=source, confidence=cluster.confidence, spans=cluster.spans,
                    occurrences=cluster.occurrences, recommended_action=cluster.proposed_action,
                    llm_action=cluster.llm_action, policy_action=cluster.policy_action,
                    learned_action=cluster.learned_action, llm_confidence=cluster.llm_confidence,
                    reason=cluster.reason, context_snippet="\n...\n".join(cluster.context_snippets),
                    evidence={"review_cluster": True, "source_unavailable": not bool(cluster.sources)},
                )], stage="review_clusters")

    def write(self, *, status, clusters=None, decisions=None):
        if clusters is not None:
            self._clusters = list(clusters)
        if decisions is not None:
            self._decisions = {item["cluster_id"]: item for item in decisions}
        cluster_index = {}
        text_index = {}
        for cluster in self._clusters or []:
            for span in cluster.spans:
                cluster_index.setdefault(_span_key(span), set()).add(cluster.cluster_id)
            for text in [cluster.canonical_text, *cluster.variants]:
                text_index.setdefault(text.casefold(), set()).add(cluster.cluster_id)

        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=self.fields)
        writer.writeheader()
        for number, (finding, stages) in enumerate(self._findings.values(), start=1):
            keys = {_span_key(span) for span in finding.spans}
            cluster_ids = set()
            for key in keys:
                cluster_ids.update(cluster_index.get(key, ()))
            if not keys:
                cluster_ids.update(text_index.get(finding.entity_text.casefold(), ()))
            reviewed = [self._decisions[key] for key in sorted(cluster_ids) if key in self._decisions]
            if reviewed:
                complete = all(
                    any(cluster_id in self._decisions for cluster_id in cluster_index.get(key, ()))
                    for key in keys
                ) and len(reviewed) == len(cluster_ids)
                decision_status = "reviewed" if complete else "partially_reviewed"
            elif cluster_ids:
                decision_status = "pending_review"
            else:
                decision_status = "not_selected" if self._clusters is not None else "pending"

            def joined(field):
                return ";".join(sorted({_value(item.get(field)) for item in reviewed if item.get(field)}))

            row = dict(
                self.metadata, run_status=status, candidate_id=f"candidate_{number}",
                entity_text=finding.entity_text, entity_type=_value(finding.entity_type),
                detection_source="unknown" if finding.evidence.get("source_unavailable") else _value(finding.source),
                candidate_stage=";".join(sorted(stages)),
                confidence=finding.confidence, llm_confidence=finding.llm_confidence or "",
                pages=";".join(str(page) for page in sorted({span.page_number for span in finding.spans})),
                occurrence_count=len(finding.occurrences) if finding.occurrences else int(bool(finding.spans)),
                context=finding.context_snippet or "",
                proposed_action=_value(finding.recommended_action or finding.learned_action or finding.llm_action or finding.policy_action),
                llm_action=_value(finding.llm_action), learned_action=_value(finding.learned_action),
                rule_id=finding.evidence.get("rule_id", ""), reason=finding.reason or "",
                evidence=json.dumps(finding.evidence, ensure_ascii=False, default=str),
                locations=json.dumps([
                    {"page": span.page_number, "start_char": span.start_char,
                     "end_char": span.end_char, "bbox": list(span.bbox),
                     "image_kind": _value(span.image_kind)}
                    for span in finding.spans
                ], ensure_ascii=False),
                cluster_ids=";".join(sorted(cluster_ids)), decision_status=decision_status,
                final_action=joined("action"), semantic_action=joined("semantic_action"),
                decision_maker=joined("decision_maker"),
                replacement_text=joined("pseudonym") or joined("replacement_text"),
            )
            writer.writerow({field: _safe_cell(value) for field, value in row.items()})
        atomic_write_text(self.path, "\ufeff" + stream.getvalue(), newline="")
        return str(self.path)


class PseudonymCSVReport:
    """Record only replacements selected for insertion in this PDF run."""

    fields = (
        "run_id", "input_pdf", "output_pdf", "mode", "operation", "run_status",
        "application_attempt", "mapping_status", "pseudonym", "original_identity",
        "document_text", "entity_type", "entity_id", "aliases", "pages", "cluster_ids",
    )

    def __init__(self, path, *, input_pdf, output_pdf, run_id, mode, operation):
        self.path = Path(path)
        self.metadata = {
            "run_id": run_id, "input_pdf": str(input_pdf),
            "output_pdf": str(output_pdf), "mode": mode, "operation": operation,
        }
        self._attempt = 0
        self._mappings = {}

    def begin_application(self):
        self._attempt += 1

    def record_mapping(self, cluster, pseudonym, page_number, *, original_identity=None):
        if not self._attempt:
            self.begin_application()
        key = (
            self._attempt, pseudonym, _value(cluster.entity_id),
            _value(cluster.entity_type), cluster.canonical_text,
        )
        row = self._mappings.setdefault(key, {
            "application_attempt": self._attempt, "pseudonym": pseudonym,
            "original_identity": original_identity or cluster.canonical_text,
            "document_text": cluster.canonical_text, "entity_type": _value(cluster.entity_type),
            "entity_id": _value(cluster.entity_id), "aliases": set(),
            "pages": set(), "cluster_ids": set(),
        })
        row["aliases"].update([cluster.canonical_text, *cluster.variants])
        row["pages"].add(page_number)
        row["cluster_ids"].add(cluster.cluster_id)

    def write(self, *, status):
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=self.fields)
        writer.writeheader()
        for mapping in self._mappings.values():
            row = dict(
                self.metadata, **mapping, run_status=status,
                mapping_status=("current_attempt" if mapping["application_attempt"] == self._attempt else "superseded_attempt"),
            )
            row["aliases"] = json.dumps(sorted(mapping["aliases"]), ensure_ascii=False)
            row["pages"] = ";".join(str(page) for page in sorted(mapping["pages"]))
            row["cluster_ids"] = ";".join(sorted(mapping["cluster_ids"]))
            writer.writerow({field: _safe_cell(value) for field, value in row.items()})
        atomic_write_text(self.path, "\ufeff" + stream.getvalue(), newline="")
        return str(self.path)