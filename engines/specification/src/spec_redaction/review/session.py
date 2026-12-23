"""Persistent review-session storage for resumable HITL workflows."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from ..models.cluster import EntityCluster


class ReviewSessionError(RuntimeError):
    """Raised when a review session is missing or cannot be persisted safely."""


class ReviewSession:
    """Store prepared clusters and reviewer decisions on disk."""

    SESSION_FILENAME = "session.json"
    CLUSTERS_FILENAME = "clusters.json"
    DECISIONS_FILENAME = "decisions.json"
    CONSIDERED_KEPT_FILENAME = "considered_but_kept.json"
    AUDIT_FILENAME = "audit_log.jsonl"

    def __init__(self, directory: str | os.PathLike[str]):
        self.directory = Path(directory)

    @classmethod
    def create(
        cls,
        directory: str | os.PathLike[str],
        *,
        input_path: str,
        output_path: str,
        document_hash: Optional[str] = None,
        config_hash: Optional[str] = None,
        pipeline_version: Optional[str] = None,
        visual_llm: Optional[bool] = None,
    ) -> "ReviewSession":
        session = cls(directory)
        session.directory.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc).isoformat()
        session._write_json(
            cls.SESSION_FILENAME,
            {
                "session_id": session.directory.name,
                "status": "prepared",
                "input_path": input_path,
                "output_path": output_path,
                "created_at": now,
                "updated_at": now,
                "document_hash": document_hash,
                "config_hash": config_hash,
                "pipeline_version": pipeline_version,
                **({"visual_llm": visual_llm} if visual_llm is not None else {}),
            },
        )
        session._write_json(cls.DECISIONS_FILENAME, {})
        session._write_json(cls.CONSIDERED_KEPT_FILENAME, [])
        session._append_audit({"event": "session_created", "timestamp": now})
        return session

    @classmethod
    def load(cls, directory: str | os.PathLike[str]) -> "ReviewSession":
        session = cls(directory)
        if not (session.directory / cls.SESSION_FILENAME).is_file():
            raise ReviewSessionError(
                f"Review session does not exist: {session.directory}"
            )
        return session

    def save_clusters(
        self,
        clusters: Iterable[EntityCluster],
        considered_but_kept: Optional[Iterable[Dict[str, Any]]] = None,
    ) -> None:
        self._ensure_exists()
        self._write_json(
            self.CLUSTERS_FILENAME,
            [cluster.model_dump(mode="json") for cluster in clusters],
        )
        self._write_json(
            self.CONSIDERED_KEPT_FILENAME,
            list(considered_but_kept or []),
        )
        self.update_status("in_review")

    def load_metadata(self) -> Dict[str, Any]:
        return self._read_json(self.SESSION_FILENAME)

    def load_clusters(self) -> List[EntityCluster]:
        return [
            EntityCluster.model_validate(item)
            for item in self._read_json(self.CLUSTERS_FILENAME)
        ]

    def load_decisions(self) -> Dict[str, Dict[str, Any]]:
        return self._read_json(self.DECISIONS_FILENAME)

    def load_considered_but_kept(self) -> List[Dict[str, Any]]:
        return self._read_json(self.CONSIDERED_KEPT_FILENAME)

    def save_decision(self, cluster_id: str, decision: Dict[str, Any]) -> None:
        self.save_decisions({cluster_id: decision})

    def save_decisions(self, decisions: Dict[str, Dict[str, Any]]) -> None:
        """Atomically save multiple decisions and append one audit event per change."""
        current = self.load_decisions()
        current.update(decisions)
        self._write_json(self.DECISIONS_FILENAME, current)
        timestamp = datetime.now(timezone.utc).isoformat()
        for cluster_id, decision in decisions.items():
            self._append_audit(
                {
                    "event": "decision_updated",
                    "cluster_id": cluster_id,
                    "decision": decision,
                    "timestamp": timestamp,
                }
            )

    def update_status(self, status: str) -> None:
        metadata = self.load_metadata()
        metadata["status"] = status
        metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._write_json(self.SESSION_FILENAME, metadata)

    def save_llm_usage(
        self,
        usage: Dict[str, int],
        deployment: str,
        api_version: str,
        run_id: Optional[str] = None,
    ) -> None:
        """Persist preparation usage and its ledger identity for resumable review."""
        metadata = self.load_metadata()
        metadata["llm_usage"] = dict(usage)
        metadata["llm_deployment"] = deployment
        metadata["llm_api_version"] = api_version
        if run_id is not None:
            metadata["llm_usage_run_id"] = run_id
        metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._write_json(self.SESSION_FILENAME, metadata)

    def _ensure_exists(self) -> None:
        if not self.directory.is_dir():
            raise ReviewSessionError(f"Review session directory is missing: {self.directory}")

    def _read_json(self, filename: str) -> Any:
        self._ensure_exists()
        path = self.directory / filename
        if not path.is_file():
            raise ReviewSessionError(f"Review session file is missing: {path}")
        try:
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ReviewSessionError(f"Unable to read review session file: {path}") from exc

    def _write_json(self, filename: str, value: Any) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / filename
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=self.directory
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(value, handle, indent=2, ensure_ascii=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, target)
        except OSError as exc:
            try:
                os.unlink(temporary_name)
            except OSError:
                pass
            raise ReviewSessionError(f"Unable to write review session file: {target}") from exc

    def _append_audit(self, event: Dict[str, Any]) -> None:
        path = self.directory / self.AUDIT_FILENAME
        try:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=True) + "\n")
        except OSError as exc:
            raise ReviewSessionError(f"Unable to append review audit log: {path}") from exc
