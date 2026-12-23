"""Persist reviewed entity decisions for deterministic matching on later runs."""

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from ..concurrency import atomic_write_text, shared_state_lock
from .identity import literal_name_pattern, source_confirms_alias

logger = logging.getLogger(__name__)

_COMPANY_TYPES = {
    "owner_client_name",
    "architect_firm_name",
    "engineer_firm_name",
    "consultant_firm_name",
    "cm_gc_firm_name",
    "commissioning_agent_name",
    "named_subcontractor",
    "named_supplier",
    "basis_of_design",
}
_SCOPES = {"document", "project", "global"}
_GLOBAL_KEEP_TYPES = {
    "masterformat_structure",
    "astm_ansi_references",
    "execution_requirements",
    "generic_submittals",
    "code_standards",
    "definitions_abbreviations",
    "role_references",
    "generic_manufacturers",
}


def normalize_name(value: str) -> str:
    """Normalize punctuation and whitespace for lexicon identity keys."""
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


class LearnedLexicon:
    """A small JSONL lexicon with confirmation and scope-aware activation."""

    def __init__(self, path: str | os.PathLike[str], min_support: int = 2):
        self.path = Path(path)
        self.min_support = min_support
        self.entries = self._load()

    @staticmethod
    def document_hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _load(self, strict: bool = False) -> List[Dict[str, Any]]:
        if not self.path.is_file():
            return []
        entries = []
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        logger.warning(
                            "Skipping malformed learned lexicon row %s:%d",
                            self.path,
                            line_number,
                        )
                        continue
                    if (
                        isinstance(entry, dict)
                        and entry.get("norm")
                        and entry.get("entity_type")
                        and entry.get("action")
                    ):
                        entries.append(entry)
        except OSError as exc:
            if strict:
                raise
            logger.warning("Could not read learned lexicon %s: %s", self.path, exc)
        return entries

    def record_decision(
        self,
        text: str,
        entity_type: str,
        action: str,
        *,
        source: str,
        document_text: str,
        scope: Optional[str] = None,
        project_id: Optional[str] = None,
        aliases: Optional[Iterable[str]] = None,
        document_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> bool:
        """Record a confirmed human decision or an autonomous LLM decision."""
        with shared_state_lock():
            self.entries = self._load(strict=True)
            return self._record_decision(
                text, entity_type, action, source=source,
                document_text=document_text, scope=scope, project_id=project_id,
                aliases=aliases, document_id=document_id, run_id=run_id,
            )

    def record_decisions(self, decisions: Iterable[Dict[str, Any]]) -> List[bool]:
        """Commit one completed review batch using the existing decision rules."""
        with shared_state_lock():
            self.entries = self._load(strict=True)
            hashes = {}
            normalized_sources = {}
            alias_owners = self._index_alias_owners(self.entries)
            results = []
            try:
                for decision in decisions:
                    text = decision["document_text"]
                    if text not in hashes:
                        hashes[text] = self.document_hash(text)
                        normalized_sources[text] = " ".join(text.split())
                    results.append(self._record_decision(
                        decision["text"], decision["entity_type"], decision["action"],
                        source=decision["source"], document_text=text,
                        scope=decision.get("scope"), project_id=decision.get("project_id"),
                        aliases=decision.get("aliases"), document_id=decision.get("document_id"),
                        run_id=decision.get("run_id"), persist=False, doc_hash=hashes[text],
                        normalized_source=normalized_sources[text], alias_owners=alias_owners,
                    ))
                if any(results):
                    self._save()
            except BaseException:
                self.entries = self._load(strict=True)
                raise
            return results

    def _record_decision(
        self, text, entity_type, action, *, source, document_text,
            scope, project_id, aliases, document_id, run_id, persist=True, doc_hash=None,
            normalized_source=None, alias_owners=None,
    ):
        display = " ".join(text.split()).strip()
        norm = normalize_name(display)
        entity_type = str(getattr(entity_type, "value", entity_type))
        action = str(getattr(action, "value", action))
        source = "human" if source == "human" else "llm"
        if len(norm) < 3 or action not in {"remove", "pseudonymize", "generalize", "keep"}:
            return False

        if scope is None:
            if action == "keep":
                scope = (
                    "global" if entity_type in _GLOBAL_KEEP_TYPES else "document"
                )
            else:
                scope = "global" if entity_type in _COMPANY_TYPES else "document"
        if scope not in _SCOPES:
            raise ValueError(f"Unsupported learned lexicon scope: {scope}")
        if scope == "project" and not project_id:
            raise ValueError("Project-scoped lexicon entries require project_id")
        if source != "human":
            normalized_source = normalized_source if normalized_source is not None else " ".join(document_text.split())
            if not re.search(literal_name_pattern(display), normalized_source, re.I):
                logger.warning("Not learning an identity absent from the source: %s", display)
                return False

        if doc_hash is None:
            doc_hash = self.document_hash(document_text)
        support_id = self.document_hash(document_id or doc_hash)
        entry_key = (
            norm,
            entity_type,
            scope,
            project_id or "",
            doc_hash if scope == "document" else "",
        )
        existing = next(
            (
                entry
                for entry in self.entries
                if (
                    entry.get("norm"),
                    entry.get("entity_type"),
                    entry.get("scope", "global"),
                    entry.get("project_id") or "",
                    entry.get("document_hash", "")
                    if entry.get("scope") == "document" else "",
                ) == entry_key
            ),
            None,
        )
        if existing is None:
            existing = {
                "text": display,
                "aliases": [],
                "norm": norm,
                "entity_type": entity_type,
                "action": action,
                "support": 0,
                "source": source,
                "scope": scope,
                "project_id": project_id,
                "document_hash": doc_hash,
                "documents": [],
            }
            if run_id and source == "llm":
                existing["learning_run_id"] = run_id
            self.entries.append(existing)
        elif existing.get("action") != action:
            own_checkpoint = (
                run_id and existing.get("learning_run_id") == run_id
                and existing.get("source") != "human"
                and existing.get("documents") == [support_id]
            )
            if source != "human" and not own_checkpoint:
                return False
            existing.update(action=action, support=0, documents=[], source=source)

        documents = existing.setdefault("documents", [])
        if alias_owners is None:
            alias_owners = self._index_alias_owners(self.entries)
        for alias in aliases or [] if source == "human" or existing.get("source") != "human" else []:
            if not isinstance(alias, str):
                continue
            alias_text = " ".join(alias.split()).strip()
            alias_norm = normalize_name(alias_text)
            if alias_norm and alias_text.casefold() != display.casefold():
                if source != "human" and not source_confirms_alias(display, alias_text, document_text):
                    logger.warning("Not learning an unverified alias: %s -> %s", display, alias_text)
                    continue
                conflicts = [owner for owner in alias_owners.get(alias_norm, [])
                             if owner is not existing and normalize_name(owner.get("text", "")) != norm
                             and self._scopes_overlap(existing, owner)]
                if conflicts:
                    logger.warning("Not learning an alias already owned by another identity: %s", alias_text)
                    continue
                alias_values = existing.setdefault("aliases", [])
                if alias_text not in alias_values:
                    alias_values.append(alias_text)
                    alias_owners.setdefault(alias_norm, []).append(existing)
        alias_owners.setdefault(norm, []).append(existing)
        if support_id not in documents:
            documents.append(support_id)
        existing["support"] = len(documents)
        if source == "human":
            existing["source"] = "human"
            existing["text"] = display
        if persist:
            self._save()
        return True

    def active_entries(
        self,
        *,
        document_hash: Optional[str] = None,
        project_id: Optional[str] = None,
        action: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return confirmed or cross-document-supported entries in scope."""
        active = []
        for entry in self.entries:
            if entry.get("source") != "human" and (
                entry.get("action") not in {"remove", "pseudonymize", "generalize", "keep"}
                or entry.get("classification_rejected")
                or entry.get("llm_verdict") == "uncertain"
            ):
                continue
            if action is not None and entry.get("action") != action:
                continue
            scope = entry.get("scope", "global")
            if scope == "document" and entry.get("document_hash") != document_hash:
                continue
            if scope == "project" and entry.get("project_id") != project_id:
                continue
            if entry.get("source") == "human" or int(entry.get("support", 0)) >= self.min_support:
                active.append(entry)
        return active

    def find_matches(
        self,
        text: str,
        *,
        document_hash: Optional[str] = None,
        project_id: Optional[str] = None,
        action: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Find active lexicon values with exact case-insensitive boundaries."""
        matches = []
        all_active = self.active_entries(document_hash=document_hash, project_id=project_id)
        alias_owners = self._index_alias_owners(all_active)
        entries = sorted(
            [entry for entry in all_active if action is None or entry.get("action") == action],
            key=lambda entry: len(entry.get("text", "")),
            reverse=True,
        )
        patterns = {}
        for entry in entries:
            for value in dict.fromkeys(
                [entry.get("text", ""), *entry.get("aliases", [])]
            ):
                value = value.strip()
                if not value:
                    continue
                key = value.casefold()
                if key not in patterns:
                    patterns[key] = re.compile(literal_name_pattern(value), re.IGNORECASE)
                pattern = patterns[key]
                owners = {(normalize_name(owner.get("text", "")), owner.get("entity_type"), owner.get("action"))
                          for owner in alias_owners.get(normalize_name(value), [])}
                conflict = entry.get("source") != "human" and len(owners) > 1
                for match in pattern.finditer(text):
                    matches.append({
                        **entry,
                        "action": "flag" if conflict else entry["action"],
                        "alias_conflict": conflict,
                        "matched_text": match.group(),
                        "start": match.start(),
                        "end": match.end(),
                    })
        return sorted(matches, key=lambda match: (match["start"], match["end"]))

    @staticmethod
    def _index_alias_owners(entries):
        owners = {}
        for entry in entries:
            for value in dict.fromkeys([entry.get("text", ""), *entry.get("aliases", [])]):
                if isinstance(value, str) and normalize_name(value):
                    owners.setdefault(normalize_name(value), []).append(entry)
        return owners

    @staticmethod
    def _scopes_overlap(first, second):
        if first.get("scope") == second.get("scope") == "document":
            return first.get("document_hash") == second.get("document_hash")
        if first.get("scope") == second.get("scope") == "project":
            return first.get("project_id") == second.get("project_id")
        return True

    def _save(self) -> None:
        atomic_write_text(
            self.path,
            ''.join(json.dumps(entry, ensure_ascii=True) + '\n' for entry in self.entries),
        )
