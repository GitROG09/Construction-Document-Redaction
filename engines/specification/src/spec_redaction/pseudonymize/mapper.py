"""
Pseudonymization manager for consistent entity replacement.
"""
from typing import Dict, List, Optional, Set
from ..models.cluster import EntityCluster
from ..models.finding import EntityType
from ..concurrency import atomic_write_text, shared_state_lock
import json
import os
import hashlib
import logging
import re

logger = logging.getLogger(__name__)


class Pseudonymizer:
    """Manages consistent pseudonym mapping for entities."""

    def __init__(self, namespace_prefix: str = "Entity",
                 scope: str = "project",
                 mapping_file_path: Optional[str] = None,
                 labels: Optional[Dict[str, str]] = None):
        """
        Initialize the pseudonymizer.

        Args:
            namespace_prefix: Prefix for generated pseudonyms (e.g., "Entity" -> "EntityA")
            scope: Scope of consistency ("document", "project", "global")
            mapping_file_path: Path to save/load mapping persistence
        """
        self.namespace_prefix = namespace_prefix
        self.labels = labels or {}
        self.scope = scope
        self.mapping_file_path = mapping_file_path
        self.forward_map: Dict[str, str] = {}  # type:normalized value -> pseudonym
        self.reverse_map: Dict[str, str] = {}  # pseudonym -> real_name
        self.counter: Dict[str, int] = {}  # track usage per entity type
        self._load_mapping()

    def _load_mapping(self, strict: bool = False) -> None:
        """Load existing mapping from file if it exists."""
        if self.mapping_file_path and os.path.exists(self.mapping_file_path):
            try:
                with open(self.mapping_file_path, 'r', encoding='utf-8') as f:
                    contents = f.read()
                    data = json.loads(contents) if contents.strip() else {}
                    self.forward_map = data.get('forward_map', {})
                    self.reverse_map = data.get('reverse_map', {})
                    self.counter = data.get('counter', {})
                logger.debug(f"Loaded pseudonym mapping from {self.mapping_file_path}")
            except Exception as e:
                if strict:
                    raise
                logger.warning(f"Could not load mapping file: {e}")
        elif self.mapping_file_path:
            self.forward_map = {}
            self.reverse_map = {}
            self.counter = {}

    def _save_mapping(self) -> None:
        """Save mapping to file."""
        if self.mapping_file_path:
            try:
                data = {
                    'forward_map': self.forward_map,
                    'reverse_map': self.reverse_map,
                    'counter': self.counter
                }
                atomic_write_text(self.mapping_file_path, json.dumps(data, indent=2))
                logger.info(f"Saved pseudonym mapping to {self.mapping_file_path}")
            except Exception as e:
                logger.error(f"Could not save mapping file: {e}")
                raise

    def get_pseudonym(self, entity_text: str, entity_type: EntityType,
                      entity_id: Optional[str] = None) -> str:
        """
        Get or create a pseudonym for an entity.

        Args:
            entity_text: The real entity text
            entity_type: The type of entity

        Returns:
            Consistent pseudonym for this entity
        """
        with shared_state_lock():
            self._load_mapping(strict=True)
            return self._get_pseudonym(entity_text, entity_type, entity_id)

    def _is_compatible_owner(self, existing: Optional[str], candidate: Optional[str]) -> bool:
        """Check whether two entity descriptions represent the same entity/owner."""
        if not existing or not candidate:
            return True
        if existing == candidate:
            return True

        norm_e = " ".join(re.findall(r"[a-z0-9]+", existing.casefold()))
        norm_c = " ".join(re.findall(r"[a-z0-9]+", candidate.casefold()))
        if norm_e == norm_c:
            return True

        try:
            from ..detection.identity import organization_key
            k1 = organization_key(existing)
            k2 = organization_key(candidate)
            if k1 and k2:
                if k1 == k2:
                    return True
                w1 = k1.split()
                w2 = k2.split()
                if len(w1) >= 2 and len(w2) >= 2:
                    if k1.startswith(k2) or k2.startswith(k1) or k1.endswith(k2) or k2.endswith(k1):
                        return True
        except Exception:
            pass

        return False

    def _get_pseudonym(self, entity_text, entity_type, entity_id):
        # Check if we already have a mapping
        entity_type_key = entity_type.value if hasattr(entity_type, 'value') else str(entity_type)
        normalized = " ".join(entity_text.casefold().strip().rstrip(".").split())
        map_key = (
            f"entity:{entity_id}"
            if entity_id
            else f"{entity_type_key}:{normalized}"
        )
        if map_key in self.forward_map:
            return self.forward_map[map_key]

        # Check secondary key if entity_id was provided
        if entity_id and f"{entity_type_key}:{normalized}" in self.forward_map:
            pseudonym = self.forward_map[f"{entity_type_key}:{normalized}"]
            self.forward_map[map_key] = pseudonym
            return pseudonym

        # Check by organization identity if not provided
        try:
            from ..detection.identity import organization_id, is_company_type
            if is_company_type(entity_type):
                org_key = f"entity:{organization_id(entity_text)}"
                if org_key in self.forward_map:
                    pseudonym = self.forward_map[org_key]
                    self.forward_map[map_key] = pseudonym
                    return pseudonym
        except Exception:
            pass

        label = self.labels.get(entity_type_key, self.namespace_prefix).upper()
        if label not in self.counter:
            self.counter[label] = 0
        self.counter[label] += 1
        pseudonym = f"{label}_{self.counter[label]}"

        # Store the mapping
        self.forward_map[map_key] = pseudonym
        self.reverse_map.setdefault(pseudonym, entity_text)

        # Save mapping periodically
        self._save_mapping()

        logger.debug(f"Created pseudonym '{pseudonym}' for '{entity_text}' ({entity_type_key})")
        return pseudonym

    def get_real_name(self, pseudonym: str) -> Optional[str]:
        """
        Get the real name from a pseudonym.

        Args:
            pseudonym: The pseudonym to look up

        Returns:
            Real name or None if not found
        """
        return self.reverse_map.get(pseudonym)

    def register_pseudonym(
        self,
        entity_text: str,
        entity_type: EntityType,
        pseudonym: str,
        entity_id: Optional[str] = None,
    ) -> None:
        """Persist a reviewer-selected pseudonym for future consistent use."""
        with shared_state_lock():
            self._load_mapping(strict=True)
            self._register_pseudonym(entity_text, entity_type, pseudonym, entity_id)

    def _register_pseudonym(self, entity_text, entity_type, pseudonym, entity_id):
        if not pseudonym.strip():
            raise ValueError("A custom pseudonym cannot be empty")
        entity_type_key = (
            entity_type.value if hasattr(entity_type, "value") else str(entity_type)
        )
        normalized = " ".join(entity_text.casefold().strip().rstrip(".").split())
        map_key = (
            f"entity:{entity_id}"
            if entity_id
            else f"{entity_type_key}:{normalized}"
        )
        existing_owner = self.reverse_map.get(pseudonym)
        existing_keys = {
            key for key, value in self.forward_map.items() if value == pseudonym
        }
        if (
            existing_owner is not None
            and not self._is_compatible_owner(existing_owner, entity_text)
            and map_key not in existing_keys
        ):
            compatible_with_any = False
            for k in existing_keys:
                raw_k_text = k.split(":", 1)[-1] if ":" in k else k
                if self._is_compatible_owner(raw_k_text, entity_text):
                    compatible_with_any = True
                    break
            if not compatible_with_any:
                raise ValueError(
                    f"Pseudonym '{pseudonym}' is already assigned to another entity"
                )
        self.forward_map[map_key] = pseudonym
        self.reverse_map.setdefault(pseudonym, entity_text)
        self._save_mapping()

    def is_pseudonymized(
        self,
        entity_text: str,
        entity_id: Optional[str] = None,
    ) -> bool:
        """
        Check if an entity has been pseudonymized.

        Args:
            entity_text: The entity text to check

        Returns:
            True if entity has a pseudonym mapping
        """
        if entity_id:
            return f"entity:{entity_id}" in self.forward_map
        normalized = " ".join(entity_text.casefold().strip().rstrip(".").split())
        return any(
            key.endswith(f":{normalized}")
            for key in self.forward_map
        )

    def get_mapping(self) -> Dict[str, str]:
        """
        Get a copy of the forward mapping.

        Returns:
            Dictionary mapping real names to pseudonyms
        """
        return self.forward_map.copy()

    def clear_mapping(self) -> None:
        """Clear all mappings."""
        with shared_state_lock():
            self.forward_map.clear()
            self.reverse_map.clear()
            self.counter.clear()
            self._save_mapping()
        logger.info("Cleared pseudonym mapping")

    def anonymize_cluster(self, cluster: EntityCluster) -> EntityCluster:
        """
        Create an anonymized version of a cluster (for testing or sharing).

        Args:
            cluster: The original cluster

        Returns:
            New cluster with pseudonymized canonical text and variants
        """
        # Create a copy of the cluster
        anonymized_cluster = EntityCluster(
            cluster_id=cluster.cluster_id,
            canonical_text=self.get_pseudonym(
                cluster.canonical_text, cluster.entity_type, cluster.entity_id
            ),
            variants=[
                self.get_pseudonym(v, cluster.entity_type, cluster.entity_id)
                for v in cluster.variants
            ],
            entity_type=cluster.entity_type,
            total_occurrences=cluster.total_occurrences,
            pages=cluster.pages.copy(),
            proposed_action=cluster.proposed_action,
            proposed_by=cluster.proposed_by,
            confidence=cluster.confidence,
            reason=cluster.reason,
            spans=cluster.spans.copy(),  # Spans remain the same
            occurrences=[occurrence.copy() for occurrence in cluster.occurrences],
            context_snippets=cluster.context_snippets.copy()
        )
        return anonymized_cluster