"""
True PDF redaction and text replacement functionality.
"""
from dataclasses import dataclass, replace
import fitz  # PyMuPDF
from typing import List, Dict, Any, Optional, Tuple
from ..models.cluster import EntityCluster, ActionType
from ..models.enums import PROTECTION_RANK, EntityType
from ..models.document import Span
from ..pseudonymize.mapper import Pseudonymizer
import logging

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class _WordAssignment:
    span: Span
    cluster: EntityCluster
    action: ActionType
    occurrence_key: Tuple[str, int, int]


class Redactor:
    """Handles true PDF redaction (removing text from content stream) and pseudonymization."""

    def __init__(self, pseudonymizer: Optional[Pseudonymizer] = None):
        """
        Initialize the redactor.

        Args:
            pseudonymizer: Optional pseudonymizer for generating replacements
        """
        self.pseudonymizer = pseudonymizer
        self._custom_pseudonyms: Dict[str, str] = {}
        self.pseudonym_callback = None
        logger.info("Redactor initialized")

    def redact_document(self, input_pdf: str, output_pdf: str,
                       clusters: List[EntityCluster],
                       decisions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Apply redactions and pseudonymization to a PDF document.

        Args:
            input_pdf: Path to input PDF
            output_pdf: Path to output PDF
            clusters: List of entity clusters
            decisions: List of decisions made on clusters

        Returns:
            A result containing success state and any skipped target words.
        """
        doc = None
        try:
            doc = fitz.open(input_pdf)
            page_rotations = {page.number: page.rotation for page in doc if page.rotation}
            for page_number in page_rotations:
                doc[page_number].set_rotation(0)
            self._custom_pseudonyms = {}
            decisions_by_id = {d['cluster_id']: d for d in decisions}
            plan, skipped = self._build_plan(
                clusters, decisions_by_id, doc.page_count
            )
            if skipped:
                doc.close()
                doc = None
                return {
                    "success": False,
                    "skipped": skipped,
                    "assignments": len(plan),
                    "redacted_words": 0,
                    "coverage": {
                        "planned_words": len(plan),
                        "emitted_words": 0,
                        "complete": False,
                    },
                }

            emitted: set[Tuple[int, int, int, int]] = set()
            pseudo_emitted: set[Tuple[str, int, int]] = set()
            logo_emitted = set()
            graphic_fills: Dict[int, List[fitz.Rect]] = {}
            graphic_targets = {}
            for assignment in plan.values():
                if assignment.span.image_kind is not None:
                    graphic_targets.setdefault(assignment.span.page_number, []).append(
                        fitz.Rect(assignment.span.image_bbox))
            grouped_plan = sorted(self._group_plan(plan), key=lambda group: group[0].span.image_kind is None)
            graphics_applied = False
            for assignments in grouped_plan:
                first = assignments[0]
                if first.span.image_kind is None and not graphics_applied:
                    for graphic_page in graphic_fills:
                        self._apply_text_only_redactions(doc[graphic_page], redact_images=True, redact_graphics=True)
                    graphics_applied = True
                cluster = first.cluster
                action = first.action
                occurrence_key = first.occurrence_key
                if (
                    action == ActionType.PSEUDONYMIZE
                    and occurrence_key in pseudo_emitted
                ):
                    action = ActionType.REMOVE

                page = doc[first.span.page_number - 1]
                page_bounds = page.rect * page.derotation_matrix
                rect = self._union_rect([assignment.span for assignment in assignments])
                if first.span.image_kind is None and any(
                        target.contains(rect) for target in graphic_targets.get(first.span.page_number, [])):
                    emitted.update(self._span_key(item.span) for item in assignments)
                    continue
                logo_rect = self._complete_logo_rect(assignments, plan, page_bounds)
                if logo_rect is not None:
                    expanded = fitz.Rect(
                        logo_rect.x0 - 0.5, logo_rect.y0 - 0.5,
                        logo_rect.x1 + 0.5, logo_rect.y1 + 0.5,
                    ) & page_bounds
                    if any(fitz.Rect(word[:4]).intersects(expanded) for word in page.get_text("words")):
                        logo_rect = None
                    else:
                        rect = logo_rect
                        action = ActionType.REMOVE
                logo_key = (first.span.page_number, cluster.cluster_id, tuple(logo_rect)) if logo_rect is not None else None
                if logo_key is not None and logo_key in logo_emitted:
                    emitted.update(self._span_key(item.span) for item in assignments)
                    continue
                if first.span.image_kind is not None:
                    rect = fitz.Rect(first.span.image_bbox) & page_bounds
                    for annotation in list(page.annots() or []):
                        if annotation.type[0] != fitz.PDF_ANNOT_REDACT and annotation.rect.intersects(rect):
                            page.delete_annot(annotation)
                    for widget in list(page.widgets() or []):
                        if widget.rect.intersects(rect):
                            page.delete_widget(widget)
                elif logo_rect is None:
                    if any(assignment.span.is_ocr for assignment in assignments):
                        rect = fitz.Rect(rect.x0 - 0.5, rect.y0 - 0.5, rect.x1 + 0.5, rect.y1 + 0.5)
                    else:
                        rect = self._tight_rect(rect)
                rect.intersect(page_bounds)
                if rect.is_empty or rect.width <= 0 or rect.height <= 0:
                    logger.debug(
                        "Leaving empty geometry on page %d for cluster %s",
                        first.span.page_number, cluster.cluster_id,
                    )
                    emitted.update(self._span_key(item.span) for item in assignments)
                    continue

                expected = " ".join(item.span.text for item in assignments)
                if first.span.image_kind is None:
                    self._log_rect_contents(page, rect, expected)
                if action == ActionType.REMOVE:
                    if first.span.image_kind is not None or logo_rect is not None:
                        page.add_redact_annot(rect, fill=False)
                        graphic_fills.setdefault(page.number, []).append(rect)
                    else:
                        page.add_redact_annot(rect, fill=(0, 0, 0))
                elif action == ActionType.PSEUDONYMIZE:
                    pseudonym = self._pseudonym_for(cluster)
                    page.add_redact_annot(
                        rect,
                        text=pseudonym,
                        fontsize=self._fit_font_size(
                            pseudonym,
                            [item.span for item in assignments],
                            rect,
                        ),
                        fontname="helv",
                        fill=(1, 1, 1),
                        text_color=(0, 0, 0),
                    )
                    callback = getattr(self, "pseudonym_callback", None)
                    if callback is not None:
                        callback(cluster, pseudonym, first.span.page_number)
                    pseudo_emitted.add(occurrence_key)
                elif action == ActionType.GENERALIZE:
                    generalized_text = self._get_generalized_text(cluster.entity_type)
                    if not generalized_text:
                        skipped.append({
                            "page": first.span.page_number,
                            "cluster_id": cluster.cluster_id,
                            "words": [item.span.text for item in assignments],
                            "reason": "no generalized replacement is configured",
                        })
                        continue
                    page.add_redact_annot(
                        rect,
                        text=generalized_text,
                        fontsize=self._fit_font_size(
                            generalized_text,
                            [item.span for item in assignments],
                            rect,
                        ),
                        fontname="helv",
                        fill=(1, 1, 1),
                        text_color=(0, 0, 0),
                    )
                else:
                    skipped.append({
                        "page": first.span.page_number,
                        "cluster_id": cluster.cluster_id,
                        "words": [item.span.text for item in assignments],
                        "reason": f"unsupported action: {action.value}",
                    })
                    continue
                emitted.update(self._span_key(item.span) for item in assignments)
                if logo_key is not None:
                    logo_emitted.add(logo_key)

            required = set(plan)
            missing = required - emitted
            if missing:
                skipped.extend(
                    {
                        "page": key[0],
                        "word_key": key,
                        "reason": "planned sensitive word has no redaction annotation",
                    }
                    for key in sorted(missing)
                )
            if skipped:
                doc.close()
                doc = None
                return {
                    "success": False,
                    "skipped": skipped,
                    "assignments": len(plan),
                    "redacted_words": len(emitted),
                    "coverage": {
                        "planned_words": len(plan),
                        "emitted_words": len(emitted),
                        "complete": False,
                    },
                }

            ocr_pages = {
                assignment.span.page_number - 1
                for assignment in plan.values() if assignment.span.is_ocr
            }
            graphic_pages = {
                assignment.span.page_number - 1 for assignment in plan.values()
                if assignment.span.image_kind is not None
                or (assignment.span.is_ocr and assignment.span.image_bbox is None)
            }
            for page in doc:
                self._apply_text_only_redactions(page, redact_images=page.number in ocr_pages,
                                                 redact_graphics=page.number in graphic_pages)
                for rect in graphic_fills.get(page.number, []):
                    page.draw_rect(rect, color=None, fill=(0, 0, 0), width=0, overlay=True)
            for page_number, rotation in page_rotations.items():
                doc[page_number].set_rotation(rotation)

            # Save only after every planned word has a corresponding annotation.
            doc.save(output_pdf, garbage=4, deflate=True, clean=False)
            doc.close()
            doc = None
            logger.info(
                "Successfully redacted document: %s -> %s (%d words)",
                input_pdf,
                output_pdf,
                len(emitted),
            )
            return {
                "success": True,
                "skipped": [],
                "assignments": len(plan),
                "redacted_words": len(emitted),
                "coverage": {
                    "planned_words": len(plan),
                    "emitted_words": len(emitted),
                    "complete": len(plan) == len(emitted),
                },
            }
        except Exception as e:
            logger.exception("Error redacting document: %s", e)
            return {
                "success": False,
                "skipped": [],
                "assignments": 0,
                "redacted_words": 0,
                "error": str(e),
            }
        finally:
            if doc is not None:
                doc.close()

    def _build_plan(
        self,
        clusters: List[EntityCluster],
        decisions_by_id: Dict[str, Dict[str, Any]],
        page_count: int,
    ) -> Tuple[Dict[Tuple[int, int, int, int], _WordAssignment], List[Dict[str, Any]]]:
        """Resolve overlapping decisions once per source word before editing the PDF."""
        plan: Dict[Tuple[int, int, int, int], _WordAssignment] = {}
        physical_keys = {}
        skipped: List[Dict[str, Any]] = []
        for cluster in clusters:
            decision = decisions_by_id.get(cluster.cluster_id)
            if not decision:
                skipped.append({
                    "cluster_id": cluster.cluster_id,
                    "reason": f"no decision found for {cluster.canonical_text!r}",
                })
                continue

            try:
                action = ActionType(decision["action"])
            except (KeyError, ValueError):
                skipped.append({
                    "cluster_id": cluster.cluster_id,
                    "reason": f"invalid or missing action: {decision.get('action')!r}",
                })
                continue
            if action == ActionType.FLAG:
                skipped.append({
                    "cluster_id": cluster.cluster_id,
                    "reason": "unresolved FLAG action",
                })
                continue
            if action == ActionType.KEEP:
                continue
            if any(span.image_kind is not None for span in cluster.spans):
                action = ActionType.REMOVE
            if action == ActionType.PSEUDONYMIZE and decision.get("pseudonym"):
                self._custom_pseudonyms[cluster.cluster_id] = decision["pseudonym"]
                if self.pseudonymizer:
                    try:
                        self.pseudonymizer.register_pseudonym(
                            cluster.canonical_text,
                            cluster.entity_type,
                            decision["pseudonym"],
                            cluster.entity_id,
                        )
                    except ValueError as exc:
                        logger.warning(
                            "Could not register pseudonym '%s' for cluster '%s' (%s): %s",
                            decision["pseudonym"],
                            cluster.canonical_text,
                            cluster.cluster_id,
                            exc,
                        )
            scope = decision.get("scope", "all")
            applies_to_pages = decision.get('applies_to_pages', [])
            if scope == "all":
                target_pages = set(range(1, page_count + 1))
            elif scope == "specific_pages":
                target_pages = {
                    page for page in applies_to_pages
                    if isinstance(page, int) and 1 <= page <= page_count
                }
            else:
                target_pages = set(range(1, page_count + 1))

            occurrences = cluster.occurrences or self._occurrence_groups(
                cluster.spans
            )
            applicable = [
                occurrence for occurrence in occurrences
                if occurrence and occurrence[0].page_number in target_pages
            ]
            if not applicable:
                skipped.append({
                    "cluster_id": cluster.cluster_id,
                    "reason": "decision has no applicable source occurrences",
                })
                continue

            for occurrence_index, occurrence in enumerate(applicable):
                occurrence_key = (
                    cluster.cluster_id,
                    occurrence[0].page_number,
                    occurrence_index,
                )
                for span in occurrence:
                    if not 1 <= span.page_number <= page_count:
                        skipped.append({
                            "cluster_id": cluster.cluster_id,
                            "page": span.page_number,
                            "word": span.text,
                            "reason": "source word page is outside the PDF",
                        })
                        continue
                    key = self._span_key(span)
                    physical_key = (
                        span.page_number, span.text.casefold(),
                        *(round(coordinate, 2) for coordinate in span.bbox),
                    )
                    existing_key = physical_keys.get(physical_key, key)
                    current = plan.get(existing_key)
                    candidate = _WordAssignment(
                        span=span,
                        cluster=cluster,
                        action=action,
                        occurrence_key=occurrence_key,
                    )
                    if (
                        current is None
                        or PROTECTION_RANK[action] > PROTECTION_RANK[current.action]
                        or (
                            PROTECTION_RANK[action] == PROTECTION_RANK[current.action]
                            and cluster.cluster_id < current.cluster.cluster_id
                        )
                    ):
                        if existing_key != key:
                            del plan[existing_key]
                        plan[key] = candidate
                        physical_keys[physical_key] = key

        remove_rects = {}
        graphic_rects = {}
        for assignment in plan.values():
            if assignment.action == ActionType.REMOVE:
                remove_rects.setdefault(assignment.span.page_number, []).append(
                    fitz.Rect(assignment.span.bbox)
                )
                if assignment.span.image_kind is not None:
                    graphic_rects.setdefault(assignment.span.page_number, []).append(
                        fitz.Rect(assignment.span.image_bbox)
                    )
        for key, assignment in list(plan.items()):
            if assignment.action == ActionType.REMOVE:
                continue
            rect = fitz.Rect(assignment.span.bbox)
            if any(graphic.intersects(rect) for graphic in graphic_rects.get(assignment.span.page_number, [])):
                plan[key] = replace(assignment, action=ActionType.REMOVE)
                continue
            for removed in remove_rects.get(assignment.span.page_number, []):
                center_distance = abs((rect.y0 + rect.y1 - removed.y0 - removed.y1) / 2)
                if rect.intersects(removed) and center_distance < min(rect.height, removed.height) / 4:
                    plan[key] = replace(assignment, action=ActionType.REMOVE)
                    break
        return plan, skipped

    @staticmethod
    def _span_key(span: Span) -> Tuple[int, int, int, int]:
        return (
            span.page_number,
            span.block_number,
            span.line_number,
            span.word_number,
        )

    @staticmethod
    def _group_plan(
        plan: Dict[Tuple[int, int, int, int], _WordAssignment],
    ) -> List[List[_WordAssignment]]:
        assignments = sorted(
            plan.items(),
            key=lambda item: (
                item[0][0], item[0][1], item[0][2], item[0][3]
            ),
        )
        groups: List[List[_WordAssignment]] = []
        previous_key = None
        previous_assignment = None
        for key, assignment in assignments:
            same_run = (
                previous_key is not None
                and previous_assignment is not None
                and key[:3] == previous_key[:3]
                and key[3] == previous_key[3] + 1
                and assignment.cluster.cluster_id
                == previous_assignment.cluster.cluster_id
                and assignment.action == previous_assignment.action
                and assignment.occurrence_key == previous_assignment.occurrence_key
            )
            if not same_run:
                groups.append([])
            groups[-1].append(assignment)
            previous_key = key
            previous_assignment = assignment
        return groups

    @staticmethod
    def _complete_logo_rect(assignments, plan, page_rect):
        first = assignments[0]
        span = first.span
        organization_types = {
            "owner_client_name", "architect_firm_name", "engineer_firm_name",
            "consultant_firm_name", "cm_gc_firm_name", "commissioning_agent_name",
            "named_subcontractor", "named_supplier",
        }
        entity_type = getattr(first.cluster.entity_type, "value", first.cluster.entity_type)
        if entity_type not in organization_types or not span.is_ocr or not span.image_bbox or not span.image_word_count:
            return None
        rect = fitz.Rect(span.image_bbox) & page_rect
        if (rect.is_empty or rect.width > page_rect.width * 0.5
                or rect.height > page_rect.height * 0.15
                or rect.get_area() > page_rect.get_area() * 0.05):
            return None
        image_assignments = [
            item for item in plan.values()
            if item.span.page_number == span.page_number and item.span.image_bbox == span.image_bbox
        ]
        if any(item.cluster.cluster_id != first.cluster.cluster_id or item.action != first.action
               for item in image_assignments):
            return None
        if len(image_assignments) != span.image_word_count:
            if len(span.image_words) != span.image_word_count:
                return None
            selected = {
                (item.span.text, *(round(value, 3) for value in item.span.bbox))
                for item in image_assignments
            }
            unused = [word for word in span.image_words
                      if (word.text, *(round(value, 3) for value in word.bbox)) not in selected]
            if not Redactor._isolated_symbol_ocr_noise(unused, image_assignments, rect):
                return None
        return rect

    @staticmethod
    def _isolated_symbol_ocr_noise(words, image_assignments, image_rect):
        if not words or len(words) > 3 or any(
            sum(character.isalnum() for character in word.text) > 3
            or any(character.isdigit() for character in word.text)
            for word in words
        ):
            return False
        if not any(any(not character.isalnum() for character in word.text) for word in words):
            return False
        symbol = fitz.Rect(
            min(word.bbox[0] for word in words), min(word.bbox[1] for word in words),
            max(word.bbox[2] for word in words), max(word.bbox[3] for word in words),
        )
        text = Redactor._union_rect([item.span for item in image_assignments])
        if (symbol.height < image_rect.height * 0.5
                or not symbol.height * 0.5 <= symbol.width <= symbol.height * 1.5
                or text.width < image_rect.width * 0.4):
            return False
        left = (0.5 <= text.x0 - symbol.x1 <= image_rect.height * 0.5
                and symbol.x0 - image_rect.x0 <= image_rect.height * 0.25)
        right = (0.5 <= symbol.x0 - text.x1 <= image_rect.height * 0.5
                 and image_rect.x1 - symbol.x1 <= image_rect.height * 0.25)
        return left or right

    def _pseudonym_for(self, cluster: EntityCluster) -> str:
        if not self.pseudonymizer:
            raise RuntimeError("Pseudonymizer is required for pseudonymization")
        return self._custom_pseudonyms.get(cluster.cluster_id) or (
            self.pseudonymizer.get_pseudonym(
                cluster.canonical_text, cluster.entity_type, cluster.entity_id
            )
        )

    @staticmethod
    def _union_rect(spans: List[Span]) -> fitz.Rect:
        return fitz.Rect(
            min(s.bbox[0] for s in spans), min(s.bbox[1] for s in spans),
            max(s.bbox[2] for s in spans), max(s.bbox[3] for s in spans),
        )

    @staticmethod
    def _fit_font_size(text: str, occurrence: List[Span], rect: fitz.Rect) -> float:
        source_size = occurrence[0].font_size or max(1.0, rect.height * 0.85)
        width = max(1.0, rect.width - 2.0)
        measured = fitz.get_text_length(text, fontname="helv", fontsize=source_size)
        return max(1.0, min(source_size, source_size * width / max(measured, 1.0)))

    @staticmethod
    def _tight_rect(rect: fitz.Rect) -> fitz.Rect:
        if rect.height <= 2.0:
            return rect
        inset_y = min(1.5, max(0.0, rect.height * 0.12))
        return fitz.Rect(rect.x0, rect.y0 + inset_y, rect.x1, max(rect.y0 + inset_y, rect.y1 - inset_y))

    @staticmethod
    def _log_rect_contents(page: fitz.Page, rect: fitz.Rect, expected: str) -> None:
        words = page.get_text("words", clip=rect)
        filtered = [
            word for word in words
            if rect.y0 <= (word[1] + word[3]) / 2.0 <= rect.y1
        ]
        effective_words = filtered or words
        clipped = " ".join(str(word[4]) for word in effective_words if str(word[4]).strip())
        if clipped and clipped.casefold() != expected.casefold():
            logger.warning(
                "Redaction rectangle intersects unexpected text on page %d: "
                "rect=%s expected=%r clipped=%r",
                page.number + 1, tuple(round(value, 2) for value in rect),
                expected, clipped,
            )

    @staticmethod
    def _occurrence_groups(spans: List[Span]) -> List[List[Span]]:
        """Group adjacent words on the same source line into occurrences."""
        groups: List[List[Span]] = []
        for span in sorted(spans, key=lambda s: (s.page_number, s.block_number, s.line_number, s.word_number)):
            if not groups:
                groups.append([span])
                continue
            previous = groups[-1][-1]
            if (
                span.page_number == previous.page_number
                and
                span.block_number == previous.block_number
                and span.line_number == previous.line_number
                and span.word_number == previous.word_number + 1
            ):
                groups[-1].append(span)
            else:
                groups.append([span])
        return groups

    @staticmethod
    def _apply_text_only_redactions(page: fitz.Page, redact_images: bool = False,
                                    redact_graphics: bool = False) -> None:
        graphics = fitz.PDF_REDACT_LINE_ART_NONE
        if redact_graphics:
            graphics = fitz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED
            redactions = [annotation.rect for annotation in page.annots() or []
                          if annotation.type[0] == fitz.PDF_ANNOT_REDACT]
            for drawing in page.get_drawings():
                padding = max(0.5, (drawing.get("width") or 0) / 2) if drawing.get("color") is not None else 0
                bounds = drawing["rect"] + (-padding, -padding, padding, padding)
                if (any(bounds.intersects(rect) for rect in redactions)
                        and not any(rect.contains(bounds) for rect in redactions)):
                    graphics = fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED
                    break
        page.apply_redactions(
            images=fitz.PDF_REDACT_IMAGE_PIXELS if redact_images else fitz.PDF_REDACT_IMAGE_NONE,
            graphics=graphics,
        )

    def _get_generalized_text(self, entity_type: 'EntityType') -> Optional[str]:
        """
        Get generalized text for an entity type.

        Args:
            entity_type: The entity type to generalize

        Returns:
            Generalized replacement text or None
        """
        generalization_map = {
            'owner_client_name': '[OWNER]',
            'architect_firm_name': '[ARCHITECT]',
            'engineer_firm_name': '[ENGINEER]',
            'consultant_firm_name': '[CONSULTANT]',
            'cm_gc_firm_name': '[CONTRACTOR]',
            'commissioning_agent_name': '[COMMISSIONING_AGENT]',
            'project_name': '[PROJECT]',
            'project_number': '[PROJECT_NUMBER]',
            'contract_number': '[CONTRACT_NUMBER]',
            'building_name': '[BUILDING]',
            'site_address': '[SITE_ADDRESS]',
            # Add more as needed
        }
        return generalization_map.get(entity_type.value) or (
            f"[{entity_type.value.upper()}]"
        )

    def verify_redaction(self, original_pdf: str, redacted_pdf: str,
                        clusters: List[EntityCluster]) -> Dict[str, Any]:
        """
        Verify that redaction was successful by checking that target text is no longer present.

        Args:
            original_pdf: Path to original PDF
            redacted_pdf: Path to redacted PDF
            clusters: List of entity clusters that were processed

        Returns:
            Verification results
        """
        from ..ingestion.extractor import extract_text_with_coordinates

        results = {
            'success': True,
            'failed_redactions': [],
            'warnings': []
        }

        try:
            # Extract text from both PDFs
            original_doc = extract_text_with_coordinates(original_pdf)
            redacted_doc = extract_text_with_coordinates(redacted_pdf)

            # Check each cluster
            for cluster in clusters:
                # Get the original entity text (we'll use the canonical text)
                original_texts = [cluster.canonical_text] + cluster.variants

                for original_text in original_texts:
                    # Count occurrences in original document
                    original_count = self._count_text_occurrences(original_doc, original_text)

                    # Count occurrences in redacted document
                    redacted_count = self._count_text_occurrences(redacted_doc, original_text)

                    if redacted_count > 0:
                        results['success'] = False
                        results['failed_redactions'].append({
                            'entity': original_text,
                            'original_count': original_count,
                            'redacted_count': redacted_count
                        })
                        logger.warning(f"Redaction failed for '{original_text}': {redacted_count} instances remain")

            if results['success']:
                logger.info("Redaction verification passed - all target text removed")
            else:
                logger.error(f"Redaction verification failed - {len(results['failed_redactions'])} entities still present")

        except Exception as e:
            logger.error(f"Error during redaction verification: {e}")
            results['success'] = False
            results['error'] = str(e)

        return results

    def _count_text_occurrences(self, document, text: str) -> int:
        """
        Count occurrences of text in a document.

        Args:
            document: Document object
            text: Text to search for

        Returns:
            Number of occurrences
        """
        full_text = self._get_full_text(document)
        # Simple count - in practice we'd want to be more careful about overlapping matches
        return full_text.lower().count(text.lower())

    def _get_full_text(self, document) -> str:
        """Get full text from document object."""
        sorted_spans = sorted(document.spans, key=lambda s: s.start_char)
        text_parts = []
        last_end = 0

        for span in sorted_spans:
            if span.start_char > last_end:
                text_parts.append(' ' * (span.start_char - last_end))
            text_parts.append(span.text)
            last_end = span.end_char

        return ''.join(text_parts)