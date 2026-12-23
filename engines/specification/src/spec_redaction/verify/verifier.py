"""
Verification module to ensure redaction was successful.
"""
from typing import List, Dict, Any, Optional
from collections import Counter
from contextlib import ExitStack
from bisect import bisect_left, bisect_right
import fitz
from ..models.document import Document
from ..models.finding import Finding, EntityType
from ..models.cluster import EntityCluster
from ..ingestion.extractor import extract_text_with_coordinates, _ocr_page_words
from ..ingestion.metadata import MetadataScrubber
from ..apply.redactor import Redactor
from ..pseudonymize.mapper import Pseudonymizer
from ..policy.engine import STANDARD_PATTERN as PROTECTED_STANDARD_PATTERN
from ..policy.engine import standard_reference_matches
from ..detection.supplier_candidates import (
    candidate_matches,
    preserve_line_boundaries,
)
import logging
import re

logger = logging.getLogger(__name__)


class Verifier:
    """Verifies that redaction was successful and no sensitive information remains."""

    def __init__(self):
        """Initialize the verifier."""
        self.metadata_scrubber = MetadataScrubber()
        logger.info("Verifier initialized")

    REDACTING = {"remove", "pseudonymize", "generalize"}
    STANDARD_PATTERN = PROTECTED_STANDARD_PATTERN

    def verify_occurrences(self, redacted_pdf, clusters, decisions, original_pdf=None):
        """Check only the exact word boxes selected for redaction."""
        by_id = {d["cluster_id"]: d for d in decisions}
        issues = []
        with fitz.open(redacted_pdf) as doc, ExitStack() as sources:
            original = sources.enter_context(fitz.open(original_pdf)) if original_pdf else None
            ocr_words = {}
            rendered_pages = {span.page_number - 1 for cluster in clusters for span in cluster.spans
                              if span.is_ocr and span.image_bbox is None}
            for cluster in clusters:
                decision = by_id.get(cluster.cluster_id)
                if not decision or decision["action"] not in self.REDACTING:
                    continue
                for span in cluster.spans:
                    if span.image_kind is not None:
                        continue
                    x0, y0, x1, y1 = span.bbox
                    clip = fitz.Rect(x0 + 0.5, y0 + 1.5, x1 - 0.5, y1 - 1.5)
                    if clip.is_empty:
                        continue
                    page_index = span.page_number - 1
                    if span.is_ocr:
                        if page_index not in ocr_words:
                            page = doc[page_index]
                            if page_index in rendered_pages:
                                ocr_words[page_index] = _ocr_page_words(page)
                            else:
                                textpage = page.get_textpage_ocr(dpi=200, full=False)
                                ocr_words[page_index] = page.get_text("words", textpage=textpage)
                        words = [
                            word[4].casefold() for word in ocr_words[page_index]
                            if fitz.Rect(word[:4]).intersects(clip)
                        ]
                    else:
                        words = [
                            word[4].casefold()
                            for word in doc[page_index].get_text("words", clip=clip)
                        ]
                    if span.text.casefold() in words:
                        entity_type = getattr(cluster.entity_type, "value", cluster.entity_type)
                        issues.append(
                            f"[{entity_type}] '{span.text}' still readable on "
                            f"page {span.page_number}"
                        )
            issues.extend(self._verify_logo_pixels(doc, clusters, by_id, original))
        return issues

    def verify_graphic_regions(self, redacted_pdf, spans, planned_clusters=None, planned_decisions=None, original_pdf=None):
        required_clusters = [EntityCluster(cluster_id=f"required_graphic_{index}", canonical_text=span.text,
                    entity_type=EntityType.PROFESSIONAL_SEAL, confidence=1.0, proposed_action="remove",
                    spans=[span], occurrences=[[span]], total_occurrences=1, pages=[span.page_number])
                    for index, span in enumerate(spans)]
        required_decisions = [{"cluster_id": cluster.cluster_id, "action": "remove"} for cluster in required_clusters]
        return self.verify_occurrences(redacted_pdf,
            list(planned_clusters or []) + required_clusters,
            list(planned_decisions or []) + required_decisions, original_pdf=original_pdf) if required_clusters else []

    @staticmethod
    def _source_form_divider(drawing, rect, source_page):
        """Recognize unchanged form rules touching a blank raster-image border."""
        items = drawing["items"]
        width = drawing.get("width") or 0
        if (drawing.get("type") != "s" or drawing.get("fill") is not None
                or not 0 < width <= 2 or len(items) != 1 or items[0][0] != "l"):
            return False
        start, end = items[0][1:]
        horizontal = abs(start.y - end.y) < 0.01
        vertical = abs(start.x - end.x) < 0.01
        if not (horizontal or vertical):
            return False
        length = abs(start.x - end.x) if horizontal else abs(start.y - end.y)
        if length < 2 * (rect.width if horizontal else rect.height):
            return False
        padding = max(0.5, width / 2)
        contact = (drawing["rect"] + (-padding, -padding, padding, padding)) & rect
        if not ((horizontal and (contact.y1 <= rect.y0 + 2 or contact.y0 >= rect.y1 - 2))
                or (vertical and (contact.x1 <= rect.x0 + 2 or contact.x0 >= rect.x1 - 2))):
            return False
        coordinates = tuple(start) + tuple(end)
        matching = any(
            candidate.get("type") == "s" and candidate.get("fill") is None
            and abs((candidate.get("width") or 0) - width) < 0.01
            and all(candidate.get(key) == drawing.get(key)
                    for key in ("color", "dashes", "lineCap", "stroke_opacity"))
            and len(candidate["items"]) == 1 and candidate["items"][0][0] == "l"
            and all(abs(left - right) < 0.01 for left, right in zip(
                tuple(candidate["items"][0][1]) + tuple(candidate["items"][0][2]), coordinates))
            for candidate in source_page.get_drawings()
        )
        if not matching:
            return False
        for image in source_page.get_image_info(xrefs=True):
            if not image.get("xref") or any(abs(left - right) > 0.01 for left, right in zip(image["bbox"], rect)):
                continue
            pixmap = fitz.Pixmap(source_page.parent, image["xref"])
            if pixmap.colorspace is None or pixmap.alpha:
                continue
            if pixmap.n != 3:
                pixmap = fitz.Pixmap(fitz.csRGB, pixmap)
            unit = (contact * ~fitz.Matrix(image["transform"])) & fitz.Rect(0, 0, 1, 1)
            pixels = fitz.Rect(unit.x0 * pixmap.width, unit.y0 * pixmap.height,
                               unit.x1 * pixmap.width, unit.y1 * pixmap.height).irect & pixmap.irect
            if pixels.is_empty:
                continue
            selected = fitz.Pixmap(fitz.csRGB, pixels, 0)
            selected.copy(pixmap, pixels)
            if all(value >= 250 for value in selected.samples):
                return True
        return False

    @staticmethod
    def _verify_logo_pixels(doc, clusters, decisions_by_id, original=None):
        redactor = Redactor()
        plan, _ = redactor._build_plan(clusters, decisions_by_id, len(doc))
        grouped_plan = redactor._group_plan(plan)
        black_regions = {}
        for assignments in grouped_plan:
            first = assignments[0]
            page = doc[first.span.page_number - 1]
            bounds = page.rect * page.derotation_matrix
            rect = fitz.Rect(first.span.image_bbox) if first.span.image_kind is not None else redactor._complete_logo_rect(assignments, plan, bounds)
            if rect is None:
                if first.action.value != "remove":
                    continue
                rect = redactor._union_rect([assignment.span for assignment in assignments])
                rect = (rect + (-0.5, -0.5, 0.5, 0.5)) if any(assignment.span.is_ocr for assignment in assignments) else redactor._tight_rect(rect)
            black_regions.setdefault(first.span.page_number - 1, []).append(rect & bounds)
        issues = []
        checked = set()
        page_images = {}
        inline_images = {}
        for assignments in grouped_plan:
            first = assignments[0]
            page_index = first.span.page_number - 1
            page = doc[page_index]
            seal = first.span.image_kind == "professional_seal"
            graphic = first.span.image_kind is not None
            page_bounds = page.rect * page.derotation_matrix
            rect = (fitz.Rect(first.span.image_bbox) & page_bounds) if graphic else redactor._complete_logo_rect(assignments, plan, page_bounds)
            if rect is None or (page_index, tuple(rect)) in checked:
                continue
            checked.add((page_index, tuple(rect)))
            if page_index not in page_images:
                page_images[page_index] = page.get_image_info(xrefs=True)
            residual = False
            for image in page_images[page_index]:
                if not fitz.Rect(image["bbox"]).intersects(rect):
                    continue
                xref = image.get("xref", 0)
                if xref:
                    pixmaps = [fitz.Pixmap(doc, xref)]
                else:
                    if page_index not in inline_images:
                        inline_images[page_index] = [block for block in page.get_text("dict")["blocks"]
                                                    if block.get("type") == 1 and block.get("image")]
                    matching = [block for block in inline_images[page_index]
                                if all(abs(left - right) < 0.01 for left, right in zip(block["bbox"], image["bbox"]))
                                and all(abs(left - right) < 0.01 for left, right in zip(block["transform"], image["transform"]))]
                    if not matching:
                        issues.append(f"Cannot inspect inline identity image pixels on page {page_index + 1}")
                        residual = True
                        continue
                    pixmaps = [fitz.Pixmap(block["image"]) for block in matching]
                unit = (rect * ~fitz.Matrix(image["transform"])) & fitz.Rect(0, 0, 1, 1)
                for pixmap in pixmaps:
                    pixel_rect = fitz.Rect(unit.x0 * pixmap.width, unit.y0 * pixmap.height,
                        unit.x1 * pixmap.width, unit.y1 * pixmap.height).irect & pixmap.irect
                    if pixel_rect.is_empty:
                        continue
                    if pixmap.colorspace is None:
                        samples = memoryview(pixmap.samples)
                        retained_ink = any(any(samples[row * pixmap.stride + pixel_rect.x0:
                                                      row * pixmap.stride + pixel_rect.x1])
                                           for row in range(pixel_rect.y0, pixel_rect.y1))
                    else:
                        if pixmap.alpha:
                            pixmap = fitz.Pixmap(pixmap, 0)
                        if pixmap.n != 3:
                            pixmap = fitz.Pixmap(fitz.csRGB, pixmap)
                        selected = fitz.Pixmap(fitz.csRGB, pixel_rect, 0)
                        selected.copy(pixmap, pixel_rect)
                        retained_ink = any(value < 250 for value in selected.samples)
                    if retained_ink:
                        entity_type = getattr(first.cluster.entity_type, "value", first.cluster.entity_type)
                        issues.append(f"[{entity_type}] '{first.span.text}' {'seal' if seal else 'logo'} image pixels remain "
                                      f"on page {page_index + 1}")
                        residual = True
                        break
                if residual:
                    break
            if graphic:
                if (any(annotation.rect.intersects(rect) for annotation in page.annots() or [])
                        or any(widget.rect.intersects(rect) for widget in page.widgets() or [])):
                    issues.append(f"Identity graphic annotation or widget remains on page {page_index + 1}")
                for drawing in page.get_drawings():
                    bounds = drawing["rect"]
                    padding = max(0.5, (drawing.get("width") or 0) / 2) if drawing.get("color") is not None else 0
                    if ((bounds + (-padding, -padding, padding, padding)) & rect).get_area() < 0.1:
                        continue
                    colors = [color for color in (drawing.get("fill"), drawing.get("color")) if color is not None]
                    if not colors or all(all(value >= 0.98 for value in color) for color in colors):
                        continue
                    fill = drawing.get("fill")
                    black_box = (fill is not None and all(value <= 0.02 for value in fill)
                             and any(all(abs(left - right) <= 0.1 for left, right in zip(bounds, region))
                                 for region in black_regions.get(page_index, []))
                                 and all(item[0] == "re" for item in drawing["items"]))
                    if not black_box:
                        if (original is not None and page_index < len(original)
                                and Verifier._source_form_divider(drawing, rect, original[page_index])):
                            continue
                        issues.append(f"Identity graphic vector paths remain on page {page_index + 1} "
                                      f"at {list(rect)} from path {list(bounds)}")
                        break
            if graphic and not residual:
                interior = fitz.Rect(rect.x0 + 1, rect.y0 + 1, rect.x1 - 1, rect.y1 - 1)
                if not interior.is_empty and any(value > 5 for value in page.get_pixmap(clip=interior * page.rotation_matrix, alpha=False).samples):
                    issues.append(f"{'Professional seal' if seal else 'Identity graphic'} is not completely blacked out on page {page_index + 1}")
        return issues

    def verify_action_fidelity(self, redacted_pdf, clusters, decisions):
        """Ensure REMOVE decisions leave no readable text in selected word boxes."""
        by_id = {decision["cluster_id"]: decision for decision in decisions}
        issues = []
        with fitz.open(redacted_pdf) as doc:
            plan, skipped = Redactor()._build_plan(clusters, by_id, len(doc))
            page_words = {}
            for assignment in plan.values():
                if assignment.action.value != "remove":
                    continue
                span = assignment.span
                original_rect = fitz.Rect(*span.bbox)
                page_index = span.page_number - 1
                if page_index not in page_words:
                    page_words[page_index] = doc[page_index].get_text("words")
                residual = []
                for word in page_words[page_index]:
                    middle = (word[1] + word[3]) / 2
                    text_core = fitz.Rect(word[0], middle - 0.1, word[2], middle + 0.1)
                    if text_core.intersects(original_rect):
                        residual.append(str(word[4]))
                if residual:
                    cluster = assignment.cluster
                    entity_type = getattr(cluster.entity_type, "value", cluster.entity_type)
                    issues.append(
                        f"[{entity_type}] REMOVE left readable text "
                        f"{residual!r} at page {span.page_number} {span.bbox}"
                    )
            issues.extend(f"Invalid redaction target: {item['reason']}" for item in skipped)
        return issues

    def verify_mapping_leaks(self, redacted_pdf: str, reverse_map) -> List[str]:
        """Reject output containing a source value from the pseudonym mapping."""
        output = " ".join(self._document_text(redacted_pdf).split()).casefold()
        issues = []
        for source_value in sorted(set(reverse_map.values()), key=str.casefold):
            normalized = " ".join(str(source_value).split()).casefold()
            if normalized and re.search(
                r"(?<!\w)" + re.escape(normalized) + r"(?!\w)", output
            ):
                issues.append(
                    f"Mapped source value remains in output: {source_value!r}"
                )
        return issues

    def verify_standards_preserved(
        self, original_pdf: str, redacted_pdf: str, clusters, decisions
    ) -> List[str]:
        """Reject standards lost by automation unless a human chose to redact them."""
        original_counts = Counter(
            " ".join(match.group().split()).casefold()
            for match in standard_reference_matches(
                self._document_text(original_pdf)
            )
        )
        output_counts = Counter(
            " ".join(match.group().split()).casefold()
            for match in standard_reference_matches(
                self._document_text(redacted_pdf)
            )
        )
        decision_by_id = {
            decision["cluster_id"]: decision for decision in decisions
        }
        cluster_by_id = {cluster.cluster_id: cluster for cluster in clusters}
        human_redactions = Counter()
        for cluster_id, decision in decision_by_id.items():
            maker = decision.get("decision_maker")
            maker = getattr(maker, "value", maker)
            if maker != "human" or decision.get("action") not in self.REDACTING:
                continue
            cluster = cluster_by_id.get(cluster_id)
            if cluster is None:
                continue
            source_texts = (
                [
                    " ".join(span.text for span in occurrence)
                    for occurrence in cluster.occurrences
                ]
                if cluster.occurrences
                else list(cluster.variants)
            )
            for source_text in source_texts:
                human_redactions.update(
                    " ".join(match.group().split()).casefold()
                    for match in standard_reference_matches(source_text)
                )

        lost = original_counts - output_counts
        issues = []
        for standard, count in lost.items():
            authorized = min(count, human_redactions[standard])
            unauthorized = count - authorized
            if unauthorized:
                issues.append(
                    f"Standard removed without explicit human decision: "
                    f"{standard!r} ({unauthorized} occurrence(s))"
                )
        return issues

    def verify_named_supplier_scope(
        self,
        original_pdf: str,
        redacted_pdf: str,
        scope: str,
        clusters,
        decisions,
        allowlist=None,
        repair_diagnostics=None,
    ) -> List[str]:
        """Verify the configured named-supplier scope after redaction."""
        if scope not in {"all_named", "basis_only"}:
            raise ValueError(
                "redaction_scope.named_suppliers must be 'all_named' or 'basis_only'"
            )
        if scope == "basis_only":
            # The existing occurrence verifier checks exact basis-of-design cluster
            # spans. Do not impose the all-named candidate sweep in this mode.
            return []

        by_id = {decision["cluster_id"]: decision for decision in decisions}
        keep_spans = [
            span for cluster in clusters
            if by_id.get(cluster.cluster_id, {}).get("action") == "keep"
            and cluster.proposed_action == "keep" and cluster.policy_action == "keep"
            and cluster.llm_action == "keep" and cluster.confidence >= 0.9
            for span in cluster.spans
        ]

        def index_boxes(spans):
            boxes = {}
            for span in spans:
                key = (span.page_number, span.text.casefold(), int(span.bbox[0]), int(span.bbox[1]))
                boxes.setdefault(key, []).append(span.bbox)
            return boxes

        keep_boxes = index_boxes(keep_spans)
        redacting_boxes = index_boxes(
            span for cluster in clusters
            if by_id.get(cluster.cluster_id, {}).get("action") in self.REDACTING
            for span in cluster.spans
        )

        def matches_box(span, boxes):
            for horizontal in (-1, 0, 1):
                for vertical in (-1, 0, 1):
                    key = (span.page_number, span.text.casefold(),
                           int(span.bbox[0]) + horizontal, int(span.bbox[1]) + vertical)
                    if any(all(abs(value - expected) <= 0.01 for value, expected in zip(span.bbox, rect))
                           for rect in boxes.get(key, [])):
                        return True
            return False

        original_text = self._document_text(original_pdf)
        output_spans = []
        if keep_boxes:
            output_document = extract_text_with_coordinates(redacted_pdf)
            redacted_text = self._text_from_document(output_document)
            output_spans = sorted(output_document.spans, key=lambda span: span.start_char)
        else:
            redacted_text = self._document_text(redacted_pdf)
        starts = [span.start_char for span in output_spans]
        unapproved_prefix = [0]
        for span in output_spans:
            approved = matches_box(span, keep_boxes) and not matches_box(span, redacting_boxes)
            unapproved_prefix.append(unapproved_prefix[-1] + (not approved))

        def approved_keep(start, end):
            if not output_spans:
                return False
            left = max(0, bisect_right(starts, start) - 1)
            if output_spans[left].end_char <= start:
                left += 1
            right = bisect_left(starts, end)
            return left < right and unapproved_prefix[left] == unapproved_prefix[right]

        def remains_outside_keep(candidate):
            if not keep_boxes:
                return True
            pattern = r"\s+".join(re.escape(word) for word in candidate.split())
            occurrences = list(re.finditer(pattern, redacted_text, re.I))
            return not occurrences or any(
                not approved_keep(match.start(), match.end()) for match in occurrences
            )

        normalized_output = " ".join(redacted_text.split()).casefold()
        allowed = {
            " ".join(str(value).split()).casefold()
            for value in (allowlist or [])
        }
        issues = []
        checked = set()
        for match in candidate_matches(original_text):
            candidate = " ".join(match.group().split())
            normalized_candidate = candidate.casefold()
            if normalized_candidate in checked:
                continue
            checked.add(normalized_candidate)
            if (
                normalized_candidate not in allowed
                and normalized_candidate in normalized_output
                and remains_outside_keep(candidate)
            ):
                issues.append(
                    f"Named supplier or trademark remains in output: {candidate!r}"
                )
                if repair_diagnostics is not None:
                    repair_diagnostics.append({"kind": "residual_entity", "entity": candidate})
        residual_checked = checked
        for match in candidate_matches(redacted_text):
            if approved_keep(match.start(), match.end()):
                continue
            candidate = " ".join(match.group().split())
            if re.search(r"\b[A-Z]+_\d+\b", candidate):
                continue
            normalized_candidate = candidate.casefold()
            if normalized_candidate in residual_checked or normalized_candidate in allowed:
                continue
            residual_checked.add(normalized_candidate)
            issues.append(
                f"Residual organization/trademark candidate in output: {candidate!r}"
            )
            if repair_diagnostics is not None:
                repair_diagnostics.append({"kind": "residual_entity", "entity": candidate})
        return issues

    @staticmethod
    def _document_text(pdf_path: str) -> str:
        document = extract_text_with_coordinates(pdf_path)
        return Verifier._text_from_document(document)

    @staticmethod
    def _text_from_document(document: Document) -> str:
        parts = []
        last_end = 0
        for span in sorted(document.spans, key=lambda item: item.start_char):
            if span.start_char > last_end:
                parts.append(" " * (span.start_char - last_end))
            parts.append(span.text)
            last_end = span.end_char
        return preserve_line_boundaries("".join(parts), document.spans)

    def find_collateral_loss(
        self, original_pdf, redacted_pdf, clusters, decisions, repair_diagnostics=None,
    ):
        """Check that words outside target regions survive unchanged."""
        by_id = {d["cluster_id"]: d for d in decisions}
        zones = {}
        for cluster in clusters:
            decision = by_id.get(cluster.cluster_id)
            if not decision or decision["action"] not in self.REDACTING:
                continue
            for span in cluster.spans:
                x0, y0, x1, y1 = span.bbox
                zones.setdefault(span.page_number - 1, []).append(
                    fitz.Rect(x0 - 3, y0 - 3, x1 + 3, y1 + 3)
                )

        issues = []
        with fitz.open(original_pdf) as original, fitz.open(redacted_pdf) as redacted:
            for index in range(len(original)):
                rects = zones.get(index, [])

                def outside(words):
                    return [
                        word[4] for word in words
                        if not any(fitz.Rect(word[:4]).intersects(rect) for rect in rects)
                    ]

                lost = Counter(outside(original[index].get_text("words"))) - Counter(
                    outside(redacted[index].get_text("words"))
                )
                if lost:
                    if repair_diagnostics is not None:
                        repair_diagnostics.append({
                            "kind": "collateral_loss", "page": index + 1,
                            "words": dict(list(lost.items())[:10]),
                        })
                    issues.append(
                        f"page {index + 1}: non-target text lost: "
                        f"{dict(list(lost.items())[:10])}"
                    )
        return issues

    def verify_redaction(self, original_pdf: str, redacted_pdf: str,
                        expected_entities: List[str] = None) -> Dict[str, Any]:
        """
        Verify that redaction was successful.

        Args:
            original_pdf: Path to original PDF
            redacted_pdf: Path to redacted PDF
            expected_entities: List of entities that should have been redacted/pseudonymized

        Returns:
            Verification results
        """
        results = {
            'redaction_successful': True,
            'metadata_scrubbed': True,
            'no_leaked_entities': True,
            'issues': [],
            'warnings': [],
            'details': {}
        }

        try:
            # 1. Check that metadata has been scrubbed
            metadata_results = self._verify_metadata_scrubbing(original_pdf, redacted_pdf)
            results['metadata_scrubbed'] = metadata_results['success']
            if not metadata_results['success']:
                results['issues'].extend(metadata_results['issues'])
                results['redaction_successful'] = False

            # 2. Extract text from both documents
            original_doc = extract_text_with_coordinates(original_pdf)
            redacted_doc = extract_text_with_coordinates(redacted_pdf)

            # 3. If expected entities provided, check they were handled
            if expected_entities:
                entity_results = self._verify_entity_handling(
                    original_doc, redacted_doc, expected_entities
                )
                results['no_leaked_entities'] = entity_results['success']
                if not entity_results['success']:
                    results['issues'].extend(entity_results['issues'])
                    results['redaction_successful'] = False

            # 4. Check for common sensitive patterns in redacted document
            pattern_results = self._verify_no_sensitive_patterns(redacted_doc)
            if not pattern_results['success']:
                results['issues'].extend(pattern_results['issues'])
                results['redaction_successful'] = False

            # 5. Verify that technical content is preserved
            preservation_results = self._verify_technical_preservation(
                original_doc, redacted_doc
            )
            if not preservation_results['success']:
                results['warnings'].extend(preservation_results['warnings'])

            # Compile details
            results['details'] = {
                'metadata_check': metadata_results,
                'entity_check': entity_results if expected_entities else None,
                'pattern_check': pattern_results,
                'preservation_check': preservation_results
            }

        except Exception as e:
            logger.error(f"Error during verification: {e}")
            results['redaction_successful'] = False
            results['issues'].append(f"Verification error: {str(e)}")

        return results

    def _verify_metadata_scrubbing(self, original_pdf: str, redacted_pdf: str) -> Dict[str, Any]:
        """Verify that metadata has been properly scrubbed."""
        original_metadata = self.metadata_scrubber.get_metadata_report(original_pdf)
        redacted_metadata = self.metadata_scrubber.get_metadata_report(redacted_pdf)

        issues = []

        # Check that key metadata fields are empty
        sensitive_fields = [
            'Author', 'author', 'Creator', 'creator', 'Producer', 'producer',
            'Title', 'title', 'Subject', 'subject', 'Keywords', 'keywords',
        ]
        for field in sensitive_fields:
            value = redacted_metadata.get('info_dict', {}).get(field) or ''
            if value.strip():
                issues.append(f"Metadata field '{field}' not properly scrubbed: '{redacted_metadata['info_dict'].get(field)}'")

        # Check that XMP is removed
        if redacted_metadata.get('has_xmp', bool(redacted_metadata.get('xmp'))):
            issues.append("XMP metadata not removed")

        # Check that annotations are removed
        annotation_count = redacted_metadata.get(
            'annotation_count', len(redacted_metadata.get('annotations', []))
        )
        if annotation_count > 0:
            issues.append(f"{annotation_count} annotations remain")

        # Check that bookmarks are removed
        bookmark_count = redacted_metadata.get(
            'bookmark_count', len(redacted_metadata.get('bookmarks', []))
        )
        if bookmark_count > 0:
            issues.append(f"{bookmark_count} bookmarks remain")

        # Check that embedded files are removed
        embedded_file_count = redacted_metadata.get(
            'embedded_file_count', len(redacted_metadata.get('embedded_files', []))
        )
        if embedded_file_count > 0:
            issues.append(f"{embedded_file_count} embedded files remain")

        return {
            'success': len(issues) == 0,
            'issues': issues,
            'original_metadata': original_metadata,
            'redacted_metadata': redacted_metadata
        }

    def _verify_entity_handling(self, original_doc: Document, redacted_doc: Document,
                              expected_entities: List[str]) -> Dict[str, Any]:
        """Verify that expected entities were properly handled."""
        issues = []
        leaked_entities = []

        full_text_redacted = self._get_full_text(redacted_doc).lower()

        for entity in expected_entities:
            entity_lower = entity.lower()
            # Count occurrences in redacted document
            count = len(re.findall(
                r"(?<!\w)" + re.escape(entity_lower) + r"(?!\w)",
                full_text_redacted,
            ))
            if count > 0:
                leaked_entities.append({
                    'entity': entity,
                    'count': count
                })
                issues.append(f"Entity '{entity}' still present in redacted document ({count} times)")

        return {
            'success': len(leaked_entities) == 0,
            'issues': issues,
            'leaked_entities': leaked_entities
        }

    def _verify_no_sensitive_patterns(self, redacted_doc: Document) -> Dict[str, Any]:
        """Verify that no sensitive patterns remain in the redacted document."""
        issues = []
        full_text = self._get_full_text(redacted_doc)

        # Define patterns that should not appear
        sensitive_patterns = [
            (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', 'email address'),
            (r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', 'phone number'),
            (r'https?://[^\s]+', 'URL'),
            (r'\b\d{1,5}\s+[A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*){0,5}\s+'
             r'(?:Street|St\.|Avenue|Ave\.|Road|Rd\.|Boulevard|Blvd\.|Lane|Ln\.|Drive|Dr\.)\b',
             'street address'),
            (r'\b[A-Za-z\s]+,\s*[A-Z]{2}\s*\d{5}\b', 'city-state-zip'),
            (r'(?i)\bPE\s*#?\s*\d+\b', 'PE license'),
            (r'(?i)\bRA\s*#?\s*\d+\b', 'RA license'),
            (r'\b\d{4}-[A-Z]{2,4}-\d{4}\b', 'permit number pattern'),
        ]

        for pattern, description in sensitive_patterns:
            matches = re.findall(pattern, full_text)
            if matches:
                issues.append(f"Sensitive pattern '{description}' found: {matches[:5]}")  # Show first 5 matches

        return {
            'success': len(issues) == 0,
            'issues': issues
        }

    def _verify_technical_preservation(self, original_doc: Document, redacted_doc: Document) -> Dict[str, Any]:
        """Verify that technical content has been preserved."""
        warnings = []

        # Check for preservation of technical patterns
        technical_patterns = [
            (r'\bASTM\s+[A-Z0-9\-]+\b', 'ASTM reference'),
            (r'\bANSI\s+[A-Z0-9\-]+\b', 'ANSI reference'),
            (r'\bUL\s+[A-Z0-9\-]+\b', 'UL reference'),
            (r'\bFM\s+[A-Z0-9\-]+\b', 'FM reference'),
            (r'\bASHRAE\s+[A-Z0-9\-]+\b', 'ASHRAE reference'),
            (r'\bIBC\s+\d{4}\b', 'IBC reference'),
            (r'\bNFPA\s+\d+\b', 'NFPA reference'),
            (r'\bADA\s+\d+\b', 'ADA reference'),
            (r'\b\d+\s*(?:mm|in|ft|psi|mph)\b', 'dimensional specifications'),
        ]

        original_text = self._get_full_text(original_doc).lower()
        redacted_text = self._get_full_text(redacted_doc).lower()

        for pattern, description in technical_patterns:
            original_matches = len(re.findall(pattern, original_text, re.IGNORECASE))
            redacted_matches = len(re.findall(pattern, redacted_text, re.IGNORECASE))

            # Allow for some loss due to redaction nearby, but not complete loss
            if original_matches > 0 and redacted_matches == 0:
                warnings.append(f"Technical pattern '{description}' may have been lost ({original_matches} -> {redacted_matches})")
            elif original_matches > redacted_matches * 2:  # Significant loss
                warnings.append(f"Technical pattern '{description}' significantly reduced ({original_matches} -> {redacted_matches})")

        return {
            'success': True,  # Not a failure if some technical content is affected
            'warnings': warnings
        }

    def _get_full_text(self, document: Document) -> str:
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

    def verify_entity_clusters(self, original_pdf: str, redacted_pdf: str,
                              clusters: List['EntityCluster']) -> Dict[str, Any]:
        """
        Verify specific entity clusters were handled according to their decisions.

        Args:
            original_pdf: Path to original PDF
            redacted_pdf: Path to redacted PDF
            clusters: List of entity clusters to verify

        Returns:
            Verification results per cluster
        """
        from ..ingestion.extractor import extract_text_with_coordinates

        results = {
            'overall_success': True,
            'cluster_results': []
        }

        try:
            original_doc = extract_text_with_coordinates(original_pdf)
            redacted_doc = extract_text_with_coordinates(redacted_pdf)

            for cluster in clusters:
                cluster_result = self._verify_single_cluster(
                    original_doc, redacted_doc, cluster
                )
                results['cluster_results'].append(cluster_result)
                if not cluster_result['success']:
                    results['overall_success'] = False

        except Exception as e:
            logger.error(f"Error verifying entity clusters: {e}")
            results['overall_success'] = False
            results['error'] = str(e)

        return results

    def _verify_single_cluster(self, original_doc: Document, redacted_doc: Document,
                              cluster: 'EntityCluster') -> Dict[str, Any]:
        """Verify a single entity cluster was handled correctly."""
        # This would require knowing what decision was made for the cluster
        # For now, we'll do a basic check that the entity text is not present inappropriately

        result = {
            'cluster_canonical_text': cluster.canonical_text,
            'cluster_entity_type': cluster.entity_type.value,
            'success': True,
            'issues': []
        }

        # Check that the canonical text doesn't appear inappropriately
        # This is a simplified check - in reality we'd need to know the decision made
        redacted_text = self._get_full_text(redacted_doc).lower()
        canonical_lower = cluster.canonical_text.lower()

        if canonical_lower in redacted_text:
            # It might be okay if it was supposed to be kept or generalized
            # Without knowing the decision, we can't say for sure
            # We'll flag it for investigation
            result['issues'].append(f"Canonical text '{cluster.canonical_text}' still present in redacted document")
            # Not marking as failure since we don't know the intended action

        return result