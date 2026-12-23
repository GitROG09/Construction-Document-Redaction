"""
Detection engines for sensitive text, fields, logos, and hidden content.
"""

from .detectors import DETECTORS, compile_terms
from .fields import (
    find_labeled_field_values,
    find_sensitive_field_labels,
    find_stamp_orgs,
    learn_org_names,
    find_map_image_regions,
    find_character_quads,
    _LEARNED_ORGS,
    get_learned_orgs,
    restore_learned_orgs,
)
from .logos import (
    find_logos,
    find_colour_logos,
    find_text_marks,
    learn_logos,
    learn_raster_logos,
    learn_text_marks,
    reset_learned,
    get_learned_snapshot,
    restore_learned,
    _TEXT_MARKS,
)
from .raster_evaluator import RasterImageEvaluator, RasterImageCandidate
from .image_ocr import ocr_image_region, extract_sensitive_from_ocr, get_tessdata_dir
from .tables import find_sensitive_table_cells, SENSITIVE_COLUMN_HEADER_RX
from .hidden import (
    analyze_hidden,
    plan_mask_sanitize,
    trace_term_boxes,
    expand_edge_glyphs,
    clear_solid_cache,
    _padded,
    _safe_chr,
    _visible_rect,
    _inset_box,
)

