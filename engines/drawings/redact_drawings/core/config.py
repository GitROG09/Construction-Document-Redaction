"""
Configuration, tunables, and global rules for drawing set redaction.
"""

import os
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

# Automatically load .env file from project root or working directory
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")
    load_dotenv()
except ImportError:
    for env_path in (Path.cwd() / ".env", Path(__file__).resolve().parent.parent.parent / ".env"):
        if env_path.is_file():
            try:
                with open(env_path, "r", encoding="utf-8") as _f:
                    for _line in _f:
                        _line = _line.strip()
                        if _line and not _line.startswith("#") and "=" in _line:
                            _k, _v = _line.split("=", 1)
                            _k = _k.strip()
                            _v = _v.strip().strip("'\"")
                            if _k and _k not in os.environ:
                                os.environ[_k] = _v
            except Exception:
                pass

# =============================================================================
#  TUNABLES -- default parameters
# =============================================================================

MAX_BOX_PCT: float = 1.5           # a box may never exceed this % of the page area
FORCED_TERM_MAX_BOX_PCT: float = 3.0
MAX_BOXES_PER_PAGE: int = 3000     # sanity cap (a warning is printed if hit)
BOX_PAD: float = 1.2               # points of padding around each box
FILL_RGB: Tuple[float, float, float] = (0.0, 0.0, 0.0)
PRESERVE_LINE_ART: bool = True     # keep vector geometry under a text box
REMOVE_COVERED_IMAGES: bool = True # delete raster logos sitting under a box
REMOVE_VECTOR_UNDER_ART: bool = True
IGNORE_ALREADY_REDACTED: bool = True # Skip already-redacted text, candidates, and boxes

# ---------------------------------------------------------------------------
# HIDDEN-CONTENT CLEANUP
# ---------------------------------------------------------------------------
HIDDEN_CLEANUP: bool = True

# Mask opacity and color boundaries
MASK_DARK_MAX: float = 0.20          # all channels <= this -> dark mask
MASK_INCLUDE_WHITE: bool = True      # white-out rectangles are masks too
MASK_WHITE_MIN: float = 0.95         # all channels >= this -> white mask
MASK_MIN_OPACITY: float = 0.98       # translucent shapes hide nothing
MASK_MIN_AREA: float = 1.0           # pt^2, ignore specks

# Coverage fractions for planning and verification
HIDDEN_COVER_FRACTION: float = 0.50
HIDDEN_VERIFY_FRACTION: float = 0.70

# Image masks
HIDDEN_IMAGE_COVERS: bool = True
HIDDEN_IMAGE_MAX_PAGE_PCT: float = 30.0
HIDDEN_IMAGE_SOLID_FRACTION: float = 0.97

# Off-page and invisible text
REMOVE_OFFPAGE_TEXT: bool = True
REMOVE_INVISIBLE_TEXT: bool = False

# Mask sanitization
MASK_SANITIZE: bool = True
MASK_SANITIZE_MIN_SIDE: float = 4.0
MASK_SANITIZE_MIN_AREA: float = 50.0
MASK_SANITIZE_MAX_PER_PAGE: int = 400

# Edge glyphs expansion
EDGE_GLYPH_EXPAND: bool = True

# ---------------------------------------------------------------------------
# HARD-CODED RULES
# ---------------------------------------------------------------------------
ALWAYS_REDACT: List[str] = [
    "UVA",
    "UVA Alumni Hall",
    "NXP",
    "NXP Champions",
    "Centerbrook",
    "Centerbrook Architects and Planners",
    "Bennett-Pless",
    "STG Design",
    "STG Design, Inc.",
    "Perkins&Will",
    "PERKINS&WILL",
    "Perkins & Will",
    "PERKINS & WILL",
    "Perkins and Will",
    "PERKINS AND WILL",
    "Perkins+Will",
    "PERKINS+WILL",
    "Perkins Will",
    "PERKINS WILL",
    "perkinswill.com",
    "PERKINSWILL.COM",
    "perkinswill",
    "PERKINSWILL",
    "thefireconsultants.com",
    "THEFIRECONSULTANTS.COM",
    "The Fire Consultants, Inc.",
    "THE FIRE CONSULTANTS, INC.",
    "The Fire Consultants",
    "THE FIRE CONSULTANTS",
    "Fire Consultants",
    "FIRE CONSULTANTS",
    "Brian C. Gagnon",
    "BRIAN C. GAGNON",
    "Brian Gagnon",
    "BRIAN GAGNON",
    "Brian D. Gagnon",
    "BRIAN D. GAGNON",
    "Gagnon",
    "GAGNON",
    "John R. Shwalter",
    "JOHN R. SHWALTER",
    "John Shwalter",
    "JOHN SHWALTER",
    "Shwalter",
    "SHWALTER",
    "Ammee Snyder",
    "AMMEE SNYDER",
    "Ammee",
    "AMMEE",
    "Snyder",
    "SNYDER",
    "ammee.snyder@perkinswill.com",
    "bgagnon@thefireconsultants.com",
    "Mike Chee",
    "MIKE CHEE",
    "Chee",
    "CHEE",
    "2 Bryant Street",
    "2 BRYANT STREET",
    "2 Bryant St",
    "2 BRYANT ST",
    "2 Bryant",
    "2 BRYANT",
    "1777 California Blvd",
    "1777 CALIFORNIA BLVD",
    "1777 California Blvd.",
    "1777 California",
    "13-1635",
    "13-1638",
    "Harwood",
    "HARWOOD",
    "Harwood District",
    "HARWOOD DISTRICT",
    "Harwood Street",
    "HARWOOD STREET",
    "Harry Hines",
    "HARRY HINES",
    "Harry Hines Blvd",
    "HARRY HINES BLVD",
    "Harry Hines Blvd.",
    "HARRY HINES BLVD.",
    "Moody Street",
    "MOODY STREET",
    "Moody St",
    "MOODY ST",
    "JJA",
    "JJA, Inc.",
    "JJA Inc",
    "JJA Inc.",
    "F-1290",
    "LB 32",
    "Suite M-2100",
    "Nancy J. Escano",
    "NANCY J. ESCANO",
    "Nancy J. Esgano",
    "NANCY J. ESGANO",
    "Escano",
    "ESCANO",
    "Esgano",
    "ESGANO",
    "C22219",
    "Christopher Diggs",
    "CHRISTOPHER DIGGS",
    "Diggs",
    "DIGGS",
    "10311",
    "James Pole",
    "JAMES POLE",
    "TEXAS L.I.C. #658",
    "L.I.C. #658",
    "TEXAS L.I.C.",
    "Kent Mendenhall",
    "KENT MENDENHALL",
    "Mendenhall",
    "MENDENHALL",
    "Studio Outside",
    "STUDIO OUTSIDE",
    "James Passaglia",
    "James T. Passaglia",
    "Passaglia",
    "PASSAGLIA",
    "3841",
    "salasobrien.com",
    "jim.passaglia@salasobrien.com",
    "510-208-3300",
    "Ann Marie Murtagh",
    "Murtagh",
    "MURTAGH",
    "2310861",
    "Ann S. Kraynak",
    "Kraynak",
    "KRAYNAK",
    "2321252",
    "Rhonda McRae",
    "McRae",
    "MCRAE",
    "2238245",
    "Jesse Blout",
    "JESSE BLOUT",
    "Blout",
    "Michael Cohen",
    "MICHAEL COHEN",
    "Cohen",
    "COHEN",
    "Rich Hillis",
    "RICH HILLIS",
    "Hillis",
    "HILLIS",
    "Kate Hermann Stacy",
    "Kate Hermann",
    "Hermann",
    "HERMANN",
    "Stacy",
    "STACY",
    "Dennis J. Herrera",
    "DENNIS J. HERRERA",
    "Herrera",
    "HERRERA",
    "Austin Yang",
    "Yang",
    "YANG",
    "Catherine H. Ellis",
    "CATHERINE H. ELLIS",
    "Ellis",
    "ELLIS",
    "Richard Tam",
    "RICHARD TAM",
    "Tam",
    "TAM",
    "Trammell Crow Company",
    "Trammell Crow",
    "Trammell",
    "TRAMMELL",
    "490 Brannan Property LLC",
    "490 Brannan",
    "Brannan",
    "BRANNAN",
    "Salas O'Brien",
    "SalasOBrien",
    "Haley & Aldrich",
    "Haley Aldrich",
    "Harwood District",
    "HARWOOD DISTRICT",
    "FILE INFORMATION",  # plot-stamp label; the stamp's firm name is learned
]

NEVER_REDACT: List[str] = []

REGION_RULES: List[Tuple[float, float, float, float]] = []

# ---------------------------------------------------------------------------
# LOGO DETECTION TUNABLES
# ---------------------------------------------------------------------------
LOGO_AUTO: bool = True
LOGO_MIN_AREA_PCT: float = 0.02
LOGO_MAX_AREA_PCT: float = 6.0
LOGO_MAX_ASPECT: float = 8.5
LOGO_MAX_WORDS_INSIDE: int = 4
LOGO_EDGE_BAND: float = 0.22
LOGO_IMAGE_ALWAYS_UNDER_PCT: float = 0.25
LOGO_MIN_PAGE_FRACTION: float = 0.30
LOGO_CONSENSUS_SAMPLE: int = 8
LOGO_MIN_PAGES_ABSOLUTE: int = 2

# ---------------------------------------------------------------------------
# RASTER IMAGE CONFIDENCE EVALUATOR TUNABLES
# ---------------------------------------------------------------------------
RASTER_EVAL_ENABLED: bool = True
RASTER_CONFIDENCE_AUTO_REDACT: float = 0.75  # Score >= this -> high confidence (auto-redact)
RASTER_CONFIDENCE_REVIEW: float = 0.45       # Score >= this -> medium confidence (review in CSV)

# Feature weights (sum to 1.0)
RASTER_WEIGHT_RECURRENCE: float = 0.35      # cross-page statistical recurrence
RASTER_WEIGHT_MARGIN: float = 0.25          # in title-block outer margin or corner
RASTER_WEIGHT_ASPECT: float = 0.15          # compact / square logo aspect ratio
RASTER_WEIGHT_AREA: float = 0.15            # optimal brand mark sizing band
RASTER_WEIGHT_ISOLATION: float = 0.10       # standalone image, not a CAD drawing tile

# ---------------------------------------------------------------------------
# RASTER IMAGE OCR TUNABLES
# ---------------------------------------------------------------------------
RASTER_OCR_ENABLED: bool = True             # Run OCR on raster candidate images
RASTER_OCR_MIN_SIDE: float = 24.0           # Ignore specks smaller than 24pt
RASTER_OCR_MAX_AREA_PCT: float = 12.0       # Ignore large background imagery
RASTER_OCR_DPI: int = 150                   # Resolution for raster image OCR crop

# Colour rule
LOGO_COLOUR: bool = True
LOGO_COLOUR_MAX_AREA_PCT: float = 1.0
LOGO_COLOUR_MIN_AREA_PCT: float = 0.01
LOGO_COLOUR_SATURATION: float = 0.12
LOGO_SCAN_DPI: int = 18
LOGO_SCAN_BLOCK: int = 6
LOGO_COLOUR_MERGE_BLOCKS: int = 4
LOGO_COLOUR_PAD: float = 6.0

# Text wordmark rule
LOGO_TEXT_MARKS: bool = True
LOGO_TEXT_MARKS_AUTO: bool = True
LOGO_RASTER_MIN_PAGE_FRACTION: float = 0.30
LOGO_TILE_GAP: float = 3.0
LOGO_TEXT_MIN_FRACTION: float = 0.60
LOGO_TEXT_MAX_CHARS: int = 24
LOGO_TEXT_MIN_CHARS: int = 3

TITLEBLOCK_VOCAB = {
    "sheet", "revisions", "revision", "legend", "dwg", "title", "project",
    "no", "number", "date", "scale", "size", "key", "plan", "notes", "note",
    "general", "description", "issuances", "issued", "address", "city",
    "state", "zip", "code", "drawn", "checked", "approved", "north", "ref",
    "area", "level", "floor", "building", "package", "index", "cover",
    "detail", "section", "elevation", "schedule", "symbol", "abbreviations",
    "interim", "admin", "product", "design", "type", "overall", "of", "for",
    "not", "construction", "preliminary", "subject", "site", "adaptation",
    "to", "in", "at", "on", "from", "with", "into",
    "author", "checker", "name", "phase", "job", "by", "facsimile", "telephone",
    "engineer", "civil", "structural", "mechanical", "electrical", "plumbing",
    "mep", "schematic", "as", "indicated", "owner", "client", "consultant",
    "architect", "landscape", "interior", "seal", "stamp", "sealed", "and",
    "the", "dates", "time", "print", "rev", "drawing", "file", "computer",
    "informational", "purposes", "only", "intended",
    "issues", "sd", "bldg", "suite", "team",
}

MAX_ART_RECTS: int = 4000
LOGO_REGIONS: List[Tuple[float, float, float, float]] = []
DETECTOR_PASS: bool = True

STAMP_ORG_DETECTION: bool = True
STAMP_MAX_CHARS: int = 60

AUTO_CATEGORIES = {
    "email", "phone", "url", "street_address", "po_box",
    "street_name", "letter_spaced_street", "full_address", "city_state_zip", "pin_code",
    "suite_line", "suite_lb_line", "firm_registration_number", "labelled_address", "address_value",
    "cad_file_path", "licence_number", "labelled_person",
    "labelled_company", "company_legal", "company_value", "role_value",
    "company_brand",
    "table_manufacturer", "table_contact", "table_person",
    "table_organization", "table_column_cell",
    "project_number", "project_name", "copyright", "title_block_text",
    "stamp_org", "stamp", "consultant_block", "raster_logo", "map_image",
}

TABLE_DETECTION_ENABLED: bool = True
REDACT_TABLE_HEADERS: bool = True

AUTO_MEDIUM_CATEGORIES = {
    "company_descriptive", "project_number",
    "copyright", "title_block_text", "raster_logo",
}

# ---------------------------------------------------------------------------
# LLM VERIFICATION FALLBACK TUNABLES
# ---------------------------------------------------------------------------
LLM_VERIFY_ENABLED: bool = True     # Enabled by default; combines rules and LLM automatically
LLM_PROVIDER: str = os.environ.get("LLM_PROVIDER", "auto")
LLM_MODEL: Optional[str] = (
    os.environ.get("AZURE_OPENAI_DEPLOYMENT")
    or os.environ.get("OPENAI_MODEL")
    or os.environ.get("LLM_MODEL")
    or "gpt-4o"
)
LLM_API_KEY: Optional[str] = (
    os.environ.get("AZURE_OPENAI_API_KEY")
    or os.environ.get("OPENAI_API_KEY")
    or os.environ.get("GEMINI_API_KEY")
)
LLM_BASE_URL: Optional[str] = os.environ.get("OPENAI_BASE_URL")

# Azure OpenAI Specific Defaults
AZURE_OPENAI_ENDPOINT: Optional[str] = os.environ.get(
    "AZURE_OPENAI_ENDPOINT",
    "https://oai-dd-aiml-oes-docclassifier.openai.azure.com/"
)
AZURE_OPENAI_API_KEY: Optional[str] = os.environ.get("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_API_VERSION: str = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
AZURE_OPENAI_DEPLOYMENT: str = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")

# ---------------------------------------------------------------------------
# CLI & WORKER STATE SYNCHRONIZATION
# ---------------------------------------------------------------------------
_CLI_SETTINGS = (
    "HIDDEN_CLEANUP", "REMOVE_INVISIBLE_TEXT", "REMOVE_OFFPAGE_TEXT",
    "MASK_INCLUDE_WHITE", "MASK_SANITIZE", "STAMP_ORG_DETECTION",
    "RASTER_EVAL_ENABLED", "RASTER_CONFIDENCE_AUTO_REDACT", "RASTER_CONFIDENCE_REVIEW",
    "RASTER_OCR_ENABLED", "LLM_VERIFY_ENABLED", "LLM_PROVIDER", "LLM_MODEL"
)


def apply_cli_options(args: Any) -> None:
    """Command-line switches override the tunables for this run."""
    global HIDDEN_CLEANUP, REMOVE_INVISIBLE_TEXT, REMOVE_OFFPAGE_TEXT
    global MASK_INCLUDE_WHITE, MASK_SANITIZE
    global LLM_VERIFY_ENABLED, LLM_PROVIDER, LLM_MODEL, LLM_API_KEY, LLM_BASE_URL
    if getattr(args, "no_hidden", False):
        HIDDEN_CLEANUP = False
    if getattr(args, "strip_invisible", False):
        REMOVE_INVISIBLE_TEXT = True
    if getattr(args, "keep_offpage", False):
        REMOVE_OFFPAGE_TEXT = False
    if getattr(args, "no_white_masks", False):
        MASK_INCLUDE_WHITE = False
    if getattr(args, "no_mask_clean", False):
        MASK_SANITIZE = False
    if getattr(args, "no_llm", False):
        LLM_VERIFY_ENABLED = False
    elif getattr(args, "llm_verify", False):
        LLM_VERIFY_ENABLED = True
    if getattr(args, "llm_provider", None):
        LLM_PROVIDER = args.llm_provider
    if getattr(args, "llm_model", None):
        LLM_MODEL = args.llm_model
    if getattr(args, "llm_api_key", None):
        LLM_API_KEY = args.llm_api_key


def get_settings_snapshot() -> Dict[str, Any]:
    """Capture current settings for worker processes."""
    g = globals()
    return {name: g[name] for name in _CLI_SETTINGS}


def restore_settings(snapshot: Dict[str, Any]) -> None:
    """Restore settings snapshot in worker process."""
    globals().update(snapshot)

