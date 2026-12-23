"""
Data structures and token/line models for drawing pages.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import List, Tuple, Sequence, Dict, Any, Optional

try:
    import fitz
except ImportError:
    pass

from . import config


@dataclass
class Tok:
    text: str
    rect: "fitz.Rect"
    line: Tuple[int, int]
    wno: int


def tokens(page, filter_redacted: bool = True) -> List[Tok]:
    existing_idx = None
    if filter_redacted and getattr(config, "IGNORE_ALREADY_REDACTED", True):
        from .geometry import get_existing_redactions_index
        existing_idx = get_existing_redactions_index(page)

    out = []
    for x0, y0, x1, y1, w, b, l, n in page.get_text("words"):
        if not w.strip():
            continue
        r = fitz.Rect(x0, y0, x1, y1)
        if existing_idx and existing_idx.is_redacted(r, threshold=0.45):
            continue
        out.append(Tok(w.strip(), r, (b, l), n))
    return out


def lines(toks: List[Tok]):
    """
    Group tokens into logical lines.
    CRITICAL: sort by word number (reading order), NEVER by x0.
    """
    buckets: "OrderedDict[Tuple[int, int], List[Tok]]" = OrderedDict()
    for t in toks:
        buckets.setdefault(t.line, []).append(t)

    for _k, ts in buckets.items():
        ts = sorted(ts, key=lambda t: t.wno)
        parts, spans, cur = [], [], 0
        for t in ts:
            spans.append((cur, cur + len(t.text)))
            parts.append(t.text)
            cur += len(t.text) + 1
        yield " ".join(parts), ts, spans


def span_tokens(span: Tuple[int, int], ts: Sequence[Tok], spans: Sequence[Tuple[int, int]]) -> List[Tok]:
    s, e = span
    return [t for t, (a, b) in zip(ts, spans) if a < e and b > s]


@dataclass
class Cand:
    text: str
    cat: str
    conf: str
    pages: List[int] = field(default_factory=list)
    hits: int = 0
    ctx: str = ""


RANK: Dict[str, int] = {"high": 3, "medium": 2, "low": 1}

CSV_COLUMNS: List[str] = [
    "DECISION", "TEXT", "CATEGORY", "CONFIDENCE", "HITS", "PAGES", "CONTEXT"
]


@dataclass
class HiddenPlan:
    boxes: List["fitz.Rect"] = field(default_factory=list)
    glyphs_all: List[Tuple[int, "fitz.Rect"]] = field(default_factory=list)
    vector_covers: list = field(default_factory=list)
    cover_glyphs: int = 0
    offpage_glyphs: int = 0
    invisible_glyphs: int = 0
    samples: List[str] = field(default_factory=list)


@dataclass
class PagePlan:
    text: list = field(default_factory=list)     # black fill, approved text
    quads: list = field(default_factory=list)    # black fill, slanted glyphs
    art: list = field(default_factory=list)      # black fill, logos / maps
    hidden: list = field(default_factory=list)   # delete only, NO fill
    masks: list = field(default_factory=list)    # [(rect, rgb)] re-filled masks

