"""
Pydantic models for document structure and text elements.
"""
from bisect import bisect_left, bisect_right
from pydantic import BaseModel, Field
from typing import Dict, Iterable, List, Optional, Literal
from enum import Enum


class ZoneType(str, Enum):
    HEADER = "header"
    FOOTER = "footer"
    MARGIN = "margin"
    BODY = "body"
    UNKNOWN = "unknown"


class TextBlock(BaseModel):
    """A block of text with spatial and contextual information."""
    text: str = Field(..., description="The text content")
    page_number: int = Field(..., ge=1, description="1-indexed page number")
    bbox: List[float] = Field(..., description="Bounding box [x0, y0, x1, y1]")
    zone: ZoneType = Field(default=ZoneType.UNKNOWN, description="Text zone (header/footer/body)")
    block_number: int = Field(..., description="Sequential block number on page")
    line_number: Optional[int] = Field(None, description="Line number within block")
    span_number: Optional[int] = Field(None, description="Span number within line")


class ImageWord(BaseModel):
    text: str
    bbox: List[float]


class Span(BaseModel):
    """A continuous span of text that represents a potential entity."""
    text: str = Field(..., description="The span text")
    start_char: int = Field(..., ge=0, description="Start character position in full text")
    end_char: int = Field(..., ge=0, description="End character position in full text")
    page_number: int = Field(..., ge=1, description="1-indexed page number")
    bbox: List[float] = Field(..., description="Bounding box [x0, y0, x1, y1]")
    zone: ZoneType = Field(default=ZoneType.UNKNOWN, description="Text zone")
    blocks: List[TextBlock] = Field(default_factory=list, description="Source text blocks")
    block_number: int = Field(default=0, ge=0)
    line_number: int = Field(default=0, ge=0)
    word_number: int = Field(default=0, ge=0)
    font_size: Optional[float] = Field(None, ge=0)
    has_superscript_suffix: bool = False
    is_ocr: bool = False
    image_bbox: Optional[List[float]] = None
    image_word_count: int = Field(default=0, ge=0)
    image_words: List[ImageWord] = Field(default_factory=list)
    image_kind: Optional[Literal["professional_seal", "identity_graphic"]] = None


class SpanRangeIndex:
    """Index one span snapshot while preserving its original match order."""

    def __init__(self, spans: List[Span], *, strict_ranges: bool = True):
        self.source_spans = spans
        self._strict_ranges = strict_ranges
        self._entries = sorted(
            (
                (span.start_char, span.end_char, position, span)
                for position, span in enumerate(spans)
                if not strict_ranges or span.start_char < span.end_char
            ),
            key=lambda entry: entry[0],
        )
        self._starts = [entry[0] for entry in self._entries]
        self._max_ends = []
        maximum_end = 0
        for entry in self._entries:
            maximum_end = max(maximum_end, entry[1])
            self._max_ends.append(maximum_end)

    def find(self, start_char: int, end_char: int) -> List[Span]:
        if self._strict_ranges and start_char >= end_char:
            return []
        left = bisect_right(self._max_ends, start_char)
        right = bisect_left(self._starts, end_char)
        matches = sorted(
            (entry[2], entry[3])
            for entry in self._entries[left:right]
            if entry[1] > start_char
        )
        return [span for _, span in matches]

    def overlaps(self, start_char: int, end_char: int) -> bool:
        if self._strict_ranges and start_char >= end_char:
            return False
        right = bisect_left(self._starts, end_char)
        return right > 0 and self._max_ends[right - 1] > start_char


class SpanCoverageIndex:
    """Track candidate coverage with page-local overlap snapshots."""

    def __init__(self, spans: Iterable[Span]):
        self._pages: Dict[int, SpanRangeIndex] = {}
        self.add(spans)

    def add(self, spans: Iterable[Span]) -> None:
        grouped: Dict[int, List[Span]] = {}
        for span in spans:
            grouped.setdefault(span.page_number, []).append(span)
        for page, added in grouped.items():
            previous = self._pages.get(page)
            values = (previous.source_spans if previous is not None else []) + added
            self._pages[page] = SpanRangeIndex(values, strict_ranges=False)

    def overlaps(self, span: Span) -> bool:
        index = self._pages.get(span.page_number)
        return index is not None and index.overlaps(span.start_char, span.end_char)


class Document(BaseModel):
    """Represents a processed specification document."""
    filename: str = Field(..., description="Original filename")
    page_count: int = Field(..., ge=1, description="Number of pages")
    text_blocks: List[TextBlock] = Field(default_factory=list, description="All text blocks")
    spans: List[Span] = Field(default_factory=list, description="Extracted text spans")
    metadata: dict = Field(default_factory=dict, description="PDF metadata")
    page_heights: List[float] = Field(default_factory=list)

    class Config:
        use_enum_values = True