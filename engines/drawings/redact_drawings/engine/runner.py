"""
Execution runner and multiprocessing orchestration for single files, uploaded streams, and batches.
Supports splitting PDFs into page chunks, processing them concurrently, and reassembling the merged PDF.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import io
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Sequence, Dict, Optional, Union, Tuple, BinaryIO, Any

import fitz

from ..core import config
from ..core.glossary import norm
from ..detection.detectors import compile_terms
from ..detection.fields import learn_org_names, _LEARNED_ORGS
from ..detection.logos import (
    learn_logos,
    learn_raster_logos,
    learn_text_marks,
    reset_learned,
    get_learned_snapshot,
    restore_learned,
)
from .planner import plan_page
from .executor import apply_plan, preview_plan, scrub
from .verifier import redaction_preserves_layout, layout_warning, verify
from .scanner import resolve_terms


def resolve_workers(requested: int, units: int, minimum_units: int = 2) -> int:
    """
    Determine worker count:
      - requested > 0: use requested count (capped at number of work units)
      - requested == 0: auto-detect CPU count (capped at 8) if units >= minimum_units, else 1
    """
    if requested and requested > 0:
        n = requested
    else:
        n = min(os.cpu_count() or 1, 8) if units >= minimum_units else 1
    return max(1, min(n, units))


def partition_page_chunks(total_pages: int, chunk_size: Optional[int] = None,
                          n_workers: int = 1) -> List[List[int]]:
    """
    Partition total_pages into contiguous parts/chunks of page indices.

    If chunk_size is specified (> 0), each part contains at most chunk_size pages.
    Otherwise, if n_workers > 1, pages are divided evenly into n_workers parts.
    """
    page_ids = list(range(total_pages))
    if not page_ids:
        return []

    if chunk_size is not None and chunk_size > 0:
        return [page_ids[i:i + chunk_size] for i in range(0, len(page_ids), chunk_size)]

    if n_workers <= 1:
        return [page_ids]

    k, m = divmod(len(page_ids), n_workers)
    out, start = [], 0
    for i in range(n_workers):
        end = start + k + (1 if i < m else 0)
        chunk = page_ids[start:end]
        if chunk:
            out.append(chunk)
        start = end
    return out


def _process_pages(doc, page_ids: Sequence[int], pats, preview: bool, stats, quiet: bool,
                   terms: Sequence[str] = ()) -> None:
    for idx in page_ids:
        page = doc[idx]
        plan = plan_page(page, pats, stats, approved_terms=terms)
        if preview:
            preview_plan(page, plan)
        else:
            apply_plan(page, plan, stats)
        visible = len(plan.text) + len(plan.art) + len(plan.quads)
        stats["boxes"] += visible
        stats["hidden_boxes"] += len(plan.hidden)
        if not quiet:
            extra = []
            if plan.hidden:
                extra.append(f"{len(plan.hidden)} hidden")
            if plan.masks:
                extra.append(f"{len(plan.masks)} mask(s) cleaned")
            note = f"  (+ {', '.join(extra)})" if extra else ""
            print(f"  page {idx + 1:>3}/{doc.page_count}: {visible} box(es){note}")


def _redact_chunk(job):
    """
    Worker process task: redacts one contiguous chunk/part of pages.
    Returns: (chunk_idx, first_page_idx, page_count, mini_pdf_bytes, stats)
    """
    chunk_idx, total_chunks, pdf_path, page_ids, terms, preview, settings, learned = job
    config.restore_settings(settings)
    restore_learned(learned)

    doc = fitz.open(pdf_path)
    stats = defaultdict(int)
    pats = compile_terms(terms)
    _process_pages(doc, page_ids, pats, preview, stats, quiet=True, terms=terms)

    # Retain only the chunk's pages and serialize to in-memory bytes
    doc.select(page_ids)
    data = doc.tobytes(garbage=3, deflate=True)
    doc.close()

    return chunk_idx, page_ids[0], len(page_ids), data, dict(stats)


def run(
    pdf: Union[str, Path, bytes, io.BytesIO],
    out: Optional[Union[str, Path]] = None,
    terms: Sequence[str] = (),
    preview: bool = False,
    quiet: bool = False,
    workers: int = 0,
    chunk_size: Optional[int] = None,
) -> Union[Dict[str, int], Tuple[Dict[str, int], bytes]]:
    """
    Core redaction pipeline supporting both local file paths and uploaded PDF bytes/streams.

    Steps:
      1. Ingest input (disk file or temporary backing file for uploaded bytes).
      2. Document-wide pattern consensus (logos, title-block stamps, org names).
      3. Partition pages into parts according to chunk_size or worker count.
      4. Concurrently process chunks across worker processes in parallel.
      5. Reassemble redacted parts in sequential order and merge into a unified PDF.
      6. Scrub metadata, TOC, and attachments.
      7. Save to `out` (if path provided) or return `(stats, merged_bytes)`.
    """
    temp_file_path: Optional[str] = None
    source_path: str = ""

    # Step 1: Ingest input (handle uploaded bytes / streams vs disk path)
    if isinstance(pdf, (bytes, io.BytesIO)):
        # Write uploaded bytes to a named temp file so workers can mmap without IPC overhead
        raw_bytes = pdf if isinstance(pdf, bytes) else pdf.getvalue()
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
            tf.write(raw_bytes)
            temp_file_path = tf.name
            source_path = tf.name
    elif isinstance(pdf, (str, Path)):
        source_path = str(Path(pdf).resolve())
    else:
        raise TypeError(f"Unsupported PDF input type: {type(pdf)}")

    try:
        doc = fitz.open(source_path)
        reset_learned()
        stats = defaultdict(int)
        stats["pages"] = doc.page_count

        if not preview and not quiet and not redaction_preserves_layout():
            print("  " + layout_warning())

        # Step 2: Global document-wide pattern and consensus learning
        have = {norm(t) for t in terms}
        terms = list(terms) + [n for n in learn_org_names(doc) if norm(n) not in have]

        if config.LOGO_AUTO:
            if not quiet:
                print("  learning logo positions across pages ...")
            learn_logos(doc)
            learn_raster_logos(doc)
            learn_text_marks(doc)

        # Step 3: Partition pages into parts/chunks
        total_pages = doc.page_count
        chunks = partition_page_chunks(total_pages, chunk_size=chunk_size,
                                       n_workers=workers if workers > 0 else (os.cpu_count() or 1))
        num_chunks = len(chunks)
        n_workers = resolve_workers(workers, num_chunks, minimum_units=2) if workers != 1 else 1

        merged = None
        start_time = time.time()

        # Step 4: Concurrent Processing
        if n_workers > 1 and num_chunks > 1:
            if not quiet:
                avg_size = round(total_pages / num_chunks, 1)
                print(f"  Splitting {total_pages} page(s) into {num_chunks} part(s) "
                      f"(~{avg_size} pages/part) for concurrent processing on {n_workers} worker(s)...")

            try:
                jobs = [
                    (i, num_chunks, source_path, chunk, terms, preview,
                     config.get_settings_snapshot(), get_learned_snapshot())
                    for i, chunk in enumerate(chunks)
                ]

                results = []
                with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
                    futures = {ex.submit(_redact_chunk, job): job[0] for job in jobs}
                    for fut in concurrent.futures.as_completed(futures):
                        res = fut.result()
                        results.append(res)
                        chunk_i, first_p, count_p, _bytes, st = res
                        if not quiet:
                            print(f"    [Part {chunk_i + 1}/{num_chunks}: pages {first_p + 1}-{first_p + count_p}] "
                                  f"redacted {st.get('boxes', 0)} box(es)")

                # Step 5: Ordered Reassembly & Merge
                results.sort(key=lambda r: r[0])
                if not quiet:
                    print(f"  Merging {len(results)} redacted parts in order...")

                merged = fitz.open()
                for _idx, _first, _count, chunk_data, st in results:
                    part = fitz.open("pdf", chunk_data)
                    merged.insert_pdf(part)
                    part.close()
                    for k, v in st.items():
                        stats[k] += v

                doc.close()
                doc = merged

                elapsed = time.time() - start_time
                if not quiet:
                    print(f"  Processed {total_pages} pages across {num_chunks} parts in {elapsed:.2f}s")

            except Exception as exc:
                print(f"  ! parallel run failed ({exc}); falling back to single process")
                if merged is not None:
                    merged.close()
                doc.close()
                doc = fitz.open(source_path)
                stats.clear()
                stats["pages"] = doc.page_count
                n_workers = 1

        # Single process fallback or single-page execution
        if n_workers <= 1 or num_chunks <= 1:
            all_pages = list(range(total_pages))
            _process_pages(doc, all_pages, compile_terms(terms), preview, stats, quiet, terms=terms)

        # Step 6: Document scrubbing
        if not preview:
            scrub(doc, stats)

        # Step 7: Output generation
        if out is not None:
            out_path = Path(out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                doc.save(str(out_path), garbage=4, deflate=True, clean=True)
            except Exception as e:
                # Handle Windows file locking (e.g. Acrobat/Chrome/Edge has destination open)
                if "Permission denied" in str(e) or isinstance(e, PermissionError):
                    counter = 1
                    fallback_path = out_path.with_stem(f"{out_path.stem}_{counter}")
                    while fallback_path.exists():
                        try:
                            with open(fallback_path, "a+b"):
                                break
                        except Exception:
                            counter += 1
                            fallback_path = out_path.with_stem(f"{out_path.stem}_{counter}")
                    print(f"\n  ! NOTICE: '{out_path.name}' is currently open in a PDF viewer.")
                    print(f"  ! Successfully saved complete {doc.page_count}-page output to -> {fallback_path.name}")
                    doc.save(str(fallback_path), garbage=4, deflate=True, clean=True)
                else:
                    raise
            doc.close()
            return dict(stats)
        else:
            output_bytes = doc.tobytes(garbage=4, deflate=True, clean=True)
            doc.close()
            return dict(stats), output_bytes

    finally:
        # Clean up temporary uploaded file if one was created
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except Exception:
                pass


def process_uploaded_pdf(
    pdf_data: Union[bytes, io.BytesIO, str, Path],
    terms: Sequence[str] = (),
    output_path: Optional[Union[str, Path]] = None,
    chunk_size: Optional[int] = None,
    workers: int = 0,
    preview: bool = False,
    quiet: bool = True,
) -> Tuple[Dict[str, int], Optional[bytes]]:
    """
    High-level API for processing uploaded PDFs.
    Splits the PDF into parts according to number of pages, processes each part
    simultaneously across worker processes, redacts sensitive elements,
    and merges the parts back into order.

    Returns:
      (stats_dictionary, output_pdf_bytes_or_None)
    """
    res = run(
        pdf=pdf_data,
        out=output_path,
        terms=terms,
        preview=preview,
        quiet=quiet,
        workers=workers,
        chunk_size=chunk_size,
    )
    if output_path is not None:
        return res, None
    return res


def _batch_one(job):
    """Worker for `batch`: redact + verify one file, return its console output."""
    i, pdf, review, outdir, settings = job
    config.restore_settings(settings)
    p = Path(pdf)
    buf = io.StringIO()
    code = 0
    with contextlib.redirect_stdout(buf):
        try:
            terms = resolve_terms(p, Path(review) if review else None, [], True)
            dst = Path(outdir) / f"document_{i:03d}.pdf"
            st = run(p, dst, terms, False, quiet=True, workers=1)
            print(f"   {st['boxes']} box(es), {st['hidden_boxes']} hidden, "
                  f"{st['refused_area']} refused")
            learned = [n for n in sorted(_LEARNED_ORGS)
                       if norm(n) not in {norm(t) for t in terms}]
            code |= verify(dst, list(terms) + learned, quiet=True)
            if st["hidden_errors"] or st["truncated_pages"]:
                code |= 1
        except Exception as exc:
            print(f"   FAILED: {exc}")
            code |= 1
    return i, p.name, buf.getvalue(), code
