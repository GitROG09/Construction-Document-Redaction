"""
Command-line interface argument parsing and dispatching.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from collections import defaultdict
from pathlib import Path

import fitz

from .core import config
from .core.glossary import norm
from .detection.logos import (
    reset_learned,
    learn_logos,
    learn_raster_logos,
    learn_text_marks,
    find_logos,
)
from .detection.raster_evaluator import RasterImageEvaluator
from .detection.fields import learn_org_names, _LEARNED_ORGS
from .engine.verifier import audit, verify, report
from .engine.scanner import scan, write_csv, resolve_terms, read_csv_terms
from .engine.runner import run, resolve_workers, _batch_one


def _add_workers_flag(p) -> None:
    p.add_argument("-j", "--workers", type=int, default=0,
                   help="parallel worker processes (0 = auto, 1 = off). "
                        "redact/preview: splits the pages of one PDF; "
                        "batch: one process per file")
    p.add_argument("-c", "--chunk-size", type=int, default=None,
                   help="number of pages per part/chunk for concurrent processing "
                        "(default: auto-partition pages across workers)")


def _add_hidden_flags(p) -> None:
    g = p.add_argument_group("hidden-content options")
    g.add_argument("--no-hidden", action="store_true",
                   help="skip the masked / off-page content cleanup entirely")
    g.add_argument("--strip-invisible", action="store_true",
                   help="remove ALL invisible (render mode 3) text, not just masked or approved")
    g.add_argument("--keep-offpage", action="store_true",
                   help="do not remove text lying outside the visible page")
    g.add_argument("--no-white-masks", action="store_true",
                   help="treat only dark shapes as masks (ignore white-out rectangles)")
    g.add_argument("--no-mask-clean", action="store_true",
                   help="do not wipe vector art / pixels lying beneath masks")


def _add_llm_flags(p) -> None:
    g = p.add_argument_group("llm-verification options")
    g.add_argument("--no-llm", action="store_true",
                   help="disable LLM verification and rely strictly on deterministic rules")
    g.add_argument("--llm-verify", action="store_true",
                   help="use LLM to verify and redact Low-confidence candidates (enabled by default when API key is present)")
    g.add_argument("--llm-provider", choices=["auto", "azure", "openai", "gemini"], default="auto",
                   help="LLM provider (default: auto-detected from environment)")
    g.add_argument("--llm-model", type=str, default=None,
                   help="LLM model or Azure deployment name (default: gpt-4o)")
    g.add_argument("--llm-api-key", type=str, default=None,
                   help="API key for LLM provider (or use AZURE_OPENAI_API_KEY / OPENAI_API_KEY env)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="redact.py",
        description="Accurate PDF redaction for drawing sets -- visible text, "
                    "logos AND content hidden under black boxes")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="list candidates -> candidates.csv")
    s.add_argument("pdf")
    s.add_argument("-o", "--out", default="candidates.csv")
    _add_llm_flags(s)

    for name, helptext in (("preview", "draw outlines, destroy nothing"),
                           ("redact", "apply real redaction")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("pdf")
        p.add_argument("-o", "--out", required=True)
        p.add_argument("-r", "--review", help="approved candidates.csv")
        p.add_argument("-t", "--term", action="append", help="extra literal (repeatable)")
        p.add_argument("--auto", action="store_true", help="include high-confidence hits")
        _add_hidden_flags(p)
        _add_workers_flag(p)
        _add_llm_flags(p)

    lv = sub.add_parser("llm-verify", help="run LLM verification on Low confidence candidates in CSV")
    lv.add_argument("csv", help="path to candidate review CSV")
    lv.add_argument("-o", "--out", help="output CSV (default: overwrites input CSV)")
    _add_llm_flags(lv)

    g = sub.add_parser("audit", help="report text that is hidden but still extractable")
    g.add_argument("pdf")
    g.add_argument("--show-text", action="store_true",
                   help="print samples of the hidden text found (it IS the leak)")

    g = sub.add_parser("logos", help="list/preview detected logos, no changes")
    g.add_argument("pdf")
    g.add_argument("-o", "--out", help="optional preview PDF with red outlines")
    g.add_argument("-p", "--pages", default="1-5",
                   help="page range to inspect, e.g. 1-5 or 2 (default 1-5)")

    v = sub.add_parser("verify", help="prove terms and hidden text are gone")
    v.add_argument("pdf")
    v.add_argument("-r", "--review")
    v.add_argument("-t", "--term", action="append")
    _add_hidden_flags(v)

    b = sub.add_parser("batch", help="redact every PDF in a folder")
    b.add_argument("folder")
    b.add_argument("-o", "--outdir", default="redacted")
    b.add_argument("-r", "--review")
    _add_hidden_flags(b)
    _add_workers_flag(b)

    a = ap.parse_args(argv)
    config.apply_cli_options(a)

    if a.cmd == "audit":
        return audit(Path(a.pdf), a.show_text)

    if a.cmd == "llm-verify":
        from .engine.llm_verifier import verify_low_confidence_csv
        try:
            st = verify_low_confidence_csv(
                Path(a.csv),
                out_path=Path(a.out) if a.out else None,
                provider=a.llm_provider,
                model=a.llm_model,
                api_key=a.llm_api_key,
            )
            print(f"LLM verification complete:")
            print(f"  Total candidates       : {st['total']}")
            print(f"  Skipped (High/Medium)  : {st['skipped_high_medium']} (strictly preserved)")
            print(f"  Low candidates verified: {st['low_sent']}")
            print(f"  Low promoted to REDACT : {st['low_redacted']}")
            print(f"  Updated CSV -> {a.out or a.csv}")
            return 0
        except Exception as e:
            print(f"Error during LLM verification: {e}")
            return 1

    if a.cmd == "scan":
        reset_learned()
        doc = fitz.open(a.pdf)
        print(f"Scanning {doc.page_count} page(s) of {Path(a.pdf).name} ...")
        c = scan(doc)
        doc.close()
        auto_llm = getattr(a, "llm_verify", False) or (not getattr(a, "no_llm", False) and config.LLM_VERIFY_ENABLED)
        if auto_llm:
            from .engine.llm_verifier import verify_low_confidence_candidates, has_llm_credentials, get_token_usage
            if has_llm_credentials():
                try:
                    promoted = verify_low_confidence_candidates(
                        c,
                        provider=a.llm_provider,
                        model=a.llm_model,
                        api_key=a.llm_api_key,
                    )
                    usage = get_token_usage()
                    print(f"LLM verified Low confidence: {promoted} candidate(s) promoted to REDACT.")
                    if usage.get("total_tokens", 0) > 0:
                        print(f"LLM Tokens: {usage['prompt_tokens']} prompt + {usage['completion_tokens']} completion = {usage['total_tokens']} total")
                except Exception as e:
                    print(f"Warning: LLM verification failed ({e}); preserving standard candidate decisions.")
        write_csv(c, Path(a.out))
        n = defaultdict(int)
        for x in c:
            n[x.conf] += 1
        print(f"\nFound {len(c)} candidates "
              f"(high={n['high']}, medium={n['medium']}, low={n['low']})")
        print(f"Review file -> {a.out}")
        print("Set DECISION to 'redact' or 'review', then run:  "
              f"python redact.py redact \"{a.pdf}\" -o out.pdf -r {a.out}")
        print("Tip: run `audit` to see text that is covered but still extractable.")
        return 0

    if a.cmd in ("preview", "redact"):
        terms = resolve_terms(Path(a.pdf), Path(a.review) if a.review else None,
                              a.term or [], a.auto)
        if not terms:
            print("No terms resolved; continuing with hidden-content cleanup only.")
        else:
            print(f"{len(terms)} term(s) to redact:")
            for t in terms[:25]:
                print("   -", t)
            if len(terms) > 25:
                print(f"   ... and {len(terms)-25} more")

        stats = run(Path(a.pdf), Path(a.out), terms, preview=(a.cmd == "preview"),
                    workers=a.workers, chunk_size=a.chunk_size)
        report(stats)
        print(f"  output                   : {a.out}")

        if a.cmd == "preview":
            print("\nPREVIEW ONLY - red=text, magenta=logo/map, blue=hidden text "
                  "that would be deleted, green=masks that would be wiped beneath. "
                  "Nothing was removed.")
            return 0
        learned = sorted(_LEARNED_ORGS)
        if learned:
            print(f"  firm names learned from plot stamps: {learned}")
        rc = verify(Path(a.out), list(terms) + [n for n in learned
                                                 if norm(n) not in {norm(t) for t in terms}])
        return 1 if (rc or stats.get("hidden_errors", 0) or stats.get("truncated_pages", 0)) else 0

    if a.cmd == "logos":
        reset_learned()
        doc = fitz.open(a.pdf)
        if "-" in a.pages:
            lo, hi = (int(x) for x in a.pages.split("-"))
        else:
            lo = hi = int(a.pages)
        hi = min(hi, doc.page_count)
        stats = defaultdict(int)
        learn_logos(doc)
        learn_raster_logos(doc)
        learn_text_marks(doc)
        from .detection.logos import _TEXT_MARKS
        if _TEXT_MARKS:
            print(f"Learned {len(_TEXT_MARKS)} recurring text wordmark(s):")
            for _rect, txt in sorted(_TEXT_MARKS, key=lambda k: k[1]):
                print(f"   {txt!r}")
            print()

        if config.RASTER_EVAL_ENABLED:
            evaluated_images = RasterImageEvaluator.evaluate_document(doc)
            if evaluated_images:
                print(f"Evaluated {len(evaluated_images)} raster image candidate(s):")
                for cand in evaluated_images:
                    tier_tag = f"[{cand.confidence_tier.upper()}]"
                    print(f"   p{cand.page_num}: score={cand.confidence_score:.2f} {tier_tag} ({'; '.join(cand.reasons[:2])})")
                print()
        total = 0
        for pno in range(lo, hi + 1):
            page = doc[pno - 1]
            w, h = page.mediabox.width, page.mediabox.height
            found = find_logos(page, stats)
            if found:
                print(f"page {pno}: {len(found)} logo candidate(s)")
                for r in found:
                    print(f"   rect {[round(v) for v in r]}   "
                          f"LOGO_REGIONS entry -> "
                          f"({r.x0/w:.4f}, {r.y0/h:.4f}, {r.x1/w:.4f}, {r.y1/h:.4f})")
                    if a.out:
                        page.draw_rect(r, color=(1, 0, 0), width=2.0)
                total += len(found)
        print(f"\nTOTAL {total} candidate(s)  "
              f"(raster={stats['logo_raster']}, vector={stats['logo_vector']}, "
              f"colour={stats['logo_colour']}, text={stats['logo_textmark']})")
        if a.out:
            doc.save(a.out, garbage=4, deflate=True, clean=True)
            print(f"Preview written -> {a.out} (red outlines, nothing removed)")
        doc.close()
        print("\nCopy any tuple above into LOGO_REGIONS at the top of this "
              "script to force that area on EVERY page.")
        return 0

    if a.cmd == "verify":
        terms = list(config.ALWAYS_REDACT) + list(a.term or [])
        if a.review:
            terms += read_csv_terms(Path(a.review))
        reset_learned()
        with fitz.open(a.pdf) as d:
            terms += learn_org_names(d)
        return verify(Path(a.pdf), terms)

    if a.cmd == "batch":
        src = Path(a.folder)
        outdir = Path(a.outdir)
        pdfs = sorted(src.glob("*.pdf"))
        if not pdfs:
            print(f"No PDFs in {src}")
            return 1
        n_workers = resolve_workers(a.workers, len(pdfs))
        jobs = [(i, str(p), a.review, str(outdir), config.get_settings_snapshot())
                for i, p in enumerate(pdfs, 1)]
        print(f"{len(pdfs)} PDF(s), {n_workers} worker process(es)")
        rc = 0
        if n_workers > 1:
            try:
                with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
                    for i, name, text, code in ex.map(_batch_one, jobs):
                        print(f"\n[{i}/{len(pdfs)}] {name}\n{text}", end="")
                        rc |= code
                return rc
            except Exception as exc:
                print(f"! parallel batch failed ({exc}); continuing one file at a time")
                rc = 0
        for job in jobs:
            i, name, text, code = _batch_one(job)
            print(f"\n[{i}/{len(pdfs)}] {name}\n{text}", end="")
            rc |= code
        return rc

    return 0

