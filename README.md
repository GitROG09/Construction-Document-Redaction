# Construction PDF redaction

`redaction.py` is a single entry point for the two bundled projects. Choose the
type explicitly; it does not classify PDFs or split mixed drawing/specification
documents. Their source, rules, configuration, review interface, tools, and
tests are under `engines\specification` and `engines\drawings`. The original
projects are not used at runtime.

## Setup

Run these commands from this directory using a compatible Python 3.12 or 3.13:

```powershell
python -m venv engines\specification\.venv
python -m venv engines\drawings\.venv
.\engines\specification\.venv\Scripts\python.exe -m pip install -e .\engines\specification
.\engines\drawings\.venv\Scripts\python.exe -m pip install -e .\engines\drawings
```

The engines use separate environments because their PyMuPDF requirements
differ. The wrapper itself needs Python 3.10+. See each bundled project's
README for full configuration, OCR, and direct CLI instructions.

Secrets, original PDFs, learned lexicons, caches, pseudonym mappings, session
data, and existing virtual environments were not copied. The specification
configuration uses `AZURE_OPENAI_API_KEY` as the environment variable name.
Configure Azure credentials and endpoint locally before using Azure features;
previous learned decisions and pseudonyms are not automatically available.

## Graphical workspace

Double-click `launch_gui.bat`, or run:

```powershell
.\engines\drawings\.venv\Scripts\python.exe .\gui.py
```

Keep the terminal open while using the browser. Upload a PDF, choose drawings
or specifications, and start processing. Specifications run in autonomous
mode and may send document text to the configured Azure OpenAI service;
optional visual review also sends page images. The interface asks you to
confirm this before processing.
The interface uses the drawing environment's compatible PyMuPDF version for
manual editing; the selected processing engine still runs in its own environment.

After processing succeeds, compare pages side by side. Draw boxes on the
redacted page and apply them, or search for selectable text and redact matches
on the current page or across the document. These operations edit the already
processed PDF, not the original. Search does not perform OCR; draw boxes for
scanned text or images. Manual redaction removes text and image pixels and
may remove vector paths touching a box, including nearby drawing lines.

Manual edits are checked for extractable text remaining inside the selected
areas, but the original engine's complete verification is **not** rerun. They
cannot guarantee removal of all sensitive information or preservation of all
graphics. Inspect the final PDF before sharing. Failed processing remains
unavailable for download; see the processing log for quarantine details.

The server binds to localhost and uses a private session URL; don't share that
URL. Uploaded originals, processed PDFs, candidate files and logs persist
under `gui_sessions` until you delete them. Protect that directory and the
engines' own state and reports from other local users. Restarting the server
does not restore open review sessions.

## Specifications

```powershell
python .\redaction.py specification "C:\input\spec.pdf" -o "C:\output"
python .\redaction.py specification "C:\input" -o "C:\output" --mode autonomous
python .\redaction.py specification "C:\input" -o "C:\output" --mode autonomous --blackout --visual-llm
```

The default HITL mode prepares a session, not a released PDF. Follow the
engine's printed instructions to review and finalize it. Autonomous mode
uses the specification project's existing policies, pseudonymization,
verification and quarantine. `--blackout` changes the rendering of sensitive
content; `--visual-llm` opts in to graphic/visual review. The underlying
specification configuration can also use Azure OpenAI for text analysis.
Review its configuration and data-sharing requirements before running it.

## Drawings

Autonomous rule-based processing:

```powershell
python .\redaction.py drawing "C:\input\drawing.pdf" -o "C:\output" --workers 2
```

The drawing engine scans, applies redactions and runs its existing term and
hidden-content verification. A PDF is published only if its command reports
success and a separate page-level native-text preservation check passes. The
preservation check conservatively compares source and output word counts,
excluding approved candidate terms and the drawing engine's built-in forced
terms. It can quarantine legitimate changes and does not check drawing
geometry, images or text inside raster images. Failed or interrupted generated
PDFs remain in the output's `quarantine` directory. Candidate reports are stored
in `candidates`. Low
confidence candidates marked `review` are not approved automatically.

The wrapper uses the drawing engine's deterministic scan and redact CLI, not
its GPT-4o vision runner. The complete original drawing package and runner
are included for direct use; consult its README and review its behavior and
data-sharing implications before using features outside this wrapper.

For manual candidate review:

```powershell
python .\redaction.py drawing-scan "C:\input\drawing.pdf" -o "C:\private-review"
# Edit DECISION in drawing_candidates.csv: set every row to redact or keep.
python .\redaction.py drawing "C:\input\drawing.pdf" -o "C:\output" --review-dir "C:\private-review"
```

The source record generated alongside each CSV binds it to the scanned PDF.
Do not change the PDF between scanning and applying review. Drawing review is
the existing CSV/term workflow, not the specification Streamlit session:
the drawing engine may independently target detected fields, graphics and
hidden content even if a candidate is marked `keep`. Drawing pseudonymization
is not provided. Drawing LLM candidate verification is disabled by this
wrapper. The engine's other existing detection settings remain in effect.

For either engine, a directory input processes top-level PDFs sequentially.
Use a separate output directory. Existing outputs and candidate reports are
never intentionally overwritten; choose a fresh directory for a new run.
Engine state and reports are created beneath the corresponding bundled project.

Candidate CSVs, source PDFs, session data, and pseudonym mappings can contain
sensitive information. Protect them separately from release files. Automated
verification checks detected/planned content and is **not proof** that all
sensitive content was found or that technical content was preserved. Inspect
outputs and verification results before disclosure.
