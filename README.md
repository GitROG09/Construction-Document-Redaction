# Construction Document Redaction

A Windows-oriented workspace for reviewing and redacting construction
specification PDFs and architectural or engineering drawing PDFs. It brings
two specialized redaction engines together behind a local graphical workspace
and a command-line entry point.

The goal is to remove or pseudonymize identifying information while retaining
useful technical content. The tools use real PDF redaction operations rather
than relying solely on visual overlays.

> **Important:** Automated detection and verification are not guarantees of
> anonymization or technical-content preservation. Inspect the final PDF,
> including images, drawings, hidden data, and every page, before disclosure.
> A quarantined file is not approved for release.

## Contents

- [Features](#features)
- [How the workflows differ](#how-the-workflows-differ)
- [Architecture](#architecture)
- [Requirements and installation](#requirements-and-installation)
- [Azure OpenAI configuration](#azure-openai-configuration)
- [OCR configuration](#ocr-configuration)
- [Using the graphical workspace](#using-the-graphical-workspace)
- [Using the command line](#using-the-command-line)
- [Verification and quarantine](#verification-and-quarantine)
- [Files, privacy, and project-specific rules](#files-privacy-and-project-specific-rules)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)

## Features

- **Two document workflows:** choose specifications or drawings explicitly.
- **Local browser interface:** upload a PDF, run the chosen workflow, compare
  original and redacted pages, zoom, navigate, and download the result.
- **Manual corrections:** draw boxes or search for selectable text and redact
  matching text on the current page or throughout the processed PDF, without
  rerunning the full pipeline.
- **Specification redaction and pseudonymization:** combine rules, policy,
  optional OCR, Azure OpenAI analysis, clustering, and verification.
- **Drawing redaction:** detect text and drawing-related candidates, including
  title-block fields, stamps, logos, and potentially hidden content.
- **Review and batch options:** the CLI supports drawing candidate CSVs,
  specification human-in-the-loop (HITL) review, and top-level PDF folders.
- **Release safeguards:** verification and quarantine paths help prevent
  failed automated outputs from being treated as released documents.

## Engineering highlights

The repository is more than a wrapper around a PDF black-box tool. The
workspace coordinates two separate engines and adds safeguards around their
inputs, outputs, and review process.

- **Actual PDF redaction:** the workflows use PDF redaction operations rather
  than relying only on black rectangles drawn over text. This is intended to
  remove selected underlying content, but it does not prove that every
  sensitive item in the document was detected.
- **Separate domain pipelines:** specification documents and technical
  drawings have different detection and preservation requirements, so they
  are routed to separate engines with separate virtual environments.
- **Source-bound drawing review:** drawing candidate reports include a
  SHA-256 record of the scanned source. The wrapper checks that the source
  has not changed before applying reviewed decisions.
- **Quarantine before release:** drawing output is staged in quarantine,
  checked by the drawing engine, and subjected to an additional native-text
  preservation check before publication. Existing output files are not
  overwritten.
- **Human review where supported:** the specification engine has a persistent
  Streamlit review workflow. The shared GUI's specification path is
  autonomous; do not confuse the two interfaces.
- **Local GUI safeguards:** the browser workspace binds to localhost and
  uses a session-specific capability token for its local API requests. This
  is not user authentication or a multi-user security boundary.
- **Manual correction:** reviewers can redact selectable text or draw boxes
  over page regions after processing. These edits are real PDF redactions,
  but the full engine verification is not rerun after manual edits.

These safeguards reduce specific failure modes; they do not establish
complete anonymization, regulatory compliance, or suitability for release
without document-by-document inspection.

## How the workflows differ

| Capability | Specifications | Drawings |
| --- | --- | --- |
| Entry point | GUI or `specification` CLI command | GUI or `drawing` CLI command |
| Main analysis | Rules and Azure OpenAI-assisted analysis | Deterministic scan and redaction in the GUI and wrapper |
| Output | Policy-based removal, pseudonymization, generalization, or keep | Primarily black-filled PDF redactions |
| Review before application | Existing Streamlit HITL workflow through the CLI; GUI uses autonomous mode | Candidate CSV review through the CLI |
| Images and OCR | Visual identity review and identity-image OCR are opt-in | Raster and OCR-related detectors exist; inspect drawing configuration and results |
| Verification | Specification engine's verification and release checks | Drawing engine's checks plus the wrapper's conservative text-preservation check |

The bundled drawing project also contains LLM-assisted tools and a GPT-4o
vision runner. **The shared GUI and `drawing` wrapper do not use that runner
or LLM candidate verification.** The GUI's manual box and search edits also do
not use an LLM. See the [drawing engine documentation](engines/drawings/README.md)
and its actual CLI behavior before using its tools directly.

There is **no automatic document classifier**. Select the workflow for the
PDF being processed. A mixed specification/drawing PDF is not automatically
split or passed through both engines.

## Architecture

```text
                         +------------------------------+
                         | Local GUI / CLI entry point  |
                         | Select PDF and document type |
                         +---------------+--------------+
                                         |
                   +---------------------+---------------------+
                   |                                           |
          Specifications                                  Drawings
                   |                                           |
      Intake / optional OCR                        Scan candidates / plan
                   |                                           |
      Rules + semantic analysis                    Apply PDF redactions
                   |                                           |
      Policy + clustering + decisions              Engine verification
                   |                                           |
      Redact or pseudonymize                       Preservation check
                   |                                           |
      Verification / quarantine                    Release / quarantine
                   +---------------------+---------------------+
                                         |
                          GUI comparison and manual edits
                                         |
                            Review and download PDF
```

### Specification processing

1. Inspect and extract PDF text, coordinates, and document information.
2. Detect candidates using configured rules, learned decisions, and bounded
   semantic analysis; propagate and cluster identity variants.
3. Apply policy and preservation rules to decide whether to keep, remove,
   pseudonymize, generalize, or flag content.
4. Make autonomous decisions or prepare a persistent HITL review session.
5. Apply redactions or replacements and scrub document metadata and other
   hidden data.
6. Check outcomes, including selected-content removal, leakage, coverage,
   policy decisions, standards, and collateral text loss. Unresolved failures
   can block release or lead to quarantine.

The policy contains safeguards for technical references and generic content,
but classification and PDF geometry can still produce missed redactions or
unwanted changes. Visual identity detection is off unless explicitly enabled;
text-only mode does not certify that logos, signatures, or other image
identities have been removed.

For detailed policy, detection, repair, review, and release behavior, see the
[specification engine documentation](engines/specification/README.md).

### Drawing processing

1. Scan the source PDF for candidates using the drawing engine's detectors.
2. Write a candidate CSV. The wrapper's automatic mode uses the scanner's
   decisions and does not automatically approve rows marked `review`.
3. Resolve selected terms and apply the drawing engine's own field, graphic,
   and hidden-content planning rules.
4. Write the result to a quarantine staging location and run the drawing
   engine's verification.
5. Compare source and output native-text token counts page by page, excluding
   approved candidate terms and built-in forced terms. Publish only if the
   command and preservation check succeed and the source has not changed.

The preservation check is deliberately conservative: it can block legitimate
changes and does not verify graphics, geometry, or text embedded in raster
images. It cannot prove that every sensitive item was detected.

## Requirements and installation

### Requirements

- Windows, PowerShell, and a compatible 64-bit Python installation. Python
  3.12 or 3.13 is a practical starting point; the bundled projects do not
  declare a fully certified platform/version matrix.
- A modern browser for the local GUI.
- Enough disk space for dependencies, source PDFs, intermediate files, and
  outputs.
- An authorized Azure OpenAI resource and credentials for the specification
  engine's LLM-assisted workflow. Visual review additionally needs a compatible
  image-capable deployment.
- Tesseract and English trained data when OCR is required. OCR capability and
  requirements differ between the engines.

The wrapper itself requires Python 3.10 or later. Each engine runs in a
separate virtual environment because its PDF dependencies can differ. The GUI
uses the drawing environment's compatible PyMuPDF version for its editor;
the chosen processing engine still runs in its own environment.

### Install

Open PowerShell in the project directory and run:

```powershell
python -m venv .\engines\specification\.venv
python -m venv .\engines\drawings\.venv

.\engines\specification\.venv\Scripts\python.exe -m pip install -e .\engines\specification
.\engines\drawings\.venv\Scripts\python.exe -m pip install -e .\engines\drawings
```

Then start the graphical workspace:

```powershell
.\launch_gui.bat
```

The launcher opens a browser and keeps a terminal running. Do not close that
terminal while using the app. Detailed engine-specific setup and direct API
examples are in the [specification](engines/specification/README.md) and
[drawing](engines/drawings/README.md) guides.

## Azure OpenAI configuration

The specification client supports Azure OpenAI. Configure an authorized
endpoint, deployment, API version, and API key before using it. The client
reads `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, and
`AZURE_OPENAI_API_VERSION` from the process environment when set; otherwise,
it uses the corresponding `llm` values in
[`engines/specification/configs/settings.yaml`](engines/specification/configs/settings.yaml).
The key is read from the environment variable named by `llm.api_key_env`,
with `AZURE_OPENAI_API_KEY` as a fallback.

For example, set the resource details in the **same PowerShell session**
from which you launch the application:

```powershell
$env:AZURE_OPENAI_ENDPOINT = "https://YOUR-RESOURCE.openai.azure.com/"
$env:AZURE_OPENAI_DEPLOYMENT = "YOUR-DEPLOYMENT"
$env:AZURE_OPENAI_API_VERSION = "YOUR-SUPPORTED-API-VERSION"

$secureKey = Read-Host "Azure OpenAI API key" -AsSecureString
$keyPtr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureKey)
try {
    $env:AZURE_OPENAI_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($keyPtr)
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($keyPtr)
}

.\launch_gui.bat
```

Replace the resource placeholders with your own authorized configuration.
Never put an actual key in source code or commit it to a repository. The
environment variables above are scoped to that PowerShell process and its
children; a launcher opened separately from Explorer will not inherit them.
Check the `llm` settings and pricing before use.

**Data sharing:** specification text or excerpts may be sent to the configured
Azure service. If visual review is enabled, rendered page images are also
sent. The GUI requires acknowledgment before starting specification
processing. Azure calls may incur charges; review your deployment, data
handling, and access policies first.

## OCR configuration

For OCR, install Tesseract and English trained data using an approved
distribution. On Windows, verify the installation and, if necessary, point
PyMuPDF at the trained-data directory:

```powershell
tesseract --version
$env:TESSDATA_PREFIX = "C:\Program Files\Tesseract-OCR\tessdata"
Test-Path "$env:TESSDATA_PREFIX\eng.traineddata"
```

Use the path for your actual installation. `tesseract --version` alone does
not prove that PyMuPDF can locate the trained data.

Specification identity-image OCR is associated with opt-in visual mode and
the relevant detection setting. Text-only specification processing does not
provide equivalent image identity coverage. Drawing OCR has separate settings;
its helper may attempt to download English trained data if it cannot find it
locally. OCR is heuristic and can miss or misread content.

The GUI's **Find text** feature searches selectable PDF text; it does not run
OCR. Use manual boxes and carefully inspect image-only or scanned pages.

## Using the graphical workspace

### Start the app

Double-click `launch_gui.bat`, or run from the project directory:

```powershell
.\engines\drawings\.venv\Scripts\python.exe .\gui.py
```

The server binds to `127.0.0.1`, chooses a local port, and opens a browser
using a session-specific URL. Keep the terminal open; press `Ctrl+C` there to
stop the server. Do not share the session URL. The URL is a local access
capability, not a substitute for operating-system access controls.

### Process and compare

1. Upload a non-empty PDF of up to 100 MiB. Password-protected PDFs are not
   supported.
2. Select **Drawings** or **Specifications**. The GUI processes one uploaded
   PDF at a time.
3. For specifications, acknowledge the Azure notice. Optionally enable
   visual review if your deployment and data-sharing policy permit it.
4. Select **Start redaction** and wait for processing to complete. If it
   fails, open the processing log; failed or quarantined output is not offered
   for download.
5. Compare the original and redacted pages side by side. Use the page controls
   and zoom to review the entire document.

The GUI runs the specification engine in **autonomous** mode. Its existing
Streamlit HITL workflow is available through the specification CLI, not as a
pre-application review step inside this GUI.

### Search and redact text

1. Enter a word or phrase in **Find text**.
2. Choose **This page** or **All pages**, then search.
3. Inspect the highlighted matches and choose **Redact matching text**.
4. Confirm the operation and review the updated PDF.

Search works on the current processed PDF, not on the original. It uses
selectable PDF text, not OCR; no matches do not prove that the phrase is absent
from images or other representations.

### Draw manual boxes

1. On the **redacted** page, drag around the area to remove.
2. Add further boxes on the current page if needed.
3. Choose **Apply boxes** and confirm. Use **Clear** to discard pending boxes
   on the current page.
4. Inspect the result and download when ready.

Manual edits modify the processed copy, not the original. They use actual PDF
redaction to remove text and image pixels; vector paths touched by a box may
also be removed. This can affect nearby drawing lines or other technical
content. Each edit is saved only after checking for extractable words and text
traces remaining inside selected regions. The engine's complete verification
is **not** rerun after manual changes; the GUI displays a warning. Recheck
both privacy and technical content before sharing.

## Using the command line

Run the following examples from the project directory. Replace the sample
paths with your own. The wrapper uses the bundled local engine environments.

```powershell
python .\redaction.py --help
python .\redaction.py specification --help
python .\redaction.py drawing --help
python .\redaction.py drawing-scan --help
```

### Specifications: autonomous

```powershell
python .\redaction.py specification "C:\input\spec.pdf" -o "C:\output" --mode autonomous
```

Normal autonomous output follows the configured policy, including possible
pseudonymization. To use black boxes for sensitive findings instead:

```powershell
python .\redaction.py specification "C:\input\spec.pdf" -o "C:\output" --mode autonomous --blackout
```

To opt in to visual LLM processing:

```powershell
python .\redaction.py specification "C:\input\spec.pdf" -o "C:\output" --mode autonomous --visual-llm
```

`--blackout` changes how sensitive findings are rendered, not what is judged
sensitive, and is only accepted in autonomous mode. `--visual-llm` adds
image processing and Azure image requests.

### Specifications: human-in-the-loop

`hitl` is the specification wrapper's default mode:

```powershell
python .\redaction.py specification "C:\input\spec.pdf" -o "C:\output" --mode hitl
```

Preparation produces a pending session, **not** a released PDF. Use the exact
session path printed by the command. From the bundled specification project
directory, open the Streamlit reviewer or view a summary, then finalize:

```powershell
Set-Location .\engines\specification
.\.venv\Scripts\python.exe -m spec_redaction.cli review "PATH\TO\SESSION" --summary
.\.venv\Scripts\python.exe -m spec_redaction.cli review "PATH\TO\SESSION"
# After reviewing and saving decisions:
.\.venv\Scripts\python.exe -m spec_redaction.cli finalize "PATH\TO\SESSION"
```

Alternatively, finalize from the reviewer rather than finalizing twice.
Keep the source PDF and configuration unchanged while the session is pending.
See the [specification engine guide](engines/specification/README.md) for
review, finalization, and human-accepted quarantine release details.

### Drawings: automatic

```powershell
python .\redaction.py drawing "C:\input\drawing.pdf" -o "C:\output" --workers 2
```

The wrapper writes candidate reports under the output directory's
`candidates` folder. `--workers` controls parallel page processing for each
drawing and must be at least 1.

### Drawings: review candidates before application

```powershell
python .\redaction.py drawing-scan "C:\input\drawing.pdf" -o "C:\private-review"
```

Edit `drawing_candidates.csv` in the review directory. Set **every** row's
`DECISION` to `redact` or `keep`, then run:

```powershell
python .\redaction.py drawing "C:\input\drawing.pdf" -o "C:\output" --review-dir "C:\private-review"
```

The accompanying `drawing_candidates.source.json` binds the review to the
scanned source PDF. Do not modify the source between scanning and applying the
review. The drawing engine may independently target detected fields, graphics,
hidden content, and built-in forced terms even if a CSV row is marked `keep`;
CSV review is not the specification Streamlit review workflow.

### Process folders

The wrapper accepts a directory instead of a single PDF:

```powershell
python .\redaction.py specification "C:\input\specs" -o "C:\output\specs" --mode autonomous
python .\redaction.py drawing "C:\input\drawings" -o "C:\output\drawings"
```

It processes top-level PDF files sequentially, not recursively. Use separate
input and output directories. Files are named `<input-stem>_redacted.pdf`;
existing output files and existing drawing candidate reports are not
intentionally overwritten. A batch returns a failure exit status if any file
fails, even if other files succeed.

## Verification and quarantine

- **Specifications:** the engine applies its configured verification and
  release checks. Failed autonomous outputs may be moved to a `quarantine`
  folder beside the requested output. Diagnostics and review reports are
  normally written under the specification project's `data/reports`.
- **Drawings:** the wrapper stages output in `quarantine`, checks the engine's
  exit status and the native-text preservation result, and publishes only
  after those checks pass. The final publish uses a hard link, so the output
  filesystem must support hard links.
- **GUI manual edits:** check text and text traces in selected regions but do
  not rerun the engine's full verification. They can alter nearby vector
  content and cannot establish complete detection.

Do not treat quarantine as an alternate success folder. Investigate the
reported failure, correct the source or decisions, rerun from the original
when necessary, and inspect the resulting PDF. Specification human-accepted
release is a separate audited workflow; see the bundled specification guide.

## Files, privacy, and project-specific rules

The GUI keeps uploaded originals, processed PDFs, drawing candidate reports,
and processing logs beneath `gui_sessions/<session-id>/`. The specification
engine can also create sessions, caches, learned decisions, mappings, and
reports under its own configured paths. These files persist until you remove
them; restarting the GUI does not restore an open browser review session.

**Protect original PDFs, candidate CSVs, logs, caches, and review sessions.**
They can contain sensitive text. Pseudonym mappings can be re-identification
keys and must be kept separate from released documents. Use appropriate local
permissions and your organization's retention policies. The GUI is a local
single-workspace tool, not a multi-user authentication or access-control
system.

The bundled drawing configuration includes an `ALWAYS_REDACT` list and other
rules that may reflect particular projects. Review and adapt the configuration
for your data and policy before processing or distributing the project.
Existing learned lexicons, mappings, credentials, documents, and session
data from the source workspaces were not copied into this workspace.

The root `.gitignore` excludes common environment, cache, state, and GUI
session paths. It is not a complete privacy or secret scanner: review files
and configuration before sharing or publishing.

## Project structure

```text
.
├── README.md
├── launch_gui.bat
├── gui.py                         # Local server, PDF preview, search, manual edits
├── gui_assets/                    # Browser interface
├── redaction.py                   # Shared CLI router
├── drawing_preservation.py        # Drawing native-text preservation check
├── test_gui.py                    # GUI and manual-redaction tests
├── test_redaction.py              # Wrapper and drawing integration tests
├── engines/
│   ├── specification/
│   │   ├── configs/               # Policy, rules, and settings
│   │   ├── src/spec_redaction/    # Specification engine
│   │   ├── review_app/            # Streamlit HITL reviewer
│   │   └── README.md
│   └── drawings/
│       ├── redact_drawings/       # Drawing engine
│       ├── tests/
│       └── README.md
└── gui_sessions/                  # Generated local data; treat as sensitive
```

Each engine's `.venv` is created during installation and is not included in
the source distribution. Generated data directories appear as needed.

## Testing

Run the focused workspace tests using the drawing environment:

```powershell
.\engines\drawings\.venv\Scripts\python.exe -m unittest -v test_gui test_redaction
```

These include synthetic-PDF checks for manual text and raster redaction,
rotated pages, search scope, drawing processing, review, and quarantine
behavior. They do not certify every PDF or make a live Azure service call.
The bundled projects contain additional tests; see their READMEs for
requirements and test commands.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| Launcher reports a missing environment | Complete both installation commands; the GUI itself uses the drawing environment. |
| GUI reports an incompatible PyMuPDF version | Launch with `launch_gui.bat` or the drawing environment shown above. |
| Browser did not open | Keep the terminal running and open the local URL printed there. |
| Specification processing fails | Check the processing log, Azure credentials, endpoint, deployment, API version, and network access. Visual mode requires image-capable support. |
| Search finds no text | The page may be scanned or image-only; GUI search does not OCR. Inspect visually and use manual boxes where appropriate. |
| OCR cannot find trained data | Verify Tesseract and `TESSDATA_PREFIX`, and confirm `eng.traineddata` exists. |
| Drawing output is quarantined | Inspect the command output or GUI log. A detected leak, engine failure, or conservative preservation check can block release. |
| Output or candidate report already exists | Choose a fresh output/review directory or inspect the existing files before deciding what to do. |
| Review session is unavailable after restart | GUI session data remains on disk, but the GUI does not restore open sessions after a server restart. |

## Limitations

- Automated checks only assess known or planned targets and cannot prove that
  all private information was found.
- Technical words, standards, drawing lines, or other content can be
  inadvertently changed or removed; manual review is required.
- Specification visual review is opt-in and may send page images to Azure.
  Text-only mode can leave graphical identities untouched.
- The GUI's drawing workflow is deterministic; it does not call the bundled
  drawing LLM/vision runner. Drawing pseudonymization is not provided.
- `keep` in a drawing candidate CSV does not globally disable independent
  drawing detectors or built-in forced terms.
- Search is limited to selectable PDF text. OCR and visual detection are
  heuristic and do not guarantee coverage.
- Manual editing does not rerun complete pipeline verification.
- The shared wrapper does not classify documents, split mixed PDFs, or
  recursively process folders.
