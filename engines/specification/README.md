# Specification Redaction

A Python application for removing identifying information from construction specification PDFs while preserving technical content. It combines coordinate-aware PDF extraction, deterministic rules, bounded Azure OpenAI analysis, entity clustering, persistent decisions, true PDF redaction, and release verification.

Two processing modes are available:

- **Autonomous:** the application makes decisions and can attempt document-aware LLM repair without requesting human decisions.
- **HITL (human-in-the-loop):** the application prepares a review session; a person reviews grouped findings before finalization.

An optional autonomous-only `--redact blackout` output style replaces all sensitive content with black boxes instead of pseudonyms or generalized text.

**Privacy warning:** this application is not a guarantee of complete anonymization. Model classifications and PDF geometry can fail. Text-only redaction is the default and deliberately retains graphical/image identities. Treat quarantined outputs as unreleased, keep verification enabled, and validate suitability for your disclosure requirements. Text excerpts are sent to the configured Azure OpenAI deployment; rendered page images are also sent when `--visual_LLM on` is selected.

## Contents

- [Project Layout](#project-layout)
- [Requirements](#requirements)
- [Setup From a ZIP on Windows](#setup-from-a-zip-on-windows)
- [Azure OpenAI Configuration](#azure-openai-configuration)
- [OCR Configuration](#ocr-configuration)
- [Terminal Commands](#terminal-commands)
- [How Processing Works](#how-processing-works)
- [Configuration Reference](#configuration-reference)
- [Learned Decisions and Pseudonym Mappings](#learned-decisions-and-pseudonym-mappings)
- [Outputs, Quarantine, and Reports](#outputs-quarantine-and-reports)
- [Performance](#performance)
- [Tests and Setup Checks](#tests-and-setup-checks)
- [Troubleshooting](#troubleshooting)
- [Preparing a ZIP for Another Person](#preparing-a-zip-for-another-person)
- [macOS and Linux Setup](#macos-and-linux-setup)
- [Known Limitations](#known-limitations)

## Project Layout

```text
project-root/
  README.md
  pyproject.toml
  configs/
    policy.yaml             Entity categories and default actions
    rules.yaml              Deterministic patterns and preservation rules
    settings.yaml           Azure, detection, review, paths, and safety settings
  src/spec_redaction/
    cli.py                  Terminal commands
    pipeline.py             Processing orchestration
    ingestion/              PDF extraction, coordinates, quality, and metadata
    detection/              Rules, semantic profiles, aliases, and learned lexicon
    clustering/             Identity grouping and overlap reconciliation
    policy/                 Action selection and technical-content protection
    review/                 Review queues and persistent HITL sessions
    pseudonymize/           Persistent identity-to-pseudonym mappings
    apply/                  True PDF redaction and metadata scrubbing
    verify/                 Release, leakage, coverage, and preservation checks
    llm/                    Azure client, response hardening, caching, and costing
    models/                 Structured document, finding, cluster, and decision models
  review_app/               Streamlit review interface
  llm_costing/
    report.py               Usage-ledger reporting utility
    benchmark_visual.py     Standalone per-page visual-review cost measurement
    usage.csv               Generated token/cost ledger
  data/
    input/                  Original PDFs
    intermediate/           Learned lexicon, mappings, and caches
    output/                 Released outputs
      quarantine/           Failed generated outputs, not approved for release
    reports/                Saved diagnostic/validation reports
    sessions/               Persistent HITL review sessions
  temp/                     Temporary and diagnostic artifacts
  test_*.py                 Regression tests and integration scripts
```

Dependencies and package metadata are declared in [pyproject.toml](pyproject.toml). The package uses a `src` layout. Install it before attempting module commands; being in the project folder alone does not install `spec_redaction`.

## Requirements

- A 64-bit Python interpreter compatible with the dependencies in [pyproject.toml](pyproject.toml).
- Internet access for initial dependency installation and Azure OpenAI requests.
- An Azure OpenAI resource, a compatible deployed model, an API version supported by that deployment, and credentials/network access to the resource.
- Tesseract and English trained data when processing rasterized identity text with OCR enabled.
- A browser for the Streamlit HITL reviewer.
- Adequate disk space for original PDFs, generated outputs, caches, and sessions.

The project currently does not declare a Python support matrix or provide a dependency lock file. Python 3.12 or 3.13 is a practical starting point for a fresh installation if a newer interpreter lacks dependency wheels; this is setup guidance, not a certified compatibility claim. Run the setup checks and regression tests on the recipient's interpreter.

All Python package dependencies, including PyMuPDF, OpenAI, Streamlit, and spaCy, are installed by `pip install -e .`. Tesseract is a separate system installation. The current pipeline does not require a separate spaCy model download.

## Setup From a ZIP on Windows

Use PowerShell. Commands below assume the terminal is in the extracted project root, beside `pyproject.toml` and the `configs` folder.

### 1. Extract and Open the Project

Extract the ZIP to a local folder, then open that folder in VS Code. Use **Terminal > New Terminal**.

```powershell
Set-Location "C:\Work\spec-redaction"
Get-Location
Test-Path .\pyproject.toml
```

Replace the example folder with the actual extraction location. `Test-Path` should return `True`. Quote paths containing spaces.

### 2. Install and Select Python

Install a compatible 64-bit Python from the official Python distribution if needed. Make the Python launcher or interpreter available to your terminal.

```powershell
py --version
py -0p
```

`py -0p` lists installations with the traditional Windows launcher. On systems without that launcher, use `python --version` and `python -m venv` instead. To choose a particular installed version, use a selector such as `py -3.13`.

### 3. Create a New Virtual Environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -c "import sys; print(sys.executable)"
```

The interpreter path should point into this project's `.venv`.

**Do not reuse a `.venv` copied from another computer or project location.** Virtual environments and editable-install paths are not portable. If one was included in the ZIP, move it aside and create a fresh environment. Do not overwrite an active environment or discard a useful backup without checking it first.

If PowerShell blocks activation, activation is optional. Use the environment's executable directly:

```powershell
.\.venv\Scripts\python.exe -m pip --version
```

For subsequent commands, substitute `.\.venv\Scripts\python.exe` for `python`. Follow your organization's execution-policy requirements rather than changing machine-wide policy just to activate a virtual environment.

In VS Code, select this interpreter with **Python: Select Interpreter**.

### 4. Install Dependencies and the Package

With the environment activated:

```powershell
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .
python -m pip check
python -c "import spec_redaction; print(spec_redaction.__file__)"
python -m spec_redaction.cli --help
```

The import path should be under the extracted project's `src/spec_redaction` directory, not an old checkout. The editable installation means source changes in this folder are immediately available to Python.

The project does not currently install a standalone `spec-redaction` console command. Use `python -m spec_redaction.cli`.

### 5. Create Working Directories

```powershell
New-Item -ItemType Directory -Force -Path "data/input", "data/output", "data/intermediate", "data/reports", "data/sessions", "temp", "llm_costing" | Out-Null
```

Place approved input PDFs in `data/input`. Keep originals unchanged. For a single-file run, create the destination's parent folder before running; bulk commands create their output directory.

### 6. Configure Azure and OCR

Complete the next two sections before processing real PDFs. CLI help and offline regression tests can be run without a live Azure request, but normal pipeline initialization requires the configured API-key environment variable even when caches already exist.

## Azure OpenAI Configuration

Edit the `llm` section of [configs/settings.yaml](configs/settings.yaml) for the recipient's authorized resource:

```yaml
llm:
  provider: "azure_openai"
  deployment_name: "your-deployment-name"
  api_version: "your-supported-api-version"
  azure_endpoint: "https://your-resource.openai.azure.com/"
  api_key_env: "AZURE_OPENAI_API_KEY"
  temperature: 0.0
  max_tokens: 4000
  timeout: 60
```

The deployment name is the name configured in Azure, not necessarily the public model name. Only Azure OpenAI is supported by the current client. Do not assume the resource, deployment, preview API version, or pricing shipped in the configuration is valid for another recipient.

### Set Endpoint, Deployment, and API Version From the Terminal

The following Windows PowerShell workflow configures the resource without opening an editor. Run it from the project root with the virtual environment activated, after installing dependencies. Stop active processing/review sessions before changing configuration.

First, enter your resource details. These values are not API keys:

```powershell
$env:AZURE_OPENAI_ENDPOINT = Read-Host "Resource endpoint, for example https://your-resource.openai.azure.com/"
$env:AZURE_OPENAI_DEPLOYMENT = Read-Host "Azure deployment name"
$env:AZURE_OPENAI_API_VERSION = Read-Host "API version supported by your deployment"
```

Then run this entire block to save them in `configs/settings.yaml`:

```powershell
@'
import os
import shutil
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse
import yaml

settings_path = Path("configs/settings.yaml")
settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].strip().rstrip("/")
deployment = os.environ["AZURE_OPENAI_DEPLOYMENT"].strip()
api_version = os.environ["AZURE_OPENAI_API_VERSION"].strip()
parsed_endpoint = urlparse(endpoint)
if parsed_endpoint.scheme != "https" or not parsed_endpoint.hostname:
  raise SystemExit("Use a valid HTTPS Azure resource endpoint.")
if not deployment or not api_version:
  raise SystemExit("Deployment name and API version must not be empty.")

settings.setdefault("llm", {}).update(
  provider="azure_openai",
  azure_endpoint=endpoint,
  deployment_name=deployment,
  api_version=api_version,
  api_key_env="AZURE_OPENAI_API_KEY",
  temperature=0.0,
  max_tokens=4000,
  timeout=60,
)
updated_yaml = yaml.safe_dump(settings, sort_keys=False)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
backup_path = settings_path.with_name(f"settings.yaml.{timestamp}.bak")
shutil.copy2(settings_path, backup_path)
settings_path.write_text(updated_yaml, encoding="utf-8")
print("Updated:", settings_path)
print("Previous configuration backed up to:", backup_path)
'@ | python -
```

Adjust `temperature`, `max_tokens`, and `timeout` in the block if needed for your deployment. Other configuration values are retained, but PyYAML rewrites formatting and removes YAML comments. A timestamped backup preserves the original file, including its comments.

**Important:** `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, and `AZURE_OPENAI_API_VERSION` are inputs to this setup block, not runtime overrides read by the application. Setting them alone is insufficient: run the YAML-update block. The saved YAML settings persist after this terminal closes; the resource-detail environment variables do not need to remain set afterward.

### Set the API Key Without Putting It in Source

For a temporary PowerShell session, enter the key through a masked prompt:

```powershell
$secureApiKey = Read-Host "Azure OpenAI API key" -AsSecureString
$env:AZURE_OPENAI_API_KEY = [System.Net.NetworkCredential]::new("", $secureApiKey).Password
Remove-Variable secureApiKey
python -c "import os; print('API key configured:', bool(os.environ.get('AZURE_OPENAI_API_KEY')))"
```

This sets the key for that terminal and its child processes without putting the literal key in a command. Normal environment variables are still plaintext in process memory; this is not an encrypted credential store. Never print the key or include it in logs, screenshots, ZIPs, source files, or chat.

### Optional: Save the Key for Future Windows Terminals

For temporary access, skip this step and enter the key again in each new terminal. If your organization's policy allows a persistent user environment variable, run this after the masked-key entry above:

```powershell
if (-not $env:AZURE_OPENAI_API_KEY) { throw "Enter the API key with the masked prompt first." }
[System.Environment]::SetEnvironmentVariable("AZURE_OPENAI_API_KEY", $env:AZURE_OPENAI_API_KEY, "User")
```

This uses the already-entered key without embedding it in terminal history and does not require administrator access. Persistent user environment variables are not encrypted credential storage. Fully close and reopen VS Code/terminals for future processes to inherit the saved value; the current terminal already has the session value. Alternatively, configure the user variable in Windows' Environment Variables dialog.

The code does **not** automatically load a `.env` file. Creating one alone will not configure the client.

### Verify the Saved Configuration Without Exposing the Key

```powershell
@'
import os
from pathlib import Path
import yaml

settings = yaml.safe_load(Path("configs/settings.yaml").read_text(encoding="utf-8"))
llm = settings["llm"]
for field in ("provider", "azure_endpoint", "deployment_name", "api_version"):
  print(f"{field}: {llm[field]}")
print("API key configured:", bool(os.environ.get(llm["api_key_env"])))
'@ | python -
```

The final line should say `API key configured: True`. This checks the local settings and key presence, not Azure authentication, deployment availability, or network connectivity. Run an approved sample PDF through the pipeline to validate the complete connection and processing workflow; that can incur Azure usage charges.

### Remove Credentials When No Longer Needed

To remove only the current terminal's temporary credential:

```powershell
Remove-Item Env:AZURE_OPENAI_API_KEY -ErrorAction SilentlyContinue
```

If you also saved the optional persistent user variable, remove that separately:

```powershell
[System.Environment]::SetEnvironmentVariable("AZURE_OPENAI_API_KEY", $null, "User")
```

Removing the saved user variable does not remove copies already inherited by running processes. Close those processes and reopen terminals as needed. Neither cleanup command deletes the endpoint/deployment/API-version settings saved in YAML.

Confirm organizational approval for sending specification excerpts to the resource. Private Azure endpoints may require a VPN, firewall rules, or additional network configuration.

## OCR Configuration

With `--visual_LLM on` and `detection.ocr_identity_images: true`, the extractor uses PyMuPDF/Tesseract OCR on embedded images on every page, including later-page forms and repeated headers. Each unique image asset is OCR'd once per document run, and recognized words are mapped to every placement using the source image transform. Pages without native words receive whole-page OCR instead of fragmented per-tile/per-scanline OCR, recovering context from outlined text and composite scans. For sideways or upside-down scans, up to four right-angle orientations are compared using English-word recognition; clearly readable upright pages take the fast path. Recognized word boxes are mapped back to the original unrotated PDF coordinates, without changing the saved page orientation. Exact-target residual verification uses the same orientation-aware OCR. This is heuristic recognition, not a guarantee of correct OCR for every language or scan. Images narrower or shorter than three pixels are not individually OCR'd. Native PDF words retain their original geometry. This adds local OCR work, not an Azure request per image; OCR cost depends on the number and resolution of unique assets.

Default/off mode does not OCR embedded identities or create automatic seal-image targets. It processes searchable/native PDF text and keeps graphical content outside graphic redaction. Image-only PDFs can require visual mode or prior OCR preprocessing; text-only output does not certify removal of rasterized identities. Visible stamp/ink annotations are flattened into page content before their hidden metadata is scrubbed, preserving their appearance rather than deleting the artwork. Other metadata cleanup and text verification remain active. The graphic-detection/removal behavior below applies to opt-in visual mode.

Identified OCR targets are removed from image pixels, not merely covered with replacement text. Small dedicated organization wordmarks are removed as complete images, including accompanying symbols, when the organization text is selected and any remaining OCR tokens are only short, nonnumeric artifacts confined to a compact symbol beside the name. Ordinary unselected text, numbers, ambiguous symbol layouts, or overlapping native text prevent that expansion. Each complete logo is filled black once, including multi-line company names; no replacement text is inserted. Mixed-content images retain word-level redaction, and unrelated images are preserved. Verification independently rejects retained pixels in selected complete wordmarks, even if an overlay hides them or OCR no longer reads the name.

Graphic geometry ignores white-only background paths, including raster-strip backings in scanned forms, so they cannot expand a compact logo into a page-wide redaction. Nonwhite artwork and outlined paths remain candidates. Whole-page OCR discards short tokens only when their boxes span over half the page with an aspect ratio greater than 40, indicating a misread form rule. Exact generic form labels such as subcontractor/supplier headings and File remain protected; labels containing actual company values are not exempt. These rules also apply to sideways and upside-down scans without rotating the saved PDF.

Raw-pixel verification also inspects alpha-only PDF stencil masks directly. Empty stencil regions are not residual ink; retained stencil ink still blocks release rather than causing a null-colorspace conversion error.

Graphic verification preserves source-identical form dividers that only touch the blank border of a raster logo. This requires the original PDF, an unchanged single horizontal/vertical stroke at most 2 points thick and at least twice the logo width/height, contact confined to a 2-point edge strip, exact original image bounds, and blank original image pixels at the contact. Missing evidence, altered paths, curves, interior crossings, and nonblank borders remain blocking. The pipeline supplies the original PDF automatically; standalone verifier calls can pass `original_pdf`. This does not permit covering retained logos with black overlays or remove the final output visual-review requirement.

Professional registers also use source-backed rules: a native architect/engineer/registrant role, a person-name row, and an immediately following license/registration value on the same page corroborate the person and license targets. Established names propagate to other occurrences without relying on a model to rediscover them. Standalone roles, license field labels, and technical responsibility statements remain intact.

On explicit professional-seal/register pages, compact near-square embedded images below a same-column license record or corroborating professional role, and bounded composite seal frames, are treated as complete professional seals. This handles seals assembled from tiles, scanlines and vector paths, not only a single image. Native-text recognition works even with unreadable lettering or image OCR disabled; outlined pages need the full-page OCR context. Mentioning seals alone does not make unrelated diagrams sensitive.

With `--visual_LLM on`, a separate multimodal pass inspects **every rendered page**, including pages with no image objects, for organization logos/wordmarks, professional seals/stamps, handwritten signatures and visible digital-signature/certification graphics. It does not depend on searchable lettering or the PDF's internal graphic representation. Rendered PNG page images, including annotations, are sent to Azure. The deployment must support image input and the configured structured-output schema; a text-only deployment cannot clear this stage. The checked-in `detection.visual_identity_enabled` setting is false; the CLI and `run_pipeline(..., visual_llm=False)` default to text-only even if a custom configuration previously enabled visuals. Direct `RedactionPipeline` callers can explicitly enable the configuration setting.

Each uncached page adds a visual API request, plus up to two corrective image reviews for incomplete or unsafe results and any transport retries, on top of existing text analysis. Uncertainty must include a reason and explicit source anchor IDs or full-image normalized bounds; a prose description such as "near the footer" is not a location. Up to four additional localized crop classifications can resolve remaining source uncertainty; each verdict must be high confidence. Composite source components are inspected together, and explicit proposed bounds are not shrunk to one overlapping component. Ordinary private text still passes through text redaction; classification as text does not exempt it from privacy checks. Unlocalized, over-budget or still-uncertain candidates remain blocked. Output-audit crop clarification permits up to eight localized regions and distinguishes solid-black redaction fills from retained artwork. Image tokens and all correction/clarification calls are included in the shared usage ledger. Exact rendered-page results are cached under the intermediate directory's `visual_identity` subdirectory with prompt/schema/source-geometry/deployment keys; changing a page or review configuration invalidates that cache entry without deleting historical caches. HITL finalization rechecks source pages and can reuse the same cache, including when opening an older session.

After physical verification passes, a second image review inspects every rendered output page for missed or partly visible identity graphics. Solid-black fills are not identity findings. Each uncached output page adds another metered image request; clean output reviews can be cached. Remaining artwork or an incomplete output review blocks release and supplies affected-page feedback for bounded source-based repair. This is additional model coverage, not a guarantee of universal recall.

A failed page review does not stop review of the remaining selected pages. Confirmed residual findings are retained alongside review failures, so an incomplete review on one page does not hide graphics found on other pages from the same bounded repair attempt. Both types of issue continue to block release until verification passes.

Source-ID-based output findings receive focused crop classification before they block release: ordinary text, generated pseudonyms and uniform black redaction fills are not residual identity artwork. The redaction-fill verdict exists only for output review and cannot clear an original source candidate. Raw-pixel/vector/annotation removal checks run first and cannot be waived by this visual classification. Output crop reviews permit up to eight localized candidate classifications per page and are metered like source clarifications. Source uncertainty/repair crop reviews retain their four-candidate limit.

Focused classifications render a fresh crop from the original PDF at up to 8x resolution (maximum 1600 pixels per side), rather than enlarging the downsampled page image. Text-only digital signing/certificate blocks are graphical identities too: signer names, distinguished-name attributes, email addresses and certification timestamps must be removed together, not pseudonymized piecemeal. Nearby confirmed-seal context helps identify detached signing blocks. A model pass still requires visual inspection when validating a new document style; it is not proof of complete recall.

On confirmed seal pages, a possible firm printed immediately above its professional role (for example, a named practice above `Structural Engineer`) is sent to the existing LLM verification path. The role itself and generic trade labels are not included. Independent required-graphic checks use the complete effective removal plan, including text forced to black REMOVE where it overlaps artwork, so an intended black fill is not mistaken for retained source vectors. This does not exempt hidden original pixels, paths or annotations.

Source candidates include OpenCV connected components from the rendered page, so signatures spanning raster tiles are not restricted to PDF asset boundaries. Adjacent equal-sized tile bounds are excluded as whole-graphic candidates. The LLM selects one or more exact component IDs for a composite; corrective reviews must use source components rather than guessed rectangles. Component grouping supplies geometry only and does not classify technical content as sensitive.

Candidates include bounded extracted-text context to distinguish ordinary headers and technical lists from graphical branding. A corrective review may discard a false-positive graphic proposal for plain text; the separate text-redaction pipeline still handles private names there. Source-confirmed seals remain required independently. Initial unsafe/uncertain page reviews receive the same labeled close-up evidence as later repairs; broad regions are split into overlapping zoomed quadrants instead of merely resending another full-page image.

A confirmed raster seal can already share a tiny boundary with adjacent font-metric boxes in the original PDF. Only a rectangle matching both the independently confirmed seal and the original raster asset can retain that existing edge contact: at most 0.25 PDF points and less than 3% of the word box. Larger collisions, shifted proposals and other graphic types still require correction. No source pixels are trimmed and no redaction rectangle is enlarged to clear this check; downstream word-preservation and physical-removal verification still apply.

Selected complete graphics are truly removed and filled black in both normal and blackout modes, never covered by a pseudonym. Removal includes image pixels, fully enclosed vector paths and intersecting annotations/widgets. Original page rotation is restored after redaction. Required graphic regions are retained independently of mutable cluster decisions: verification rejects surviving pixels, paths, annotations/widgets or incomplete black fills even if a later decision keeps or drops a detected target. A black overlay alone is insufficient. Cross-boundary vector paths are preserved to avoid deleting unrelated technical content, but their presence in a required graphic region blocks automated release.

Selected complete logos, stamps, seals and signatures use solid black rectangles even when their decision says `pseudonymize` or `generalize`; ordinary text entities outside those graphics still follow their selected actions. Contained text is removed by the enclosing graphic redaction without inserting a replacement. The visual review requests separate tight boxes for detached graphics rather than bridging blank space. The LLM can select exact source image, vector, annotation or confirmed composite-seal bounds by ID instead of estimating coordinates. Vector candidates include their actual stroke extent. Accepted bounds receive no extra rectangle expansion and are filled without an outside border. Boxes clipping native source words or disagreeing with confirmed seal bounds trigger corrective review; noisy OCR alone does not override an exactly selected source graphic. Graphic removal runs before text redactions so unrelated crossing paths do not prevent removal of a contained seal. Accuracy of identity classification and unanchored bounds still depends on the review result.

Incomplete/uncertain visual responses, invalid coordinates and unsafe bounds first receive bounded automatic correction using the original image, source geometry and validation feedback. Unresolved results, rendering failures or API failures still block completion instead of silently falling back to text-only redaction. Raw inline-image bytes are decoded for verification, rather than automatically quarantining every remaining inline image or accepting an overlay. Default/off mode explicitly selects a narrower text-only scope; it is not equivalent to a successful graphic privacy review.

On Windows, install Tesseract with English trained data using an approved distribution. Verify the executable if installed on `PATH`:

```powershell
tesseract --version
```

If PyMuPDF cannot locate trained data, set its location for the terminal, using the actual installation path:

```powershell
$env:TESSDATA_PREFIX = "C:\Program Files\Tesseract-OCR\tessdata"
Test-Path "$env:TESSDATA_PREFIX\eng.traineddata"
```

The trained-data file must exist. `tesseract --version` alone does not prove PyMuPDF can locate it.

**Neither OCR nor visual review guarantees universal recall.** A model can confidently overlook an unfamiliar or faint graphic; physical verification proves removal only for detected targets. Human disclosure review remains necessary for sensitive releases. Do not disable identity OCR to work around a missing installation when identifying text exists only in images. Existing outputs are not repaired retroactively: rerun the original PDF to a new output path and inspect its verification results. PyMuPDF 1.24.2 or newer is required for vector clustering and removal; install the declared dependencies with `pip install -e .` when updating an older environment.

## Terminal Commands

Run commands from the project root with the correct environment activated. All PDF/session names below are examples: replace them with actual paths. Paths with spaces must be quoted.

### Help and PDF Inspection

```powershell
python -m spec_redaction.cli --help
python -m spec_redaction.cli redact --help
python -m spec_redaction.cli batch --help
python -m spec_redaction.cli review --help
python -m spec_redaction.cli finalize --help
python -m spec_redaction.cli info "data/input/Project Specifications.pdf"
python -m spec_redaction.cli configs
```

`info` reports page/text counts, metadata, annotations/bookmarks, and PDF quality warnings. It does not redact the file or perform the pipeline's identity OCR. `configs` previews the first 20 lines of each default configuration file; it is not a complete configuration dump or an Azure connectivity test.

### Autonomous: Normal Policy-Based Output

```powershell
python -m spec_redaction.cli redact "data/input/Project Specifications.pdf" "data/output/Project Specifications_redacted.pdf" --mode autonomous
```

Sensitivity and actions come from the rules, learned decisions, policy, and LLM analysis. Depending on the action, content is removed, pseudonymized, generalized, or kept.

Visual LLM processing is **off by default**. Adding `--visual_LLM off` gives the same text-only behavior. Native text can still be redacted even when printed within a graphical layout; the switch does not whitelist sensitive searchable words merely because they look like branding.

### Optional Text and Graphic Redaction

```powershell
python -m spec_redaction.cli redact "data/input/Project Specifications.pdf" "data/output/Project Specifications_visual_redacted.pdf" --mode autonomous --visual_LLM on
```

`--visual-llm` is an alias for `--visual_LLM`; values are `on` or `off`. On mode enables graphic/image identity targeting, complete logo/stamp/signature removal, source-page review, bounded graphic recovery, and final-output visual review. It adds metered image requests alongside text analysis. The option also works with directory input, `batch`, parallel workers, `--redact blackout`, and HITL preparation. Newly prepared HITL sessions save the selected mode and retain it during later finalization, without requiring the option again. Existing sessions with graphic targets retain their earlier graphic-review requirements.

### Autonomous: Black Boxes Instead of Replacements

```powershell
python -m spec_redaction.cli redact "data/input/Project Specifications.pdf" "data/output/Project Specifications_blackout.pdf" --mode autonomous --redact blackout
```

`--redact blackout` overrides **how sensitive content is rendered**:

- `remove`, `pseudonymize`, and `generalize` are applied as true black-filled PDF redactions.
- `keep` content remains unchanged. The option does not turn all document text into sensitive text.
- The original text is removed from the PDF content stream; this is not a cosmetic overlay that leaves searchable text underneath.
- No new pseudonym mapping entries or counters are generated. Existing mapping data is not deleted or reset.
- Semantic learning retains the underlying decision, so a blackout run does not teach future normal runs to replace all pseudonymization with removal.
- Autonomous repair also honors blackout. Verification and metadata scrubbing remain active.

Omitting this option preserves normal behavior. The option is rejected in HITL mode, including when `--mode` is omitted because the CLI defaults to HITL.

### Bulk/Folder Processing

```powershell
python -m spec_redaction.cli batch "data/input" "data/output" --mode autonomous --workers 4
python -m spec_redaction.cli batch "data/input" "data/output" --mode autonomous --workers 4 --redact blackout
```

The `redact` command also accepts a directory and forwards to bulk processing:

```powershell
python -m spec_redaction.cli redact "data/input" "data/output" --mode autonomous --workers 4
```

Bulk processing includes only top-level PDF files, case-insensitively, and sorts them by path. It does not recursively process nested folders. Names use the input stem plus `_redacted.pdf`, including for blackout runs. Use a dedicated output directory if different styles must be kept separately.

The default worker count is 1. `--workers` accepts 1 through 61 and limits concurrently processed **PDFs**, not pages within one PDF. A single-PDF call still uses one PDF worker. Start with 2-4 workers and increase only while monitoring memory, disk activity, and Azure rate limits.

A failed bulk file does not automatically stop the other files. The batch exits with failure if any file fails, even if some outputs were successfully released. Logs identify individual files.

### HITL: Prepare, Review, Finalize

Prepare a review session:

```powershell
python -m spec_redaction.cli redact "data/input/Project Specifications.pdf" "data/output/Project Specifications_reviewed.pdf" --mode hitl
```

`hitl` is also the default mode. Preparation detects/clusters findings and saves auto-tier decisions, but a pending session is **not** a released PDF. The command prints the session path.

Use that exact path in the following examples:

```powershell
python -m spec_redaction.cli review "data/sessions/Project Specifications_YYYYMMDD_HHMMSS" --summary
python -m spec_redaction.cli review "data/sessions/Project Specifications_YYYYMMDD_HHMMSS"
```

The second command starts the Streamlit reviewer using the same Python environment. Open the local URL shown in the terminal, normally `http://localhost:8501`. Leave the terminal running while reviewing; stop the server with `Ctrl+C` when finished.

Review required findings, quick checks, and auto-approved items that need overrides. The UI groups repeated findings, so UI group counts can differ from raw cluster counts in `--summary`. Save decisions, then use **Finalize redaction** in the UI or stop the reviewer and finalize from the terminal:

```powershell
python -m spec_redaction.cli finalize "data/sessions/Project Specifications_YYYYMMDD_HHMMSS"
python -m spec_redaction.cli finalize "data/sessions/Project Specifications_YYYYMMDD_HHMMSS" --output-pdf "data/output/Custom Reviewed Name.pdf"
```

Use one finalization route rather than blindly finalizing twice. Keep the source PDF and the matching configuration unchanged while a session is pending. Session validation can reject stale inputs or changed configuration.

Bulk HITL prepares a separate session for each PDF:

```powershell
python -m spec_redaction.cli batch "data/input" "data/output" --mode hitl --workers 2
```

Review/finalize each session individually. `--redact blackout` does not apply to these sessions.

### Additional Run Options

| Option | Purpose |
| --- | --- |
| `--config-dir "configs"` | Choose the configuration directory for redact, batch, review, or finalize. Use matching configurations throughout a HITL session. |
| `--verbose` | Enable additional logging for redact, batch, or finalize. Logs can contain sensitive text. |
| `--no-cache` | Disable profile and LLM response caches for redact/batch. This can increase latency and API cost; it does not erase existing cache files or learned decisions. |
| `--workers N` | Concurrent PDF limit for folder/batch processing. |
| `--redact blackout` | Autonomous-only black-box output override. |

### Usage and Cost Reporting

```powershell
python llm_costing/report.py
python llm_costing/report.py --csv "llm_costing/usage.csv"
```

The ledger records every started pipeline operation, including zero-API/cache-only runs, failures, quarantines, HITL preparation, and each finalization attempt. A stable `run_id` identifies one operation: its CSV row is saved at entry, checkpointed before each client API request and after each usage response, and updated at exit. Failed parsing/retried model responses still count toward usage. Preparation and finalization have separate records; downloading a reviewed PDF does not add the same tokens again. The legacy `defer_cost_recording` finalization argument is retained for compatibility but no longer postpones accounting until download.

New rows include `status` (`in_progress`, `completed`, `failed`, `quarantined`, `interrupted`, or `pending_review`), `updated_at_utc`, client `api_attempts`, `unreported_api_calls`, and an error summary. `api_calls` counts received API responses. Ctrl+C normally writes an `interrupted` final checkpoint. Forced process termination, closing the terminal, or a crash can prevent cleanup; such a row stays `in_progress`, meaning running **or** stopped without cleanup, not a confirmed active process. Atomic writes and process/file locks protect the last saved row and concurrent workers; the companion CSV `.lock` file is expected and is not another cost record. Existing CSV rows and columns are retained when the schema is extended.

Configure pricing for the actual Azure deployment/region; shipped rates are estimates, not a billing guarantee. If a request times out, is interrupted, or otherwise produces no usage response, `usage_complete` is false and its exact token charge is unknown locally. The report displays known token-cost subtotals with `>=` and warns about missing usage; it never assumes unknown charges are zero. Missing pricing leaves costs unavailable. Reconcile these cases with Azure billing/usage records, particularly for requests in flight during a hard stop. Local tracking also cannot guarantee persistence if the ledger is unwritable or the disk fails; failures are logged and returned as `cost_tracking_error`.

These changes do not reconstruct historically missing runs. Recovering those requires independently available usage responses, trustworthy token-bearing logs, or Azure-side records; terminal messages without token usage cannot establish an exact cost. Existing historical entries are not relabeled or assigned invented costs. There must be an existing ledger before the report command can summarize it.

### Visual Review Cost Benchmark

Measure logo/stamp/signature detection separately from the redaction pipeline. The utility uses the existing visual detector, Azure client, correction logic, and configured token prices. It does not redact PDFs, run text-identity LLM detection, or update the production usage ledger, mappings, or learned lexicon.

```powershell
# Preview selected pages without sending anything to Azure or writing reports.
python llm_costing/benchmark_visual.py --input "data/input/example.pdf" --max-pages 5

# Make billable calls for the sample and save the CSV measurements.
python llm_costing/benchmark_visual.py --input "data/input/example.pdf" --max-pages 5 --execute

# Test every PDF directly inside a folder, up to five sampled pages per PDF.
python llm_costing/benchmark_visual.py --input "data/input" --max-pages 5 --execute
```

Multiple PDF paths can follow `--input`. Sampling is evenly spaced, including first/last pages when at least two are selected. The default limit is five pages per PDF; use `--all-pages` instead of `--max-pages` for a complete measurement. Local extraction/OCR may process the whole input to preserve the production detector's context, but only selected pages are sent to the visual LLM. No key is required for preview; execution reads the same API-key environment variable as the pipeline.

Each execution creates a new timestamped directory under `paths.reports_dir/visual_costing`, normally `data/reports/visual_costing`. `--output-dir` chooses a different new directory; existing directories are rejected. The UTF-8 CSVs are:

- `pages.csv`: page number, native-word/image/vector/annotation counts, graphic-region count, API attempts/responses, input/output/cached tokens, configured prices, estimated cost, elapsed time, review status, and errors.
- `summary.csv`: per-PDF known total, mean fresh-page cost, and full-document one-pass/two-pass projections. The two-pass figure is the sample mean multiplied by PDF page count and two; it is not an actual output-audit measurement or a full redaction bill. Output complexity, retries, and repairs can change actual costs.

Application response caching is disabled by default so an old review cannot masquerade as a free fresh measurement. `--use-cache` enables a separate benchmark cache, never the production visual cache. Cache hits, failed reviews, and incomplete-usage pages do not enter the fresh-page mean; if no eligible pages exist, projections stay blank. Azure-reported cached-input tokens still receive the configured provider discount.

Page usage is checkpointed before requests and after responses; Ctrl+C retains partial CSVs. A forced stop can leave `in_progress` rows. If `usage_complete` is false, reported costs are only known subtotals, including possible unknown charges; missing pricing leaves costs blank. Report filenames, error details, and optional cached responses can be sensitive. A completed benchmark is not a redaction or a release approval.

## How Processing Works

The main orchestration is in [src/spec_redaction/pipeline.py](src/spec_redaction/pipeline.py).

```text
Preflight -> Extract words/geometry -> Detect identities and candidates
          -> Apply policy/preservation -> Cluster/reconcile overlaps
          -> Autonomous decisions OR persistent HITL review
          -> True redaction and hidden-data scrubbing
          -> Verification -> Released output OR blocked/quarantined output
```

1. **Preflight and ingestion:** inspect PDF quality; extract words, source coordinates, page zones, metadata, and optional identity-image OCR.
2. **Detection:** combine deterministic rules and active learned lexicon matches. Rule-first full-document profiling is cache-only. Bounded semantic identity analysis samples the first three pages and deduplicated repeated headers/footers from later pages, with a configured character budget. It does not send every later-page body to a fresh full-document profiling call.
3. **Propagation and candidate review:** propagate aliases through source occurrences, collect uncovered candidates before review, and ask the LLM to adjudicate ambiguous candidates, machine-derived organization/supplier targets, and short common-language targets regardless of a wrong initial person/project/other sensitive category. Cached profiles, machine-learned redactions, and high candidate scores do not prove that generic specification wording is sensitive. Source validation, response schemas, retries, and caches help harden model responses.
4. **Policy and preservation:** decide actions while protecting complete standards/code citations and ranges, drawing/detail/figure references, drawing-index identifiers, ordinary structural headings, context-supported generic technical words, role labels, technical percentages, and index-body dates. Cover/project-information and header/footer dates can remain identifying.
5. **Clustering and overlap handling:** group identities/variants and reconcile overlapping word targets using protective action ordering.
6. **Decision mode:** autonomous mode uses machine decisions and document-aware review for unresolved policy FLAG recommendations; conservative configured fallbacks still exist. HITL prepares a persistent session instead of silently treating preparation as final release.
7. **Application:** remove source text or insert approved replacement text; scrub metadata, annotations, bookmarks, and embedded data. Blackout changes the effective redacting action, not the sensitivity definition.
8. **Verification:** check source-value leakage, selected-word removal, action fidelity, supplier scope, metadata, standards, collateral loss, complete coverage, and unresolved FLAGs. Supplier verification honors high-confidence, policy-compatible semantic KEEP decisions only at their approved word locations, not as a global name allowlist.

### Standard References

Technical references are protected deterministically before policy/clustering and pseudonym allocation, even if a rule, cached profile, or learned decision misclassifies their numbers. Supported forms include ASTM/ISTM, ANSI, NFPA, CBC/IBC and other code citations; complete ranges/lists such as `CBC Figures 11B-502.2 through 11B-502.3.3`; drawing/detail/table references; and identifiers inside drawing/sheet index blocks. A similar-looking bare project identifier outside an index is not automatically exempted.

The same context-aware matcher checks reference preservation during verification. This applies to normal and blackout output. Existing PDFs are not repaired in place; regenerate from the original input. The regression suite checks the actual page-450 CBC example using a temporary page copy when that optional source PDF is available.

### Semantic Review Before Redaction

In rule-first mode, machine-derived company/supplier classifications are semantically reviewed before pseudonym allocation. This includes cached profile aliases, active machine-learned targets, high-scoring rule candidates, and the uncovered-candidate sweep. Human-confirmed learned entries retain their existing priority.

The LLM must distinguish actual identities and branded products from ordinary requirements, role placeholders, headings, qualifications, submittals, warranties, units, and component descriptions. For example, `Installer Qualifications`, `Manufacturer's Warranty`, `Geotechnical Investigation`, and `Basis-of-Design Product` are not company names merely because an earlier model assigned an organization ID or they appeared in uppercase. Blank form labels `RFI Number` and `Email address` / `E-Mail Address:` are protected at their exact word locations, including partial or overly broad detections; actual identifiers, addresses, or names entered after them remain subject to policy. Actual firm names and trademarks remain sensitive under `all_named`.

Before clustering or pseudonym allocation, a local technical-word guard combines cached English word-frequency and word-form evidence with source role, requirements, equipment/system, and division-reference context outside the candidate itself. Adjacent-letter transpositions can identify common source typos without rewriting PDF text. This protects ordinary terms such as technical disciplines and coordination/installation requirements even when overlapping machine findings say REMOVE or select a wrong sensitive type. It is not a per-document keyword list or a global English-word allowlist: protection is limited to matching native body-word locations, excludes naming/contact cues, larger potentially named phrases, OCR wordmarks, margins, and explicit human learned decisions, and clears obsolete identity IDs by emitting safe word-backed findings.

Ambiguous short common-word candidates are semantically reviewed across sensitive categories, including person and project classes, rather than bypassing review because they were not typed as companies. A common-word firm such as `General Electric`, a named supplier/product, or an actual project value must still redact when source context identifies it. Word frequency and old mapping presence are evidence for review, not proof of either sensitivity or safety. This reduces recurring keyword errors but does not guarantee perfect classification of arbitrary names or unreadable text.

Candidates are deduplicated by type/text across occurrences, reviewed in batches of ten with bounded front-matter/local context, and cached. Newly reviewed candidates can require additional API calls; the local technical-word guard itself makes none. Unchanged reruns reuse cached decisions. The gate does not require clearing existing profile caches or mappings. `detection.semantic_identity_enabled` controls cover identity discovery, not this candidate-review gate.

A KEEP decision needs high confidence, action `keep`, and a configured policy-KEEP category. Low-confidence, missing, or policy-conflicting responses are not treated as safe. Approved KEEP findings retain their exact word locations through clustering and verification; an independent sensitive target or the same text at another unapproved location is still checked.

This changes future processing in both normal and blackout styles. It does not repair previously generated PDFs in place: regenerate them from the original inputs and inspect the new verification outcome. Regression tests exercise the supplied generic-phrase examples with real temporary PDFs and mocked LLM decisions; they do not certify every future live-model classification.

### Autonomous Repair

Before quarantining failed autonomous application/verification results, the pipeline can request source-backed semantic repair. The LLM sees bounded document identity/front-matter information, local candidate context, and structured failure diagnostics.

Graphic verification failures instead trigger focused image review of the affected original pages, including previous proposals and failure feedback, without reusing the failed visual cache result. Corrected machine graphic proposals replace their stale coordinates, while independently source-confirmed targets and human-confirmed decisions remain protected. The PDF is rebuilt from the original and all release checks run again; graphics no longer fall through to a text-only "No source-backed semantic repair candidates" result.

Corrective requests include the unmodified full page plus a higher-resolution close-up labeled with source-region IDs. The full page remains the coordinate reference; review labels exist only in an in-memory evidence image, not in the source or delivered PDF. Both images use the shared metered client and are sent to the configured Azure deployment.

After physical graphic failures, non-confirmed repair proposals additionally require high-confidence classification of their original source crops, with at most four candidate classifications per reviewed page. This can remove ordinary-text false positives instead of repeatedly applying confidently wrong whole-page proposals. Independently confirmed seals remain mandatory, and an uncertain or over-budget crop review still cannot authorize release. These classification requests are also usage-accounted.

Graphic clusters have stable spatial IDs and are not fuzzy-merged by synthetic placeholder wording. Repair of an older mixed cluster retains unaffected source spans, pages and decisions rather than discarding the whole cluster. Sensitive text intersecting a graphic blackout cannot reinsert pseudonyms into it; required source removal and page-local planned-fill verification still apply.

Repairs regenerate the PDF from the **original input**, relocate implicated canonical/alias occurrences, and rerun physical verification. This can correct generic text misclassified as sensitive and sensitive occurrences missed by the original plan. Human-confirmed overrides are protected.

`safety.autonomous_repair_max_attempts` defaults to 2. The repair loop clamps its configured attempt count to 0-3; 0 disables that loop. Candidate/context budgets are bounded. KEEP requires high confidence and a compatible KEEP-policy classification. Incomplete, uncertain, or policy-conflicting model responses cannot waive verification.

Confident corrections are applied independently; one uncertain candidate no longer discards usable corrections for its neighbors. Unresolved candidates retain their existing decisions. Uncertain reviews consume the remaining bounded attempts with attempt-specific context, and every regenerated PDF is physically verified. PDF writing and metadata scrubbing avoid page-content cleaning that can discard native warranty/form text; hidden-data cleanup and garbage collection remain enabled.

There is still a PDF-engine limitation on some source pages: applying a real redaction can itself discard unrelated native words, even with page cleaning disabled. The optional ACLS warranty-page regression reproduces this on page 73 and confirms that collateral verification detects it. Writing or scrubbing that page without targets now preserves all its original words. An LLM verdict cannot restore lost PDF content or waive the automated collateral-loss check.

Autonomous does not mean every decision comes solely from an unrestricted LLM, and repair does not guarantee every PDF will pass. Application and verification repair paths have their own bounded attempts. If remaining failures cannot be safely resolved, release is still blocked.

## Configuration Reference

| File | What It Controls |
| --- | --- |
| [configs/settings.yaml](configs/settings.yaml) | Azure connection, detection thresholds, bounded identity analysis, OCR, supplier scope, labels, review settings, paths, pricing, and autonomous repair/fallback actions. |
| [configs/policy.yaml](configs/policy.yaml) | Default action for each entity category: `remove`, `pseudonymize`, `generalize`, `keep`, or `flag`. |
| [configs/rules.yaml](configs/rules.yaml) | Exact patterns, labeled-value detection, and deterministic technical/safe-content handling. |

Every policy category configured as FLAG must have a concrete autonomous fallback in `safety.autonomous_actions`. Startup validation rejects missing or invalid fallbacks. FLAG is an unresolved classification state, not a PDF rendering style.

`redaction_scope.named_suppliers` supports `all_named` and `basis_only`. The latter is a narrower disclosure policy, not a performance switch. Do not weaken supplier scope, OCR, or release checks simply to force a problematic file to succeed.

Some settings describe intended behavior but are not fully wired into execution. In particular, use the CLI `--workers` flag for parallel PDFs; changing YAML `performance.max_workers` or document `batch_size` does not add page-level parallelism or change the candidate-review batches of ten. The current release-verification call is not bypassed by changing `apply.verify_after_redaction` alone.

All relative configuration paths are resolved against the process working directory. Keep running from the project root, or supply appropriate absolute paths in a separate configuration set.

## Learned Decisions and Pseudonym Mappings

### Learned Lexicon

The learned lexicon is a JSONL file: one JSON object per line. It records text, aliases, normalized keys, entity type, action, source, support, and scope. It is decision memory, not fine-tuning of the deployed model.

- A human-confirmed entry is active immediately within its scope.
- Machine decisions generally need the configured cross-document support threshold, currently 2, before activation.
- A contradictory LLM update cannot overwrite a human correction for the same entry key.
- Document scope uses the extracted document-text hash. Project scope requires `detection.learned_lexicon_project_id`. Global scope applies across matching runs.
- New scope-setting choices do not migrate old entries automatically.

In rule-first mode, completed high-confidence text decisions are checkpointed after each LLM candidate batch, after detection and review, and before application or repair. Failed, quarantined, and interrupted runs retain the decisions saved up to their last completed checkpoint. A force-stopped process also retains earlier checkpoints; an unfinished response is not learned. Uncertain decisions and graphic targets are not learned as text entries. These checkpoints do not approve or release the output PDF; all verification gates still apply.

New machine checkpoint rows can include `learning_run_id`. A run may correct its own provisional action while the entry has only that document's support, but cannot overwrite human corrections, another run's entries, or decisions supported by multiple documents. Repeated checkpoints and reruns of the same input ID do not add duplicate rows or increase support.

For false positives, prefer an explicit human KEEP override in the reviewer rather than deleting entries. Saved, concrete HITL decisions are learned when finalization starts, even if other decisions are missing or application or verification later fails. Merely saving a review session without invoking finalization does not update the learned lexicon.

For necessary manual maintenance, stop active runs, back up the file, and update the existing matching row. Preserve its identity, type, aliases, and scope fields; avoid conflicting duplicate rows. Changing `action` to `keep` and `source` to `human` can record a confirmed correction, but independent findings, other types, or other scopes may still need correction. Never make a global KEEP rule for context-dependent sensitive text without reviewing the consequences.

### Pseudonym Mapping

The mapping JSON stores `forward_map`, `reverse_map`, and per-label `counter` values. Keys are either `entity:<identity_id>` or `<entity_type>:<normalized_text>`. It is replacement memory, not the sensitivity policy.

An `entity:` key means the mapping uses a stable identity ID; it does not mean the LLM selected a generic entity class. A generated `ENTITY_...` alias is the fallback when the chosen category has no configured pseudonym label. Earlier settings omitted labels for suppliers, subcontractors, named products, and some person categories, so correctly detected identities could still receive that fallback.

Current labels for newly allocated mappings are:

| Prefix | Identity Categories |
| --- | --- |
| `ORG` | Owner/client, design and engineering firms, consultants, contractors, commissioning firms, named subcontractors, suppliers, manufacturers, and company brands. |
| `PERSON` | Role-specific individuals, registrants, person-name/role combinations, and header/footer person names when their effective action is pseudonymization. |
| `PROJ` | Project names/numbers, building names, and header/footer project identities when pseudonymized. |
| `CONTRACT` | Source-labeled contract, agreement, bid, tender, or RFP identifiers. |
| `PRODUCT` | Specific branded products/product lines (`basis_of_design`) and source-confirmed products resembling person names (`person_product_names`). |

These are output prefixes, not valid LLM `entity_type` values. The model uses the configured specific categories. Counts follow the source document, not a desired balance between labels. Removed or generalized values do not automatically get pseudonyms, so many sensitive people, contacts, and locations will not appear in the mapping.

Candidate review, cover/full-document profiling, and section extraction share source-grounded classification rules. Candidate review receives a compact catalog of all policy categories, not only its initially proposed types. A company in a basis-of-design list remains a supplier/company; its separately named product uses the product category. Generic headings, standards, ordinary materials, and technical part identifiers remain safe. Invented candidate types are flagged as unresolved, and cross-class corrections clear incompatible old IDs so a project, person, contract, or product cannot inherit an organization's cached canonical text.

The changed prompts/schemas select new cache namespaces; existing cache files are preserved. A subsequent run can require fresh Azure calls. These rules improve and constrain classification but do not guarantee that every live-model decision is correct; verification remains required.

When another PDF resolves to the same key, its existing label is reused. A new key gets a new label. Equivalent text normalization or validated aliases can establish shared identity; the mapper alone does not semantically recognize every spelling variation. Shared locks and atomic writes coordinate bulk-worker updates.

Existing `ENTITY_...` aliases and counters are intentionally retained, including when a new label would now be more descriptive. Relabeling them automatically would change the meaning of earlier released PDFs. Do not clear the shared mapping just to change category totals. For an independent dataset that must start with new labels, use a separate configuration and intermediate directory rather than replacing the historical mapping.

**Current scope limitation:** `pseudonymization.consistency_scope` is stored, but the mapping keys do not include a PDF filename or project namespace. All runs using the same `paths.intermediate_dir` currently share one mapping file, even if the setting says `project`. Use a separate intermediate path/configuration when datasets must remain separate, recognizing that this separates caches too. True key-level scope partitioning would require a code change.

Mappings are persisted when allocated/registered, before final verification, so a failed/quarantined run can leave entries. Do not reset counters or delete historical mappings to fix a semantic false positive. Blackout runs load existing state if present but add no pseudonym mappings and leave counters unchanged.

An old mapping entry is historical replacement data, not proof that its source text is sensitive. Semantic review can keep that text in a new output while leaving the old mapping untouched, preserving the meaning of labels already used in earlier outputs.

The project currently uses JSON/JSONL, not SQLite. Both mappings and learned decisions can contain original sensitive information. Restrict access and do not distribute them with released PDFs.

## Outputs, Quarantine, and Reports

Automatic reports are grouped by type beneath `paths.reports_dir`, normally `data/reports`:

```text
data/reports/
  candidates/          Candidate audit CSVs
  mappings/            Per-PDF pseudonym mapping CSVs
  quarantine_reviews/  Automatic quarantine review JSONs
  runs/                Early-failure diagnostics and optional full-run JSON summaries
```

Folders are created as needed. Existing reports are not moved or renamed, and an explicitly supplied `--report` path is still honored.

Automatic release requires successful verification. Autonomous generated outputs that fail application or verification can be moved to a `quarantine` folder beside the requested output path. Existing quarantined files are preserved using distinct names when necessary. Explicit human acceptance is a separate, audited release route described below; it does not change the machine verification result.

Common reasons include residual supplier/project/person text, incomplete target coverage, unsafe geometry, unintended technical-text loss, standards removal, metadata leakage, and unresolved decisions. Passing word-plan coverage alone does not prove every sensitive occurrence was detected.

Quarantine is a safety boundary, not an alternate successful output directory. Do not manually move a quarantined PDF into the release folder and assume the issues are resolved. Correct semantic decisions or physical redaction defects, rerun from the original, and confirm successful verification. HITL finalization also blocks release on verification failure, though its session/failure handling differs from autonomous processing.

The CLI prints/logs outcomes and writes the usage ledger. New autonomous quarantines also produce an unapproved, file-bound JSON report in the `quarantine_reviews` subfolder of `paths.reports_dir`, normally `data/reports/quarantine_reviews`; its path is logged and returned as `release_report_path`. Reports include application, verification, and repair diagnostics, not the complete extracted document. Other commands do not necessarily produce a diagnostic JSON. Existing reports in a copied workspace may belong to older or different quarantined PDFs.

When `process_document` fails before PDF application begins, it instead writes `runs/<input_stem>_failure_<run_id>.json` and logs/returns `failure_report_path`, `failed_stage`, and `outcome=failed_before_output_creation`. The report records failed visual pages, their last unresolved locations/proposals, whole-page review and crop-request counts, usage, and links to the candidate/mapping CSVs. Interruptions that reach finalization use `interrupted_before_output_creation`; a force-killed process cannot finalize this report. Failure to save diagnostics is returned as `failure_report_error` without masking the original failure. No partial PDF is fabricated or original copied into quarantine, and a pre-existing requested output is left untouched. These diagnostic reports can contain private text and are not release approvals.

### Sensitive Candidate CSVs

Each PDF processing run automatically writes `<input_stem>_candidates_<run_id>.csv` in the `candidates` subfolder of `paths.reports_dir`, normally `data/reports/candidates`. The run ID matches its usage-ledger entry; reruns and parallel batch jobs get separate files. The pipeline and batch result expose `candidate_csv_path`, and the path is logged. HITL finalization creates a separate report from its saved clusters, decisions, and any newly detected graphics.

Rows contain candidate text and type, rule/LLM source, detection stage, confidence, pages, occurrence count, context, reasoning, rule/lexicon evidence, source locations, matching cluster IDs, review status, final decision and decision maker, and any supplied replacement. Raw candidates are captured before policy filtering: KEEP, FLAG, unresolved, and later-rejected cases remain auditable. The same text can have separate rows for different detector sources or locations. A row is a detected candidate, not proof that the text is sensitive; a recorded decision is not proof that it was applied or verified. Blackout reports distinguish the physical REMOVE action from its underlying semantic action.

CSVs are atomically checkpointed during detection, after completed LLM batches, and around review and repair. Normal exit records `completed`, `failed`, `quarantined`, `pending_review`, or `interrupted`. Forced termination leaves the last completed checkpoint marked `in_progress`; an unfinished request cannot be exported. A run with no candidates still creates a header-only CSV. No extra LLM calls are made for CSV generation, and older runs are not automatically backfilled.

Files use UTF-8 with a BOM for spreadsheet compatibility; formula-like text is prefixed with an apostrophe to prevent spreadsheet execution. **These CSVs contain original sensitive text and context. Restrict access and do not distribute them with released PDFs.** If saving fails, the result records `candidate_csv_error` and logs the error; redaction safety gates are unchanged.

### Pseudonym Mapping CSVs

Each PDF run also creates `<input_stem>_mappings_<run_id>.csv` in the `mappings` subfolder of `paths.reports_dir`, normally `data/reports/mappings`. The pipeline and batch result expose `pseudonym_csv_path`, and its path is logged. This is separate from the full candidate audit and contains only pseudonym replacements selected for insertion during that PDF's application, including reused global mappings and custom reviewer labels. Unrelated historical mappings and KEEP, REMOVE, and GENERALIZE cases are excluded. Pending HITL preparation and blackout runs have no inserted pseudonyms, so their mapping CSV is header-only; HITL finalization gets its own run report.

For reverse lookup, filter `pseudonym` (for example `ORG_634`) to see `original_identity`, the original name from the global reverse map. `document_text` and `aliases` preserve the wording for this document, alongside entity type/ID, actual insertion pages, cluster IDs, input/output paths, and run ID. Multiple wordings of one identity can have separate rows. This export does not allocate new aliases, reset counters, replace the global mapping JSON, or make extra LLM calls.

Rows are atomically checkpointed as pseudonyms are added to the redaction plan. `run_status` distinguishes completed, failed, quarantined, interrupted, pending, and in-progress runs; a partial report is not proof that an output was successfully written or released. Repair attempts are retained with `application_attempt` and `mapping_status`: use `current_attempt` for the latest application and `superseded_attempt` only for earlier-attempt investigation. Forced termination preserves the last completed checkpoint as `in_progress`. Existing PDFs are not automatically backfilled.

The CSV uses the same UTF-8/BOM and spreadsheet-formula protection as candidate reports. A save failure is logged and returned as `pseudonym_csv_error` without bypassing PDF verification. **This report is a re-identification key: keep it private and separate from any released PDF.**

### Human-Accepted Release

Prefer correcting the underlying issue and regenerating from the original. Human acceptance does not remove readable identities, restore missing technical text, or prove that a PDF is anonymous. Review the exact PDF against its original and the recorded issues before accepting it for your disclosure policy. Editing `success` or `release_ready` in an old results JSON does not release anything.

New quarantine reports already contain an `approval` object with both booleans set to `false`. To prepare a report for an existing quarantined PDF, without Azure calls:

```powershell
python -m spec_redaction.cli prepare-release "data/output/quarantine/Project Specifications_redacted.pdf" --original-pdf "data/input/Project Specifications.pdf" --output-pdf "data/output/Project Specifications_redacted.pdf" --report "data/reports/quarantine_reviews/project_release_review.json"
```

Use the **exact** quarantined filename, including any timestamp suffix. Optional `--verification-report "data/reports/runs/old_result.json"` imports existing diagnostics only when their `quarantine_path` or `quarantine_output` names that exact file. A report pointing at a different quarantine file is rejected. Without supplied diagnostics, the prepared report explicitly records that no automated report was provided.

Change only the existing `approval` object, leaving every other report field intact. Supply the actual reviewer and specific acceptance notes:

```json
{
  "approval": {
    "approved": true,
    "reviewer": "Your name",
    "notes": "Describe the remaining findings you inspected and why you accept them.",
    "accept_remaining_issues": true
  }
}
```

The JSON booleans must be literal `true`, not `"true"` or `1`. Saving JSON alone never moves a file. Run the explicit release command:

```powershell
python -m spec_redaction.cli release "data/reports/quarantine_reviews/project_release_review.json"
```

Release validates the bound SHA-256 hashes of both PDFs, protected report evidence, readable PDF structure, equal page counts, and hidden-data cleanup. It refuses existing destination files, stale/changed PDFs, legacy results JSONs, and incomplete approval. The released bytes must match the reviewed bytes. After the release audit is saved, the quarantine copy is removed; if removal fails, the command warns that the extra copy remains. Original PDFs, mappings, caches, and learned decisions are not modified, and this action requires no Azure credentials.

The report records `status: "released_with_human_override"`, reviewer, notes, timestamp, output hash, and the original failures. `machine_verification_passed` stays `false`. These local reports are editable audit records, not signed certificates of anonymization. Do not edit the PDF after preparation; regenerate its approval report if its bytes change.

### Python API and Saving Diagnostics

After completing normal environment/Azure setup, the API can capture a diagnostic report:

```python
import json
from pathlib import Path
from spec_redaction.pipeline import run_pipeline

result = run_pipeline(
    input_pdf="data/input/Project Specifications.pdf",
    output_pdf="data/output/Project Specifications_redacted.pdf",
    mode="autonomous",
    config_dir="configs",
    use_cache=True,
)
stages = result.get("stages", {})
report = {
    "success": result.get("success"),
    "errors": result.get("errors", []),
    "output_pdf": result.get("output_pdf"),
    "quarantine_output": result.get("quarantine_output"),
    "semantic_review": stages.get("semantic_review"),
    "application_repair": stages.get("application_repair"),
    "autonomous_repair": stages.get("autonomous_repair"),
    "verification": stages.get("verification"),
}
Path("data/reports/runs").mkdir(parents=True, exist_ok=True)
Path("data/reports/runs/run_report.json").write_text(
    json.dumps(report, indent=2, default=str), encoding="utf-8"
)
print("Success:", report["success"])
print("Errors:", report["errors"])
```

For API blackout output, add `redaction_style="blackout"` to `run_pipeline` with `mode="autonomous"`. Omit it for normal behavior. Diagnostic reports can contain original identities, metadata, and source context; store them securely.

## Performance

- Retain caches for normal reruns. `--no-cache` trades reuse for fresh calls and can increase time/cost.
- Use a local SSD, sufficient free disk space, and available RAM. Avoid simultaneous duplicate runs of the same PDF.
- Run a laptop plugged in and use a suitable performance power mode if organizational policy allows it.
- Start bulk processing with 2-4 workers. Too many processes can exhaust RAM or Azure quotas; API throttling pauses requests rather than making extra workers faster.
- More RAM does not directly accelerate remote GPT requests. A local GPU does not speed up the Azure model.
- Single large PDFs still have substantial sequential work. Repeated span/text scans, mapping writes, LLM candidate batches, and multiple verification passes can contribute to runtime.
- Blackout avoids mapping allocation/writes, but does not skip detection, semantic analysis, metadata scrubbing, or verification.

There is no guaranteed speedup factor. Measure stage durations, CPU/RAM/disk utilization, API latency/call counts, and cache behavior before increasing workers or redesigning processing. Indexed span lookup, reduced repeated text reconstruction, batched persistence, bounded API concurrency, and page-level processing are potential improvements, not all currently implemented features.

## Tests and Setup Checks

### Installation Smoke Checks

```powershell
python -m pip check
python -c "import spec_redaction, pymupdf, openai, streamlit; print('Package:', spec_redaction.__file__)"
python -m spec_redaction.cli --help
python -m spec_redaction.cli redact --help
```

These checks do not prove Azure connectivity, OCR readiness, or real-file redaction quality. Next, use an approved non-sensitive sample PDF for a complete run and inspect both the result and verification outcome.

### Offline CLI Regression Suite

```powershell
python -m unittest test_cli_bulk
```

This includes real process-pool tests with temporary files and offline fixtures. It does not need a live model request. Run it from the project root so the test module and configuration templates are available.

### Shared Offline Function Tests

Many existing regression tests are standalone functions rather than `unittest.TestCase` methods. Plain `unittest` discovery will not automatically execute those functions. This PowerShell runner loads the current zero-argument regression functions:

```powershell
@'
import importlib
import inspect
import sys
import unittest

module_names = [
    "test_rule_first", "test_flag_release_gate", "test_entity_identity",
    "test_redactor_overlap", "test_overlap_reconciliation",
    "test_supplier_recall", "test_llm_hardening",
]
modules = [importlib.import_module(name) for name in module_names]
checks = [
    unittest.FunctionTestCase(value)
    for module in modules
    for name, value in vars(module).items()
    if name.startswith("test_") and inspect.isfunction(value)
    and not inspect.signature(value).parameters
]
result = unittest.TextTestRunner(verbosity=1).run(unittest.TestSuite(checks))
sys.exit(not result.wasSuccessful())
'@ | python -
```

Test counts change as regressions are added. Some broader integration scripts in the repository expect particular input PDFs or a live Azure deployment; do not assume every `test_*.py` file is an offline test. The selected shared runner is not a substitute for validation of the actual specification PDFs you intend to release.

## Troubleshooting

| Symptom | Checks and Resolution |
| --- | --- |
| `ModuleNotFoundError: spec_redaction` | Activate/select the correct environment, run from the project root, and install with `python -m pip install -e .`. Check the imported package path. |
| Imports point to an old checkout after copying/moving the project | Recreate the virtual environment. If dependencies are already correct and only the editable path is stale, reinstall with `python -m pip install --no-deps -e .`. Do not use `--no-deps` as the initial setup command. |
| PowerShell activation is blocked | Use `.\.venv\Scripts\python.exe` directly. Do not disable system-wide policy or require administrator access just for activation. |
| A dependency fails to build on a new Python release | Check supported dependency wheels and use a compatible 64-bit interpreter. This project has no pinned lock file or certified Python support matrix. |
| Azure key not found | Set the environment variable named by `llm.api_key_env` in the terminal/process that launches the application. A `.env` file is not loaded automatically. |
| Azure 401/403 | Check authorized credentials, resource permissions, networking, and resource/key pairing without printing the key. |
| Deployment/API-version error | Use the actual Azure deployment name, correct resource endpoint, and supported API version. |
| Azure 429/rate limits | Reduce concurrent workers or use an appropriately provisioned deployment. Retries/cooldowns cannot eliminate quota limits. |
| OCR identity-image failure | Install Tesseract and English data; verify `TESSDATA_PREFIX` points to the trained-data directory. Do not release raster identities without working OCR. |
| No extractable text / unreadable or outlined text | Enable embedded-image OCR and verify Tesseract; use appropriate preprocessing or human review for remaining unreadable/scanned content or vector outlines. |
| `--redact blackout` rejected | Specify `--mode autonomous`; blackout is intentionally unavailable in default/HITL mode. |
| Output folder is missing on a single-file run | Create its parent directory first. Bulk commands create output directories. |
| Output is quarantined | Inspect verification/application findings and repair the underlying issue. Moving the file or weakening verification does not make it safe. |
| Pseudonym collision or corrupt mapping | Stop runs, preserve/back up state, and investigate conflicting identity keys. Do not clear the mapping or reset counters to suppress the failure. |
| False positive recurs | Context-supported generic technical words are protected locally, and weak common-word targets are reviewed regardless of their initial sensitive type. For unresolved ambiguity, inspect source context and use a scoped human KEEP correction; do not delete mappings or reset counters. |
| HITL session is stale or incomplete | Use the printed session path, finish required decisions, and keep its original source/configuration consistent. Prepare a new session if those inputs must change. |
| `usage.csv` cannot be updated | Close Excel or other software locking the file. A ledger error is distinct from the PDF verification outcome. |

## Preparing a ZIP for Another Person

### Include

- `README.md`, `pyproject.toml`, and the complete `src` and `review_app` trees.
- The three configuration files, with resource settings reviewed for the recipient and no embedded secrets.
- `llm_costing/report.py` and regression test files needed for verification.
- Empty working-folder scaffolding if convenient, plus only approved non-sensitive sample inputs.

### Exclude or Review Carefully

- `.venv`, `__pycache__`, generated egg-info/build artifacts, and machine-specific editor/environment files.
- API keys, `.env` files, credentials, private package URLs, or authentication material.
- Real input PDFs, released/quarantined outputs, mappings, learned lexicons, LLM/profile caches, HITL sessions, and diagnostic logs/reports unless disclosure is explicitly authorized.
- Existing `usage.csv`, temporary files, and codebase dumps that can expose filenames, original identities, configuration, or historical source content.

Do not delete the sender's useful state to create a clean archive. Build a separate distribution copy. Inspect optional export/dump utilities before using them; a source dump is not a credential-safe distribution format by itself.

The recipient should recreate `.venv`, install the package, configure their authorized Azure deployment/key, install OCR data, and run smoke/offline/sample checks. Existing mapping/session/cache files are not required for a fresh installation.

For stronger reproducibility, the sender can provide a reviewed dependency snapshot generated in a known-good environment:

```powershell
python -m pip freeze --exclude-editable > environment-freeze.txt
```

Review the snapshot for local paths/private URLs before sharing. Record the Python version and platform used. If that optional file is included, the recipient can install it before installing the editable project:

```powershell
python -m pip install -r environment-freeze.txt
python -m pip install -e .
```

This repository does not currently include that snapshot. A freeze file from one interpreter/platform is not automatically portable to another, and it is not a substitute for tests.

## macOS and Linux Setup

Use a compatible interpreter and recreate the environment instead of copying the Windows `.venv`:

```bash
cd /path/to/spec-redaction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .
python -m pip check
mkdir -p data/input data/output data/intermediate data/reports data/sessions temp llm_costing
python -m spec_redaction.cli --help
```

Set `AZURE_OPENAI_API_KEY` through your approved local environment/secret workflow without embedding it in source or shell history. Configure the Azure YAML fields and install Tesseract plus English trained data using your platform's approved package manager; set the actual trained-data directory if necessary.

The module CLI commands are otherwise the same. Windows PowerShell activation and here-string syntax are not interchangeable with Bash. The project has not declared a cross-platform certification matrix; validate installation, OCR, process-pool behavior, and sample PDFs on the target system.

## Known Limitations

- Mapping project/document scope is not yet implemented as distinct key namespaces.
- Storage is JSON/JSONL with coordinated writes, not a database.
- Selective identity OCR does not replace full-document OCR preprocessing.
- A bounded identity sample is not unrestricted semantic understanding of every page.
- Rules, model decisions, stale machine learning, and PDF geometry can produce false positives or missed targets.
- Autonomous review/repair remains policy-constrained and bounded; unresolved failures still block release.
- Parallel workers improve multi-PDF throughput, not automatic page-level speedup for one large PDF.
- Several configuration knobs are not complete runtime controls; consult the documented CLI behavior.
- Dependency versions and supported Python/platform combinations are not locked/certified by the current package metadata.

Protect originals and state, preserve successful pseudonym associations, and treat final verification as part of the processing contract rather than an optional cosmetic check.