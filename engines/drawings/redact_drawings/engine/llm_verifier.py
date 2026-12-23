"""
LLM Verification Fallback Engine for Low-Confidence Candidates.

Strictly filters and sends ONLY Low-confidence candidates (e.g. possible_person,
ambiguous names) to an LLM to verify whether they represent true PII/sensitive
elements (to be redacted) or benign architectural/engineering technical terms
(to be kept). High and Medium confidence candidates are NEVER sent to the LLM.
"""

from __future__ import annotations

import csv
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Dict, Any, Optional, Sequence, Tuple, Callable

from ..core import config
from ..core.models import Cand, CSV_COLUMNS

PLACEHOLDER_KEYS = {
    "", "AZURE_OPENAI_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY",
    "<your-api-key>", "your_azure_api_key_here", "your_openai_api_key_here",
    "your-api-key"
}

TOKEN_USAGE: Dict[str, int] = {
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
}


def reset_token_usage() -> None:
    TOKEN_USAGE["prompt_tokens"] = 0
    TOKEN_USAGE["completion_tokens"] = 0
    TOKEN_USAGE["total_tokens"] = 0


def get_token_usage() -> Dict[str, int]:
    return dict(TOKEN_USAGE)


def is_valid_llm_key(key: Optional[str]) -> bool:
    """True if key is non-empty, not a default placeholder, and of plausible length."""
    if not key or not isinstance(key, str):
        return False
    k = key.strip()
    return k not in PLACEHOLDER_KEYS and len(k) > 10


def has_llm_credentials() -> bool:
    """True if valid LLM credentials (Azure OpenAI, OpenAI, or Gemini) are available."""
    azure_key = os.environ.get("AZURE_OPENAI_API_KEY") or getattr(config, "AZURE_OPENAI_API_KEY", "")
    openai_key = os.environ.get("OPENAI_API_KEY") or getattr(config, "LLM_API_KEY", "")
    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    return is_valid_llm_key(azure_key) or is_valid_llm_key(openai_key) or is_valid_llm_key(gemini_key)

SYSTEM_PROMPT = """You are an expert AEC (Architectural, Engineering, and Construction) document redaction auditor.
Your role is to verify candidate text matches detected on CAD/BIM drawing sheets for sensitive non-disclosure / privacy compliance.

You will receive a list of text candidates extracted from drawing sheets along with their category and surrounding context.
Determine whether each item represents sensitive proprietary, entity, or personal information that MUST be REDACTED, or benign architectural/engineering construction terminology that should be KEPT.

CRITERIA FOR EVALUATION:
1. REDACT (true):
   - Real human names (e.g. architects, engineers, draftspersons, project managers, reviewers, checkers, property owners, tenant reps).
   - Commercial / corporate entities, firms, and organizations (e.g. architecture firms, MEP/structural engineering consultants, general contractors, developers, property holding companies, landlords, tenants). Examples: 'Perkins and Will', 'Olive Mill Holdings', 'Horizon PropCo', 'Thornton Tomasetti', 'Studio Outside', 'TEECOM'.
   - Specific project names, building names, site identifiers, and proprietary facility designations (e.g. 'Capital Improvements', 'Harwood No 6', 'Alexandria Center', 'Building C Level 5', confidential project titles).
   - Physical and mailing addresses, street names, street numbers, suite/floor numbers, city names, state/province names, ZIP codes, and PIN codes (e.g. '1806 Emmet Street South', 'Charlottesville, VA 22903', 'Glen Allen, VA 23060-9278', 'Suite 400', 'PIN 560001'). Redact the whole address; never keep any city, state, or PIN/ZIP details.
   - Table and schedule column entries specifying manufacturers, vendors, suppliers, reps, agents, contact persons, phone numbers, and emails (e.g. values under 'Manufacturer', 'Vendor', 'Contact', 'Rep', 'Phone', 'Email').
   - Copyright ownership statements and firm attribution notices (e.g. '© 2026 Perkins and Will').
   - Any sensitive contact details, personal identifiers, or proprietary commercial references.

2. DO NOT REDACT / KEEP (false):
   - Standard architectural, civil, mechanical, electrical, and structural engineering technical terms (e.g. 'Control Joint', 'Expansion Joint', 'Drop Beam', 'Grade Beam', 'Shear Wall', 'Precast Concrete', 'Rigid Insulation').
   - Standard drawing annotations, specifications, schedules, and material descriptions (e.g. 'Typical Detail', 'Mounting Height', 'Finish Schedule', 'Door Schedule', 'Window Elevation', 'Section Cut').
   - Generic room names and functional space labels (e.g. 'Electrical Room', 'Stair', 'Corridor', 'Restroom', 'Lobby', 'Janitor Closet').
   - Standard building codes, ASTM/UL standards, drawing abbreviations (e.g. 'AFF', 'NIC', 'TYP', 'OC', 'TOC', 'MAX', 'MIN').

Output your response ONLY as valid JSON in this exact structure:
{
  "verdicts": [
    {"id": 0, "redact": true, "reason": "Architecture firm name"},
    {"id": 1, "redact": false, "reason": "Standard architectural joint note"}
  ]
}
"""


def filter_low_confidence_rows(rows: Sequence[Dict[str, str]]) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """
    Partition CSV rows into:
      (low_rows, non_low_rows)
    Guarantees that High and Medium confidence rows are isolated and NEVER sent to the LLM.
    Also avoids re-sending candidates that were already verified by the LLM.
    """
    low_rows: List[Dict[str, str]] = []
    non_low_rows: List[Dict[str, str]] = []

    for r in rows:
        conf = (r.get("CONFIDENCE") or "").strip().lower()
        ctx = r.get("CONTEXT") or ""
        if conf == "low" and "[LLM verified]" not in ctx:
            low_rows.append(r)
        else:
            non_low_rows.append(r)

    return low_rows, non_low_rows


def build_llm_payload(low_items: List[Dict[str, Any]]) -> str:
    """Build compact JSON payload containing ONLY low-confidence items."""
    formatted = []
    for idx, item in enumerate(low_items):
        formatted.append({
            "id": idx,
            "text": item.get("text") or item.get("TEXT") or "",
            "category": item.get("category") or item.get("CATEGORY") or "",
            "context": (item.get("context") or item.get("CONTEXT") or "")[:200]
        })
    return json.dumps(formatted, indent=2)


def parse_llm_response(response_text: str) -> Dict[int, bool]:
    """
    Parse LLM response and extract mapping: {item_id: should_redact_boolean}.
    Robust against markdown code blocks and varying JSON formats.
    """
    text = response_text.strip()
    # Strip markdown code fences if present
    if "```" in text:
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE).strip()

    try:
        data = json.loads(text)
    except Exception:
        # Fallback regex extraction of id and boolean
        matches = re.findall(r'["\']?id["\']?\s*:\s*(\d+).*?["\']?redact["\']?\s*:\s*(true|false)', text, re.IGNORECASE | re.DOTALL)
        return {int(m[0]): (m[1].lower() == "true") for m in matches}

    results: Dict[int, bool] = {}
    if isinstance(data, dict):
        if "verdicts" in data and isinstance(data["verdicts"], list):
            for v in data["verdicts"]:
                if isinstance(v, dict) and "id" in v and "redact" in v:
                    results[int(v["id"])] = bool(v["redact"])
        else:
            # Maybe flat dictionary {"0": true, "1": false}
            for k, v in data.items():
                if str(k).isdigit() and isinstance(v, bool):
                    results[int(k)] = v
                elif isinstance(v, dict) and "redact" in v:
                    results[int(k)] = bool(v["redact"])
    elif isinstance(data, list):
        for v in data:
            if isinstance(v, dict) and "id" in v and "redact" in v:
                results[int(v["id"])] = bool(v["redact"])

    return results


def call_llm_api(
    prompt_payload: str,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: int = 45,
) -> str:
    """
    Dispatch request to LLM (Azure OpenAI, standard OpenAI, or Google Gemini).
    Supports AzureOpenAI client, OpenAI-compatible APIs, and direct HTTPS REST.
    """
    provider = (provider or config.LLM_PROVIDER or "auto").lower()

    # Discover credentials from parameters, config, or environment
    azure_key = api_key or os.environ.get("AZURE_OPENAI_API_KEY") or config.AZURE_OPENAI_API_KEY
    azure_endpoint = base_url or os.environ.get("AZURE_OPENAI_ENDPOINT") or config.AZURE_OPENAI_ENDPOINT
    openai_key = api_key or os.environ.get("OPENAI_API_KEY") or config.LLM_API_KEY
    gemini_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

    if provider == "auto":
        if azure_key:
            provider = "azure"
        elif openai_key:
            provider = "openai"
        elif gemini_key:
            provider = "gemini"
        elif azure_endpoint:
            provider = "azure"
        else:
            raise ValueError(
                "No LLM API key detected. Set AZURE_OPENAI_API_KEY, OPENAI_API_KEY, or GEMINI_API_KEY "
                "in your .env file or environment, or pass an explicit api_key or custom_client."
            )

    # 1. AZURE OPENAI
    if provider in ("azure", "azure_openai"):
        sub_key = azure_key or openai_key
        if not sub_key:
            raise ValueError(
                "Azure OpenAI API key is missing. Set AZURE_OPENAI_API_KEY in your .env file."
            )
        endpoint = (azure_endpoint or "https://oai-dd-aiml-oes-docclassifier.openai.azure.com/").strip()
        api_version = os.environ.get("AZURE_OPENAI_API_VERSION") or config.AZURE_OPENAI_API_VERSION or "2024-12-01-preview"
        deployment = model or os.environ.get("AZURE_OPENAI_DEPLOYMENT") or config.AZURE_OPENAI_DEPLOYMENT or "gpt-4o"

        # Try official openai SDK's AzureOpenAI client first
        try:
            from openai import AzureOpenAI
            client = AzureOpenAI(
                api_version=api_version,
                azure_endpoint=endpoint,
                api_key=sub_key,
                timeout=timeout,
            )
            resp = client.chat.completions.create(
                model=deployment,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Candidate Items to Verify:\n{prompt_payload}"}
                ],
                temperature=0.0,
                response_format={"type": "json_object"}
            )
            if hasattr(resp, "usage") and resp.usage:
                TOKEN_USAGE["prompt_tokens"] += resp.usage.prompt_tokens or 0
                TOKEN_USAGE["completion_tokens"] += resp.usage.completion_tokens or 0
                TOKEN_USAGE["total_tokens"] += resp.usage.total_tokens or 0
            return resp.choices[0].message.content or ""
        except ImportError:
            # Fallback to direct REST API if openai package is absent
            clean_endpoint = endpoint.rstrip("/")
            url = f"{clean_endpoint}/openai/deployments/{deployment}/chat/completions?api-version={api_version}"
            body = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Candidate Items to Verify:\n{prompt_payload}"}
                ],
                "temperature": 0.0,
                "response_format": {"type": "json_object"}
            }
            data = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers={
                "Content-Type": "application/json",
                "api-key": sub_key
            })
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                res_obj = json.loads(resp.read().decode("utf-8"))
                usage = res_obj.get("usage", {})
                TOKEN_USAGE["prompt_tokens"] += usage.get("prompt_tokens", 0)
                TOKEN_USAGE["completion_tokens"] += usage.get("completion_tokens", 0)
                TOKEN_USAGE["total_tokens"] += usage.get("total_tokens", 0)
                return res_obj["choices"][0]["message"]["content"]

    # 2. GOOGLE GEMINI
    elif provider == "gemini":
        key = gemini_key or openai_key or azure_key
        if not key:
            raise ValueError("GEMINI_API_KEY is required for Gemini provider.")
        model_name = model or config.LLM_MODEL or "gemini-1.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={key}"
        body = {
            "contents": [{
                "parts": [{"text": SYSTEM_PROMPT + "\n\nCandidate Items to Verify:\n" + prompt_payload}]
            }],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json"
            }
        }
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            res_obj = json.loads(resp.read().decode("utf-8"))
            return res_obj["candidates"][0]["content"]["parts"][0]["text"]

    # 3. STANDARD OPENAI COMPATIBLE
    else:
        key = openai_key or azure_key
        if not key:
            raise ValueError("OPENAI_API_KEY is required for OpenAI provider.")
        model_name = model or config.LLM_MODEL or os.environ.get("OPENAI_MODEL") or "gpt-4o"
        root_url = (base_url or config.LLM_BASE_URL or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        url = f"{root_url}/chat/completions"
        body = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Candidate Items to Verify:\n{prompt_payload}"}
            ],
            "temperature": 0.0,
            "response_format": {"type": "json_object"}
        }
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}"
        })
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            res_obj = json.loads(resp.read().decode("utf-8"))
            return res_obj["choices"][0]["message"]["content"]


def verify_low_confidence_csv(
    csv_path: Path,
    out_path: Optional[Path] = None,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    custom_client: Optional[Callable[[List[Dict[str, Any]]], Dict[int, bool]]] = None,
) -> Dict[str, int]:
    """
    Read candidates CSV, strictly filter out High/Medium rows, send ONLY Low-confidence
    rows to the LLM, and update their DECISION to 'redact' if the LLM verifies them.

    Returns stats: {"total": N, "low_sent": M, "low_redacted": K, "skipped_high_medium": H}
    """
    csv_path = Path(csv_path)
    out_path = Path(out_path or csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Candidate CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or CSV_COLUMNS
        all_rows = list(reader)

    # STRICT GUARD: Separate Low confidence from High & Medium
    low_rows, non_low_rows = filter_low_confidence_rows(all_rows)

    stats = {
        "total": len(all_rows),
        "skipped_high_medium": len(non_low_rows),
        "low_sent": len(low_rows),
        "low_redacted": 0,
    }

    if not low_rows:
        # Nothing to verify; preserve everything and return
        return stats

    # Call LLM or custom_client on ONLY the low_rows
    verdicts: Dict[int, bool] = {}
    if custom_client is not None:
        client_items = [
            {"id": idx, "text": r.get("TEXT", ""), "category": r.get("CATEGORY", ""), "context": r.get("CONTEXT", "")}
            for idx, r in enumerate(low_rows)
        ]
        verdicts = custom_client(client_items)
    else:
        payload = build_llm_payload(low_rows)
        raw_response = call_llm_api(payload, provider=provider, api_key=api_key, model=model)
        verdicts = parse_llm_response(raw_response)

    # Apply verdicts ONLY to low_rows
    for idx, row in enumerate(low_rows):
        should_redact = verdicts.get(idx, False)
        if should_redact:
            row["DECISION"] = "redact"
            stats["low_redacted"] += 1
            ctx = row.get("CONTEXT", "")
            if "[LLM verified]" not in ctx:
                row["CONTEXT"] = (ctx + " [LLM verified]").strip()
        else:
            # Remains review
            row["DECISION"] = "review"

    # High and Medium rows are preserved untouched
    # Reassemble preserving original row order
    recombined: List[Dict[str, str]] = []
    low_iter = iter(low_rows)
    non_low_iter = iter(non_low_rows)

    for original_row in all_rows:
        if (original_row.get("CONFIDENCE") or "").strip().lower() == "low":
            recombined.append(next(low_iter))
        else:
            recombined.append(next(non_low_iter))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(recombined)

    return stats


def verify_low_confidence_candidates(
    candidates: List[Cand],
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    custom_client: Optional[Callable[[List[Dict[str, Any]]], Dict[int, bool]]] = None,
) -> int:
    """
    In-memory verification for candidate list:
    Filter ONLY low-confidence candidates, ask LLM, and promote verified ones to 'medium'.
    High and medium confidence candidates are completely bypassed.
    Returns number of low-confidence candidates promoted to redact.
    """
    low_cands = [c for c in candidates if c.conf.lower() == "low"]
    if not low_cands:
        return 0

    items = [{"text": c.text, "category": c.cat, "context": c.ctx} for c in low_cands]

    verdicts = {}
    chunk_size = 50
    try:
        if custom_client is not None:
            verdicts = custom_client(items)
        else:
            for start_idx in range(0, len(items), chunk_size):
                batch_items = items[start_idx:start_idx + chunk_size]
                payload = build_llm_payload(batch_items)
                raw_response = call_llm_api(payload, provider=provider, api_key=api_key, model=model)
                batch_verdicts = parse_llm_response(raw_response)
                for local_id, should_redact in batch_verdicts.items():
                    verdicts[start_idx + local_id] = should_redact
    except Exception as e:
        print(f"  ! LLM verification warning ({e}); continuing with rule-based candidates.")
        verdicts = {}

    promoted = 0
    for idx, c in enumerate(low_cands):
        if verdicts.get(idx, False):
            # Promote to medium confidence so it is automatically redacted
            c.conf = "medium"
            if "[LLM verified]" not in c.ctx:
                c.ctx = (c.ctx + " [LLM verified]")[:160]
            promoted += 1

    return promoted
