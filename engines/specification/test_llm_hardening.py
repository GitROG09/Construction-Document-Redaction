"""Replays the failures from the llama3.2 run. Run: python test_llm_hardening.py"""
import tempfile

from spec_redaction.llm.hardening import (DiskCache, askable_types, build_prompt, entity_schema,
                           extract_resilient, normalize_entity_type, sanitize_description,
                           split_company_product, validate_entities)

# --- the policy descriptions that leaked into the model's output ----------------
POLICY = {"entity_types": {
    "role_name_combos": {"action": "pseudonymize",
                         "description": "'Architect (Jane Doe)' needs pseudonym, not removal of role"},
    "site_specifics_technical": {"action": "flag",
        "description": "Site specifics inside technical text (e.g., 'Coastal site in Galveston')"},
    "basis_of_design": {"action": "flag",
        "description": "Manufacturer names (e.g., 'Basis of Design: Brand X')"},
    "client_specific_standards": {"action": "flag",
        "description": "'Per University Design Standards' type references"},
    "project_number": {"action": "pseudonymize", "description": "Project number"},
    "contract_number": {"action": "pseudonymize", "description": "Contract/bid/RFP numbers"},
    "astm_ansi_references": {"action": "keep", "description": "ASTM/ANSI/UL references"},
    "email_address": {"action": "remove", "description": "Email addresses"},
    "owner_client_name": {"action": "pseudonymize", "description": "Owner or client organization name"},
}}

types = askable_types(POLICY)
print("askable types:", types)
assert "role_name_combos" in types
assert "client_specific_standards" in types
assert "astm_ansi_references" in types           # The judge may explicitly choose keep
assert "email_address" not in types              # rules own it
assert "site_specifics_technical" in types
assert "project_number" in types
assert "contract_number" in types
assert types["basis_of_design"].startswith("Manufacturer names")
prompt = build_prompt(types, "Page 5", "text", {"entities": []}, POLICY)
assert "Part #<identifier>" in prompt
assert "materials_products with recommended_action 'keep'" in prompt
assert "Known document profile" in prompt
assert sanitize_description("'Per University Design Standards' type references") is None

# --- unknown-type drops from the log --------------------------------------------
ALL = set(POLICY["entity_types"])
assert normalize_entity_type("astm_ansi_reference", ALL) == "astm_ansi_references"
assert normalize_entity_type("Project Number", ALL) == "project_number"
assert normalize_entity_type("commercial terms", ALL) is None      # invented -> reject, don't guess
assert normalize_entity_type("product_name", ALL) is None

# --- malformed items + echoed labels (page 6 and page 17 of the log) -------------
raw = [
    {"entity_text": "Acme Precast Inc.", "entity_type": "owner_client_name", "reason": "x"},
    "entity_type", "recommended_action", "confidence",              # bare strings
    {"entity_text": "Project number", "entity_type": "project_number"},   # echoed label
    {"entity_text": "Contract/bid/RFP numbers", "entity_type": "contract_number"},
    {"entity_text": "Hughes Brothers", "entity_type": "commercial_terms"},   # invented type
]
good, rejected = validate_entities(raw, ["owner_client_name", "project_number", "contract_number"],
                                   echo_labels=[
                                       cfg["description"]
                                       for cfg in POLICY["entity_types"].values()
                                   ])
print("good:", [g["entity_text"] for g in good])
for r in rejected:
    print("  rejected:", r)
assert [g["entity_text"] for g in good] == ["Acme Precast Inc."]
assert len(rejected) == 6

# --- timeouts: split instead of resending the same input -------------------------
page = "\n".join(f"line {i}: " + "x" * 60 for i in range(80))        # ~5000 chars
calls = []

def flaky(text):                       # behaves like llama3.2 on a long page
    calls.append(len(text))
    if len(text) > 1800:
        raise TimeoutError("timed out")
    return [{"entity_text": f"E{len(calls)}", "entity_type": "owner_client_name"}]

with tempfile.TemporaryDirectory() as d:
    cache = DiskCache(d)
    items, failures = extract_resilient(flaky, page, cache, "llama3.2")
    print(f"flaky page: {len(calls)} calls, {len(items)} items, failures={failures}")
    assert failures == [] and items
    n = len(calls)
    items2, _ = extract_resilient(flaky, page, cache, "llama3.2")    # rerun
    assert len(calls) == n and items2 == items                       # fully cached
    print("rerun: 0 new LLM calls (cache hit)")

    # a fragment that always fails is reported, and does not abort the rest
    def hopeless_on_marker(text):
        if "POISON" in text:
            raise TimeoutError("timed out")
        return [{"entity_text": "Fine", "entity_type": "owner_client_name"}]
    poisoned = page + "\nPOISON " + "y" * 50
    items3, failures3 = extract_resilient(hopeless_on_marker, poisoned, DiskCache(d + "/b"), "m")
    print(f"poisoned page: {len(items3)} good items kept, failed fragments={len(failures3)}")
    assert items3 and len(failures3) == 1

schema = entity_schema(types)
assert schema["properties"]["entities"]["items"]["properties"]["entity_type"]["enum"] == sorted(types)
print("\nALL CHECKS PASSED")


def test_visual_cost_benchmark_preview_and_sampling():
    import contextlib
    import hashlib
    import io
    from pathlib import Path
    from unittest.mock import patch
    import fitz
    import yaml
    from llm_costing.benchmark_visual import main, sample_pages

    assert sample_pages(20, 5) == [1, 5, 10, 15, 20]
    assert sample_pages(2, 5) == [1, 2]
    assert sample_pages(20, 1) == [1]
    assert sample_pages(3, None) == [1, 2, 3]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        pdf = root / "sample.pdf"
        with fitz.open() as document:
            for _ in range(6):
                document.new_page().insert_text((50, 50), "Technical specification")
            document.save(pdf)
        (root / "settings.yaml").write_text(yaml.safe_dump({"llm": {}}), encoding="utf-8")
        before = hashlib.sha256(pdf.read_bytes()).hexdigest()
        with patch("socket.socket.connect", side_effect=AssertionError("No network allowed")) as network, \
                patch("llm_costing.benchmark_visual.LLMClient") as client, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            assert main(["--input", str(pdf), "--config-dir", str(root), "--max-pages", "3"]) == 0
        assert "selected: 1, 3, 6" in output.getvalue()
        client.assert_not_called()
        network.assert_not_called()
        assert not list(root.rglob("*.csv"))
        assert hashlib.sha256(pdf.read_bytes()).hexdigest() == before


def test_visual_cost_benchmark_real_detector_accounting():
    import contextlib
    import csv
    import hashlib
    import io
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import patch
    import fitz
    import yaml
    from llm_costing.benchmark_visual import main
    from spec_redaction.llm.client import LLMClient

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        pdf = root / "=sample.pdf"
        output = root / "reports"
        with fitz.open() as document:
            for _ in range(2):
                document.new_page().insert_text((50, 50), "Technical specification")
            document.save(pdf)
        (root / "settings.yaml").write_text(yaml.safe_dump({
            "llm": {"pricing": {"currency": "USD", "input_per_1m_tokens": 2.5,
                                "output_per_1m_tokens": 10, "cached_input_per_1m_tokens": 1.25}},
            "detection": {"ocr_identity_images": False},
            "paths": {"reports_dir": str(root / "report_root")},
        }), encoding="utf-8")
        client = LLMClient.__new__(LLMClient)
        client.deployment_name, client.api_version, client.azure_endpoint = "test", "test", "https://invalid"
        client.reset_usage()
        calls = []

        def respond(*args, **kwargs):
            calls.append(kwargs)
            client._usage["api_attempts"] += 1
            client._usage["unreported_api_calls"] += 1
            client._checkpoint_usage()
            client._record_usage(SimpleNamespace(usage=SimpleNamespace(
                prompt_tokens=1000, completion_tokens=100,
                prompt_tokens_details=SimpleNamespace(cached_tokens=200),
            )))
            client._usage["unreported_api_calls"] -= 1
            client._checkpoint_usage()
            return {"review_complete": len(calls) != 1, "unresolved": [] if len(calls) != 1 else ["retry"], "regions": []}

        client.call_with_retries = respond
        before = hashlib.sha256(pdf.read_bytes()).hexdigest()
        with patch("socket.socket.connect", side_effect=AssertionError("No network allowed")) as network, \
                patch("llm_costing.benchmark_visual.LLMClient", return_value=client), \
                contextlib.redirect_stdout(io.StringIO()):
            assert main(["--input", str(pdf), "--config-dir", str(root),
                         "--all-pages", "--output-dir", str(output), "--execute"]) == 0
        network.assert_not_called()
        assert len(calls) == 3 and all(call.get("image_data_url") for call in calls)
        with (output / "pages.csv").open(encoding="utf-8-sig", newline="") as csv_file:
            pages = list(csv.DictReader(csv_file))
        with (output / "summary.csv").open(encoding="utf-8-sig", newline="") as csv_file:
            summary = list(csv.DictReader(csv_file))[0]
        assert [row["page_number"] for row in pages] == ["1", "2"]
        assert [row["total_cost"] for row in pages] == ["0.0065", "0.00325"]
        assert all(row["embedded_images"] == "0" and row["status"] == "completed" for row in pages)
        assert all(row["file_name"] == "'=sample.pdf" for row in pages)
        assert summary["mean_fresh_page_cost"] == "0.004875"
        assert summary["estimated_full_pdf_one_pass"] == "0.00975"
        assert summary["estimated_full_pdf_two_pass"] == "0.0195"
        assert summary["known_total_cost"] == "0.00975"
        assert b"\r\r\n" not in (output / "pages.csv").read_bytes()
        assert hashlib.sha256(pdf.read_bytes()).hexdigest() == before
        assert client.usage_callback is None

        with patch("socket.socket.connect", side_effect=AssertionError("No network allowed")) as network, \
                patch("llm_costing.benchmark_visual.LLMClient", return_value=client), \
                contextlib.redirect_stdout(io.StringIO()):
            assert main(["--input", str(pdf), "--config-dir", str(root), "--use-cache",
                         "--output-dir", str(root / "warm_cache"), "--execute"]) == 0
            warmed_calls = len(calls)
            assert warmed_calls > 3
            assert main(["--input", str(pdf), "--config-dir", str(root), "--use-cache",
                         "--output-dir", str(root / "cached"), "--execute"]) == 0
            assert len(calls) == warmed_calls
        network.assert_not_called()
        with (root / "cached" / "pages.csv").open(encoding="utf-8-sig", newline="") as csv_file:
            cached_pages = list(csv.DictReader(csv_file))
        with (root / "cached" / "summary.csv").open(encoding="utf-8-sig", newline="") as csv_file:
            cached_summary = list(csv.DictReader(csv_file))[0]
        assert all(row["status"] == "cache_hit" and row["api_calls"] == "0" for row in cached_pages)
        assert cached_summary["known_total_cost"] == "0"
        assert cached_summary["mean_fresh_page_cost"] == ""
        assert cached_summary["estimated_full_pdf_two_pass"] == ""

        (root / "settings.yaml").write_text(yaml.safe_dump({
            "llm": {}, "detection": {"ocr_identity_images": False},
        }), encoding="utf-8")
        with patch("socket.socket.connect", side_effect=AssertionError("No network allowed")) as network, \
                patch("llm_costing.benchmark_visual.LLMClient", return_value=client), \
                contextlib.redirect_stdout(io.StringIO()):
            assert main(["--input", str(pdf), "--config-dir", str(root),
                         "--output-dir", str(root / "unpriced"), "--execute"]) == 0
        network.assert_not_called()
        with (root / "unpriced" / "pages.csv").open(encoding="utf-8-sig", newline="") as csv_file:
            assert all(row["pricing_configured"] == "False" and row["total_cost"] == ""
                       for row in csv.DictReader(csv_file))
        with (root / "unpriced" / "summary.csv").open(encoding="utf-8-sig", newline="") as csv_file:
            unpriced = list(csv.DictReader(csv_file))[0]
        assert unpriced["known_total_cost"] == unpriced["mean_fresh_page_cost"] == ""
        assert hashlib.sha256(pdf.read_bytes()).hexdigest() == before
        assert client.usage_callback is None


def test_visual_cost_benchmark_interruption_preserves_unknown_usage():
    import contextlib
    import csv
    import io
    from pathlib import Path
    from unittest.mock import patch
    import fitz
    import yaml
    from llm_costing.benchmark_visual import main
    from spec_redaction.llm.client import LLMClient

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        pdf = root / "sample.pdf"
        output = root / "reports"
        with fitz.open() as document:
            document.new_page().insert_text((50, 50), "Technical specification")
            document.save(pdf)
        (root / "settings.yaml").write_text(yaml.safe_dump({
            "llm": {"pricing": {"input_per_1m_tokens": 2.5, "output_per_1m_tokens": 10}},
            "detection": {"ocr_identity_images": False},
        }), encoding="utf-8")
        client = LLMClient.__new__(LLMClient)
        client.deployment_name, client.api_version, client.azure_endpoint = "test", "test", "https://invalid"
        client.reset_usage()

        def interrupt(*args, **kwargs):
            client._usage["api_attempts"] += 1
            client._usage["unreported_api_calls"] += 1
            client._checkpoint_usage()
            raise KeyboardInterrupt

        client.call_with_retries = interrupt
        with patch("socket.socket.connect", side_effect=AssertionError("No network allowed")) as network, \
                patch("llm_costing.benchmark_visual.LLMClient", return_value=client), \
                contextlib.redirect_stdout(io.StringIO()):
            assert main(["--input", str(pdf), "--config-dir", str(root),
                         "--output-dir", str(output), "--execute"]) == 130
        network.assert_not_called()
        with (output / "pages.csv").open(encoding="utf-8-sig", newline="") as csv_file:
            page = list(csv.DictReader(csv_file))[0]
        with (output / "summary.csv").open(encoding="utf-8-sig", newline="") as csv_file:
            summary = list(csv.DictReader(csv_file))[0]
        assert page["status"] == summary["status"] == "interrupted"
        assert page["usage_complete"] == summary["usage_complete"] == "False"
        assert page["unreported_api_calls"] == "1"
        assert summary["mean_fresh_page_cost"] == ""
        assert summary["estimated_full_pdf_two_pass"] == ""
        assert client.usage_callback is None


def test_company_product_separators_require_distinct_identities():
    for text in (
        "Acme LLC, Panel System",
        "Acme LLC / Panel System",
        "Acme LLC (Panel System)",
        "Acme LLC; Panel System",
    ):
        assert split_company_product(text) == ("Acme LLC", "Panel System"), text


def test_company_product_separators_do_not_invent_products():
    for text in (
        "Acme LLC / Beta Inc.",
        "Acme LLC; Beta Inc.",
        "Acme LLC, or approved equal",
        "Acme LLC or approved equal",
        "Manufacturer's standard finish",
        "Installer Qualifications",
        "Panel System / standard finish",
    ):
        assert split_company_product(text) is None, text


def test_validated_company_product_parts_do_not_share_profile_ids():
    for text in (
        "Acme LLC, Panel System", "Acme LLC / Panel System",
        "Acme LLC (Panel System)", "Acme LLC; Panel System",
    ):
        good, rejected = validate_entities([{
            "entity_text": text, "entity_type": "basis_of_design",
            "recommended_action": "pseudonymize", "profile_entity_id": "product_previous",
        }], {"named_supplier", "basis_of_design"})
        assert not rejected
        assert [(entity["entity_text"], entity["entity_type"]) for entity in good] == [
            ("Acme LLC", "named_supplier"), ("Panel System", "basis_of_design"),
        ]
        assert all(entity["profile_entity_id"] is None for entity in good)
    good, rejected = validate_entities([{
        "entity_text": "Acme LLC; Beta Inc.", "entity_type": "basis_of_design",
        "recommended_action": "pseudonymize", "profile_entity_id": "old_combined",
    }], {"named_supplier", "basis_of_design"})
    assert not rejected and len(good) == 2
    assert all(entity["entity_type"] == "named_supplier" and entity["profile_entity_id"] is None for entity in good)


def test_validate_preserves_technical_parts_and_rejects_generic_identity_classes():
    good, rejected = validate_entities([{
        "entity_text": "Part #ZX-3/10_A", "entity_type": "materials_products",
        "recommended_action": "remove", "profile_entity_id": "org_old",
    }], {"materials_products", "project_name", "named_supplier"})
    assert not rejected and len(good) == 1
    assert good[0]["recommended_action"] == "keep" and good[0]["profile_entity_id"] is None
    good, rejected = validate_entities([{
        "entity_text": text, "entity_type": "project_name", "recommended_action": "pseudonymize",
    } for text in ("Project Manual", "Installer Qualifications", "E-mail")],
        {"project_name", "named_supplier"})
    assert not good and len(rejected) == 3
    good, rejected = validate_entities([{
        "entity_text": "Acme LLC or approved equal", "entity_type": "basis_of_design",
        "recommended_action": "pseudonymize", "profile_entity_id": "product_old",
    }], {"basis_of_design", "named_supplier"})
    assert not rejected and good[0]["entity_text"] == "Acme LLC"
    assert good[0]["entity_type"] == "named_supplier" and good[0]["profile_entity_id"] is None


def test_validate_site_address_requires_local_source_context():
    for text, supported in (
        ("Jurisdiction: Bay City, CA", False),
        ("Office address: Bay City, CA", False),
        ("Project site: Bay City, CA", True),
    ):
        good, rejected = validate_entities([{
            "entity_text": "Bay City, CA", "entity_type": "site_address",
            "recommended_action": "generalize",
        }], {"site_address"}, source_text=text)
        assert bool(good) is supported, text
        assert bool(rejected) is not supported, text