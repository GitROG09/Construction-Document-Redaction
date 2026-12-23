"""Regression checks for company identity and compound supplier detection."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from spec_redaction.clustering.clusterer import EntityClusterer
from spec_redaction.detection.profiler import DocumentProfiler
from spec_redaction.llm.hardening import validate_entities
from spec_redaction.models.document import Document, Span
from spec_redaction.models.enums import DetectionSource, EntityType
from spec_redaction.models.finding import Finding
from spec_redaction.pseudonymize.mapper import Pseudonymizer


def test_profile_assigns_distinct_company_ids() -> None:
    profile = DocumentProfiler._validate(
        {
            "entities": [
                {
                    "id": "basis_of_design",
                    "canonical": company,
                    "entity_type": "basis_of_design",
                    "aliases": [company],
                    "role": "Manufacturer",
                }
                for company in (
                    "USG Corporation",
                    "Georgia-Pacific Gypsum LLC",
                    "National Gypsum Company",
                )
            ]
        },
        "USG Corporation; Georgia-Pacific Gypsum LLC; National Gypsum Company",
    )
    entities = profile["entities"]
    assert len(entities) == 3
    assert len({entity["id"] for entity in entities}) == 3
    assert all(entity["id"].startswith("org_") for entity in entities)
    assert all(entity["role_label"] == "basis_of_design" for entity in entities)


def test_profile_merges_explicit_company_aliases() -> None:
    profile = DocumentProfiler._validate(
        {
            "entities": [
                {
                    "id": "basis_of_design",
                    "canonical": "CEMCO",
                    "entity_type": "named_supplier",
                    "aliases": ["California Expanded Metal Products Co."],
                    "role": "Manufacturer",
                },
                {
                    "id": "basis_of_design",
                    "canonical": "California Expanded Metal Products Co.",
                    "entity_type": "named_supplier",
                    "aliases": ["CEMCO"],
                    "role": "Manufacturer",
                },
            ]
        },
        "California Expanded Metal Products Co. (CEMCO)",
    )
    assert len(profile["entities"]) == 1
    assert profile["entities"][0]["canonical"] == (
        "California Expanded Metal Products Co."
    )
    assert "CEMCO" in profile["entities"][0]["aliases"]


def test_profile_chunks_large_document_and_merges_results() -> None:
    class FakeLLMClient:
        deployment_name = "test-deployment"

        def __init__(self) -> None:
            self.chunks = []

        def call_with_retries(self, prompt, schema):
            chunk = prompt.partition("DOCUMENT TEXT:\n")[2]
            self.chunks.append(chunk)
            index = len(self.chunks)
            return {
                "context": {
                    "summary": f"section {index}",
                    "facility_type": "office",
                    "site_or_jurisdiction_clues": [f"site {index}"],
                },
                "entities": [],
                "product_to_company": [],
                "owner_specific_passages": [],
            }

    source = "\n".join(
        f"Section {index}: " + "x" * 24 for index in range(1, 8)
    )
    document = Document(
        filename="large.pdf",
        page_count=1,
        spans=[
            Span(
                text=source,
                start_char=0,
                end_char=len(source),
                page_number=1,
                bbox=[0, 0, 1, 1],
            )
        ],
    )
    client = FakeLLMClient()
    with TemporaryDirectory() as directory:
        profile = DocumentProfiler(
            client, {}, directory, max_chars=40
        ).profile(document)

    assert len(client.chunks) > 1
    assert all(len(chunk) <= 40 for chunk in client.chunks)
    assert "".join(client.chunks) == source
    assert profile["context"]["summary"] == "; ".join(
        f"section {index}" for index in range(1, len(client.chunks) + 1)
    )
    assert profile["context"]["site_or_jurisdiction_clues"] == [
        f"site {index}" for index in range(1, len(client.chunks) + 1)
    ]


def test_company_detection_splits_company_from_product() -> None:
    valid, rejected = validate_entities(
        [
            {
                "entity_text": "National Gypsum Company, Permabase Cement Board",
                "entity_type": "basis_of_design",
                "recommended_action": "flag",
                "confidence": 0.9,
            }
        ],
        {"basis_of_design", "named_supplier"},
    )
    assert not rejected
    assert [
        (item["entity_text"], item["entity_type"], item["recommended_action"])
        for item in valid
    ] == [
        ("National Gypsum Company", "named_supplier", "flag"),
        ("Permabase Cement Board", "basis_of_design", "flag"),
    ]
    profile = DocumentProfiler._validate({"entities": [{
        "id": "org_compound", "canonical": "National Gypsum Company, Permabase Cement Board",
        "entity_type": "basis_of_design", "aliases": [],
    }]}, "National Gypsum Company, Permabase Cement Board")
    assert {(entity["canonical"], entity["entity_type"]) for entity in profile["entities"]} == {
        ("National Gypsum Company", "named_supplier"), ("Permabase Cement Board", "basis_of_design"),
    }
    assert len({entity["id"] for entity in profile["entities"]}) == 2


def test_clusterer_does_not_merge_company_names_on_role_id_or_substring() -> None:
    findings = []
    for index, name in enumerate(
        ("Georgia-Pacific Gypsum LLC", "National Gypsum Company", "USG Corporation")
    ):
        span = Span(
            text=name,
            start_char=index * 40,
            end_char=index * 40 + len(name),
            page_number=1,
            bbox=[0, 0, 10, 10],
        )
        findings.append(
            Finding(
                entity_text=name,
                entity_type=EntityType.NAMED_SUPPLIER,
                source=DetectionSource.RULE,
                confidence=0.99,
                spans=[span],
                occurrences=[[span]],
                entity_id="basis_of_design",
            )
        )
    assert len(EntityClusterer().cluster_findings(findings)) == 3


def test_clusterer_merges_profile_linked_company_aliases() -> None:
    findings = []
    for index, name in enumerate(
        ("CEMCO", "California Expanded Metal Products Co.")
    ):
        span = Span(
            text=name,
            start_char=index * 40,
            end_char=index * 40 + len(name),
            page_number=1,
            bbox=[0, 0, 10, 10],
        )
        findings.append(
            Finding(
                entity_text=name,
                entity_type=EntityType.NAMED_SUPPLIER,
                source=DetectionSource.RULE,
                confidence=0.99,
                spans=[span],
                occurrences=[[span]],
                entity_id="org_california_expanded_metal_products",
            )
        )
    clusters = EntityClusterer().cluster_findings(findings)
    assert len(clusters) == 1
    assert clusters[0].total_occurrences == 2


def test_configured_identity_classes_use_specific_labels_without_renaming_history() -> None:
    import yaml

    settings = yaml.safe_load((Path(__file__).parent / "configs/settings.yaml").read_text(encoding="utf-8"))
    cases = (
        ("Northfield Supply LLC", EntityType.NAMED_SUPPLIER, "ORG"),
        ("Northfield Installation Inc.", EntityType.NAMED_SUBCONTRACTOR, "ORG"),
        ("Northfield Design LLC", EntityType.ARCHITECT_FIRM_NAME, "ORG"),
        ("Project Manager: Avery Quinn", EntityType.ROLE_NAME_COMBOS, "PERSON"),
        ("Avery Quinn", EntityType.REGISTRANT_NAME, "PERSON"),
        ("Quinn Specifications", EntityType.PROJECT_NAME, "PROJ"),
        ("P-2047", EntityType.PROJECT_NUMBER, "PROJ"),
        ("C-2047", EntityType.CONTRACT_NUMBER, "CONTRACT"),
        ("Northfield Panel ZX3", EntityType.BASIS_OF_DESIGN, "PRODUCT"),
    )
    with TemporaryDirectory() as directory:
        path = str(Path(directory) / "mapping.json")
        legacy = Pseudonymizer(mapping_file_path=path)
        previous = legacy.get_pseudonym("Legacy Supply LLC", EntityType.NAMED_SUPPLIER)
        old_forward, old_reverse = dict(legacy.forward_map), dict(legacy.reverse_map)
        mapper = Pseudonymizer(mapping_file_path=path, labels=settings["pseudonymization"]["labels"])
        for text, entity_type, label in cases:
            pseudonym = mapper.get_pseudonym(text, entity_type)
            assert pseudonym.startswith(label + "_"), (entity_type, pseudonym)
        assert mapper.get_pseudonym("Legacy Supply LLC", EntityType.NAMED_SUPPLIER) == previous
        assert all(mapper.forward_map[key] == value for key, value in old_forward.items())
        assert all(mapper.reverse_map[key] == value for key, value in old_reverse.items())
        assert mapper.counter["ENTITY"] == legacy.counter["ENTITY"]


def test_pseudonym_is_consistent_per_org_id_but_distinct_between_orgs() -> None:
    with TemporaryDirectory() as directory:
        mapper = Pseudonymizer(mapping_file_path=f"{directory}\\mapping.json")
        national_gypsum = mapper.get_pseudonym(
            "National Gypsum Company",
            EntityType.NAMED_SUPPLIER,
            "org_national_gypsum",
        )
        alias = mapper.get_pseudonym(
            "NGC", EntityType.NAMED_SUPPLIER, "org_national_gypsum"
        )
        usg = mapper.get_pseudonym(
            "USG Corporation", EntityType.NAMED_SUPPLIER, "org_usg"
        )
        assert national_gypsum == alias
        assert national_gypsum != usg


def test_cached_project_numbers_do_not_reuse_model_local_ids() -> None:
    from spec_redaction.detection.profiler import DocumentProfiler

    cached = {"entities": [{
        "canonical": "17-024", "entity_type": "project_number",
        "id": "8", "aliases": ["17-024"],
    }]}
    profile = DocumentProfiler._validate(cached, "WDI Project #17-024")
    entity = profile["entities"][0]
    assert entity.get("id") is None
    assert DocumentProfiler._validate(profile, "WDI Project #17-024") == profile
    with TemporaryDirectory() as directory:
        mapper = Pseudonymizer(mapping_file_path=f"{directory}\\mapping.json")
        mapper.register_pseudonym("WDI Project #17-024", EntityType.PROJECT_NUMBER, "PROJ_4", "8")
        mapper.register_pseudonym("17-024", EntityType.PROJECT_NUMBER, "PROJ_3")
        before = mapper.get_mapping()
        chosen = mapper.get_pseudonym(entity["canonical"], EntityType.PROJECT_NUMBER, entity.get("id"))
        assert chosen == "PROJ_3"
        mapper.register_pseudonym(entity["canonical"], EntityType.PROJECT_NUMBER, chosen, entity.get("id"))
        assert mapper.get_mapping() == before
        assert mapper.get_real_name("PROJ_4") == "WDI Project #17-024"


def test_empty_mapping_initializes_and_persists_pseudonyms() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "mapping.json"
        for contents in ("", " \n\t "):
            path.write_text(contents, encoding="utf-8")
            mapper = Pseudonymizer(mapping_file_path=str(path), labels={
                "owner_client_name": "ORG",
            })
            first = mapper.get_pseudonym(
                "Example Owner", EntityType.OWNER_CLIENT_NAME, "org_example_owner"
            )
            reloaded = Pseudonymizer(mapping_file_path=str(path), labels={
                "owner_client_name": "ORG",
            })
            assert reloaded.get_pseudonym(
                "Owner Alias", EntityType.OWNER_CLIENT_NAME, "org_example_owner"
            ) == first
            second = reloaded.get_pseudonym(
                "Another Owner", EntityType.OWNER_CLIENT_NAME, "org_another_owner"
            )
            assert first == "ORG_1"
            assert second == "ORG_2"
            saved = json.loads(path.read_text(encoding="utf-8"))
            assert saved["counter"]["ORG"] == 2
            assert len(saved["forward_map"]) == 2


def test_invalid_nonempty_mapping_is_not_overwritten() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "mapping.json"
        contents = '{"forward_map":'
        path.write_text(contents, encoding="utf-8")
        mapper = Pseudonymizer(mapping_file_path=str(path))
        try:
            mapper.get_pseudonym("Example Owner", EntityType.OWNER_CLIENT_NAME)
        except json.JSONDecodeError:
            pass
        else:
            raise AssertionError("Malformed non-empty mappings must not be reset")
        assert path.read_text(encoding="utf-8") == contents


def test_profile_aliases_require_an_observed_identity_relationship() -> None:
    profile = DocumentProfiler._validate({"entities": [{
        "canonical": "Acme Construction LLC", "entity_type": "named_supplier",
        "aliases": ["ACME", "Panel System", "Manufacturer"],
    }, {
        "canonical": "Panel System", "entity_type": "basis_of_design",
        "aliases": ["Acme Construction LLC"],
    }]}, "Manufacturer: Acme Construction LLC\nOther abbreviation: ACME\nProduct: Panel System")
    entities = {entity["canonical"]: entity for entity in profile["entities"]}
    assert entities["Acme Construction LLC"]["aliases"] == []
    assert entities["Panel System"]["aliases"] == []
    assert entities["Panel System"].get("id") != entities["Acme Construction LLC"].get("id")
    assert not str(entities["Panel System"].get("id", "")).startswith("org_")


def test_source_alias_parentheses_do_not_link_company_to_product():
    from spec_redaction.detection.identity import source_confirms_alias

    canonical = "Acme Construction LLC"
    assert source_confirms_alias(canonical, "ACL", f"{canonical} (ACL)")
    assert not source_confirms_alias(canonical, "Panel System", f"{canonical} (Panel System)")
    assert not source_confirms_alias(canonical, "Northfield Supplies Inc.",
                                     f"{canonical} (Northfield Supplies Inc.)")
    assert source_confirms_alias(canonical, "Acme Builders", f"{canonical}, also known as Acme Builders")


def test_profile_shared_alias_does_not_merge_unrelated_companies() -> None:
    companies = ("Acme Construction LLC", "Acme Controls Inc.")
    profile = DocumentProfiler._validate({"entities": [{
        "canonical": company, "entity_type": "named_supplier", "aliases": ["ACME"],
    } for company in companies]}, "\n".join(f"{company} (ACME)" for company in companies))
    assert {entity["canonical"] for entity in profile["entities"]} == set(companies)
    assert all("ACME" not in entity["aliases"] for entity in profile["entities"])
    assert len({entity["id"] for entity in profile["entities"]}) == 2


def test_profile_similar_legal_names_need_an_explicit_alias_link() -> None:
    companies = ("Acme Construction LLC", "Acme Construction Inc.")
    profile = DocumentProfiler._validate({"entities": [{
        "canonical": company, "entity_type": "named_supplier", "aliases": [],
    } for company in companies]}, "\n".join(companies))
    assert {entity["canonical"] for entity in profile["entities"]} == set(companies)
    assert len({entity["id"] for entity in profile["entities"]}) == 2


def test_profile_verified_abbreviation_is_separate_from_product_relationship() -> None:
    profile = DocumentProfiler._validate({"entities": [{
        "canonical": "Acme Construction LLC", "entity_type": "named_supplier",
        "aliases": ["ACL", "Panel System"],
    }, {
        "canonical": "ACL", "entity_type": "named_supplier", "aliases": ["Acme Construction LLC"],
    }, {
        "canonical": "Panel System", "entity_type": "basis_of_design", "aliases": [],
    }]}, "Manufacturer: Acme Construction LLC (ACL)\nProduct: Panel System")
    assert len(profile["entities"]) == 2
    company = next(entity for entity in profile["entities"] if entity["entity_type"] == "named_supplier")
    assert company["canonical"] == "Acme Construction LLC"
    assert company["aliases"] == ["ACL"]


def test_profile_city_requires_project_site_context() -> None:
    for text, is_site in (
        ("Use materials approved by Bay City, CA building department.", False),
        ("Architect Office: Bay City, CA", False),
        ("Project Manual\nBay City, CA", False),
        ("Project location: Bay City, CA", True),
        ("Project: Northfield Campus\nBay City, CA", True),
    ):
        profile = DocumentProfiler._validate({"entities": [{
            "canonical": "Bay City, CA", "entity_type": "site_address", "aliases": [],
        }]}, text)
        sites = [entity for entity in profile["entities"] if entity["entity_type"] == "site_address"]
        assert bool(sites) is is_site, text


def test_profile_revalidates_pre_upgrade_cache_without_llm_calls() -> None:
    import hashlib
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.llm.hardening import ENTITY_CLASSIFICATION_RULES, LEGACY_ENTITY_CLASSIFICATION_RULES

    client = SimpleNamespace(deployment_name="profile-legacy-test",
                             call_with_retries=Mock(side_effect=AssertionError("No paid profile rerun")))
    text = "Acme Construction LLC (ACL)\nUnrelated technical term"
    document = Document(filename="cached.pdf", page_count=1, spans=[Span(
        text=text, start_char=0, end_char=len(text), page_number=1, bbox=[0, 0, 1, 1],
    )])
    with TemporaryDirectory() as directory:
        profiler = DocumentProfiler(client, {}, directory)
        old_prompt = profiler._prompt(text).replace(ENTITY_CLASSIFICATION_RULES, LEGACY_ENTITY_CLASSIFICATION_RULES)
        namespace = hashlib.sha256(old_prompt.encode("utf-8")).hexdigest()
        profiler.cache.put(profiler.cache.key(client.deployment_name, text, namespace), {"entities": [{
            "canonical": "Acme Construction LLC", "entity_type": "named_supplier",
            "aliases": ["ACL", "Unrelated"],
        }]})
        profile = profiler.cached_profile(document)
        assert len(profile.get("entities", [])) == 1
        assert profile["entities"][0]["aliases"] == ["ACL"]
        assert profiler.profile(document)["entities"][0]["aliases"] == ["ACL"]
        unrelated = document.model_copy(update={"spans": [Span(
            text="Different source", start_char=0, end_char=16, page_number=1, bbox=[0, 0, 1, 1],
        )]})
        assert profiler.cached_profile(unrelated) == {}
    client.call_with_retries.assert_not_called()


def test_clusterer_respects_verified_organization_boundaries() -> None:
    names = ("Acme Construction LLC", "Acme Construction Inc.")
    profile = DocumentProfiler._validate({"entities": [{
        "canonical": name, "entity_type": "named_supplier", "aliases": [],
    } for name in names]}, "\n".join(names))
    findings = [Finding(
        entity_text=entity["canonical"], entity_type="named_supplier", source="rule",
        confidence=0.9, entity_id=entity["id"],
        evidence={"profile_canonical": entity["canonical"]},
        spans=[Span(text=entity["canonical"], start_char=index * 40,
                    end_char=index * 40 + len(entity["canonical"]),
                    page_number=1, bbox=[0, 0, 10, 10])],
    ) for index, entity in enumerate(profile["entities"])]
    assert len(EntityClusterer().cluster_findings(findings)) == 2


def test_clusterer_uses_verified_canonical_instead_of_alphabetical_alias() -> None:
    findings = [Finding(
        entity_text=name, entity_type="named_supplier", source="rule", confidence=0.9,
        entity_id="org_acme_construction", evidence={"profile_canonical": "Acme Construction LLC"},
        spans=[Span(text=name, start_char=index * 40, end_char=index * 40 + len(name),
                    page_number=1, bbox=[0, 0, 10, 10])],
    ) for index, name in enumerate(("ACL", "Acme Construction LLC"))]
    clusters = EntityClusterer().cluster_findings(findings)
    assert len(clusters) == 1
    assert clusters[0].canonical_text == "Acme Construction LLC"


def test_clusterer_carries_classification_uncertainty_to_learning() -> None:
    cluster = EntityClusterer().cluster_findings([Finding(
        entity_text="Unresolved Name", entity_type="named_supplier", source="llm",
        confidence=0.4, llm_action="flag",
        evidence={"llm_verdict": "uncertain", "classification_rejected": True},
        spans=[Span(text="Unresolved Name", start_char=0, end_char=15,
                page_number=1, bbox=[0, 0, 10, 10])],
    )])[0]
    assert getattr(cluster, "classification_uncertain", False)


def test_pseudonym_registration_allows_compatible_entity_variants() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "mapping.json"
        mapper = Pseudonymizer(mapping_file_path=str(path))
        # Register initial owner
        mapper.register_pseudonym("WATRY DESIGN", EntityType.ARCHITECT_FIRM_NAME, "ORG_955")
        assert mapper.get_real_name("ORG_955") == "WATRY DESIGN"

        # Register variant with legal suffix / casing - must succeed without error
        mapper.register_pseudonym("Watry Design, Inc.", EntityType.ARCHITECT_FIRM_NAME, "ORG_955", "org_watry_design")
        # Register another variant
        mapper.register_pseudonym("Watry Design", EntityType.ARCHITECT_FIRM_NAME, "ORG_955")

        # Different company should raise ValueError
        try:
            mapper.register_pseudonym("Acme Corporation", EntityType.ARCHITECT_FIRM_NAME, "ORG_955")
        except ValueError as exc:
            assert "already assigned to another entity" in str(exc)
        else:
            raise AssertionError("Different entity must not overwrite existing pseudonym")


def test_pseudonymizer_reuses_existing_company_id_mapping() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "mapping.json"
        mapper = Pseudonymizer(mapping_file_path=str(path), labels={"architect_firm_name": "ORG"})
        # Register via entity_id first
        first = mapper.get_pseudonym("Watry Design, Inc.", EntityType.ARCHITECT_FIRM_NAME, "org_watry_design")
        assert first == "ORG_1"

        # Lookup without entity_id should reuse ORG_1 based on organization identity
        second = mapper.get_pseudonym("Watry Design", EntityType.ARCHITECT_FIRM_NAME)
        assert second == "ORG_1"


if __name__ == "__main__":
    test_profile_assigns_distinct_company_ids()
    test_profile_merges_explicit_company_aliases()
    test_profile_chunks_large_document_and_merges_results()
    test_company_detection_splits_company_from_product()
    test_clusterer_does_not_merge_company_names_on_role_id_or_substring()
    test_clusterer_merges_profile_linked_company_aliases()
    test_pseudonym_is_consistent_per_org_id_but_distinct_between_orgs()
    test_cached_project_numbers_do_not_reuse_model_local_ids()
    test_empty_mapping_initializes_and_persists_pseudonyms()
    test_invalid_nonempty_mapping_is_not_overwritten()
    test_pseudonym_registration_allows_compatible_entity_variants()
    test_pseudonymizer_reuses_existing_company_id_mapping()
    print("All entity identity regression checks passed.")
