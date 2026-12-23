"""
Enum definitions for the redaction system.
"""
from enum import Enum


class EntityType(str, Enum):
    # Identity of parties
    OWNER_CLIENT_NAME = "owner_client_name"
    ARCHITECT_FIRM_NAME = "architect_firm_name"
    ENGINEER_FIRM_NAME = "engineer_firm_name"
    CONSULTANT_FIRM_NAME = "consultant_firm_name"
    CM_GC_FIRM_NAME = "cm_gc_firm_name"
    COMMISSIONING_AGENT_NAME = "commissioning_agent_name"
    PROJECT_MANAGER_NAME = "project_manager_name"
    ARCHITECT_OF_RECORD_NAME = "architect_of_record_name"
    SPEC_WRITER_NAME = "spec_writer_name"
    REVIEWER_NAME = "reviewer_name"

    # Contact details
    EMAIL_ADDRESS = "email_address"
    PHONE_NUMBER = "phone_number"
    FAX_NUMBER = "fax_number"
    WEBSITE_URL = "website_url"
    MAILING_ADDRESS = "mailing_address"

    # Project identifiers
    PROJECT_NAME = "project_name"
    PROJECT_NUMBER = "project_number"
    CONTRACT_NUMBER = "contract_number"
    BUILDING_NAME = "building_name"
    SITE_ADDRESS = "site_address"
    LEGAL_DESCRIPTION = "legal_description"
    PARCEL_LOT_NUMBER = "parcel_lot_number"
    PERMIT_NUMBER = "permit_number"
    PROFESSIONAL_SEAL = "professional_seal"
    REGISTRANT_NAME = "registrant_name"
    PE_RA_STAMP = "pe_ra_stamp"

    # Commercial and contractual content
    PRICING_INFORMATION = "pricing_information"
    ALTERNATES_WITH_VALUES = "alternates_with_values"
    BONDING_INSURANCE_AMOUNTS = "bonding_insurance_amounts"
    LIQUIDATED_DAMAGES = "liquidated_damages"
    NAMED_SUBCONTRACTOR = "named_subcontractor"
    NAMED_SUPPLIER = "named_supplier"
    OWNER_SPECIFIC_TERMS = "owner_specific_terms"

    # Security-sensitive content
    ACCESS_CONTROL_DETAILS = "access_control_details"
    CCTV_DETAILS = "cctv_details"
    INTRUSION_DETECTION_DETAILS = "intrusion_detection_details"
    SECURE_ROOMS = "secure_rooms"
    SAFE_ROOMS = "safe_rooms"
    DIVISION_28_CONTENT = "division_28_content"
    SECURITY_HARDWARE = "security_hardware"

    # Hidden leakage
    HEADERS_FOOTERS = "headers_footers"
    HEADER_FOOTER_PROJECT_IDENTIFIERS = "header_footer_project_identifiers"
    HEADER_FOOTER_REVISION_INFO = "header_footer_revision_info"
    HEADER_FOOTER_PERSON_NAMES = "header_footer_person_names"
    WATERMARKS = "watermarks"
    PDF_METADATA = "pdf_metadata"
    PDF_AUTHOR = "pdf_author"
    PDF_COMPANY = "pdf_company"
    PDF_MANAGER = "pdf_manager"
    PDF_CUSTOM_PROPERTIES = "pdf_custom_properties"
    PDF_SHAREPOINT_METADATA = "pdf_sharepoint_metadata"
    PDF_XMP_METADATA = "pdf_xmp_metadata"
    PDF_CONTENT_TYPE_IDS = "pdf_content_type_ids"
    BOOKMARKS = "bookmarks"
    EMBEDDED_FILE_PATHS = "embedded_file_paths"
    REVISION_ISSUE_BLOCKS = "revision_issue_blocks"
    COMMENTS_ANNOTATIONS = "comments_annotations"

    # Safe to keep (technical content)
    MASTERFORMAT_STRUCTURE = "masterformat_structure"
    MATERIALS_PRODUCTS = "materials_products"
    ASTM_ANSI_REFERENCES = "astm_ansi_references"
    EXECUTION_REQUIREMENTS = "execution_requirements"
    GENERIC_SUBMITTALS = "generic_submittals"
    CODE_STANDARDS = "code_standards"
    DEFINITIONS_ABBREVIATIONS = "definitions_abbreviations"
    ROLE_REFERENCES = "role_references"
    GENERIC_MANUFACTURERS = "generic_manufacturers"

    # Gray areas for human review
    BASIS_OF_DESIGN = "basis_of_design"
    CLIENT_SPECIFIC_STANDARDS = "client_specific_standards"
    SITE_SPECIFICS_TECHNICAL = "site_specifics_technical"
    ROLE_NAME_COMBOS = "role_name_combos"
    SECURITY_ADJACENT = "security_adjacent"
    PERSON_PRODUCT_NAMES = "person_product_names"
    DOLLAR_AMOUNTS = "dollar_amounts"
    DATES_IDENTIFYING = "dates_identifying"
    REVISION_DATES = "revision_dates"
    TEMPLATE_VERSIONS = "template_versions"


class DetectionSource(str, Enum):
    RULE = "rule"
    NER = "ner"
    LLM = "llm"
    HUMAN = "human"


class ActionType(str, Enum):
    REMOVE = "remove"
    PSEUDONYMIZE = "pseudonymize"
    GENERALIZE = "generalize"
    KEEP = "keep"
    FLAG = "flag"


PROTECTION_RANK = {
    ActionType.KEEP: 0,
    ActionType.GENERALIZE: 1,
    ActionType.PSEUDONYMIZE: 2,
    ActionType.REMOVE: 3,
}


def concrete_action(action) -> ActionType:
    """Normalize an action and reject FLAG until a policy fallback resolves it."""
    try:
        normalized = ActionType(action)
    except ValueError as exc:
        raise ValueError(f"Unknown redaction action: {action!r}") from exc
    if normalized == ActionType.FLAG:
        raise ValueError("FLAG must be resolved to a concrete action before ranking")
    return normalized


def more_protective_action(*actions) -> ActionType:
    """Return the highest-ranked concrete action."""
    normalized = [concrete_action(action) for action in actions]
    if not normalized:
        raise ValueError("At least one action is required")
    return max(normalized, key=PROTECTION_RANK.__getitem__)


class DecisionMaker(str, Enum):
    AUTO = "auto"
    HUMAN = "human"
    LLM_AUTONOMOUS = "llm_autonomous"