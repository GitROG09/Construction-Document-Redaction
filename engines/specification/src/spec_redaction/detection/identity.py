"""Stable identity helpers for organizations detected in specifications."""
import re

from ..llm.hardening import COMPANY_TYPES, is_generic_party_phrase


def is_company_type(entity_type: object) -> bool:
    """Handle both enum-backed and serialized entity-type values."""
    value = getattr(entity_type, "value", entity_type)
    return value in COMPANY_TYPES


_LEGAL_ENTITY_WORDS = {
    "co",
    "company",
    "corp",
    "corporation",
    "inc",
    "incorporated",
    "limited",
    "llc",
    "llp",
    "lp",
    "ltd",
}


def organization_key(name: str) -> str:
    """Normalize an organization name without common legal suffixes."""
    words = re.findall(r"[a-z0-9]+", name.casefold())
    while words and words[-1] in _LEGAL_ENTITY_WORDS:
        words.pop()
    return " ".join(words)


def organization_id(name: str) -> str:
    """Build an identity-derived ID, never a semantic role label."""
    return f"org_{re.sub(r'[^a-z0-9]+', '_', organization_key(name)).strip('_')}"


def alias_key(name: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", name.casefold()))


def literal_name_pattern(name: str) -> str:
    value = r"\s+".join(re.escape(word) for word in name.split())
    return rf"(?<![A-Za-z0-9]){value}(?![A-Za-z0-9])"


def source_confirms_alias(canonical: str, alias: str, text: str) -> bool:
    if len(alias) < 3 or is_generic_party_phrase(alias):
        return False
    canonical_pattern = literal_name_pattern(canonical)
    alias_pattern = literal_name_pattern(alias)
    if alias_key(canonical) == alias_key(alias):
        return bool(re.search(alias_pattern, text, re.I))
    relation = (
        r"(?:also\s+known\s+as|a\.?k\.?a\.?|d\.?b\.?a\.?|abbreviated\s+as|"
        r"hereinafter(?:\s+referred\s+to\s+as)?|alias)"
    )
    abbreviation = re.compile(r"[A-Z][A-Z0-9.-]{2,11}")
    parenthetical_link = bool(
        abbreviation.fullmatch(canonical.strip()) or abbreviation.fullmatch(alias.strip())
        or organization_key(canonical) == organization_key(alias)
    )
    for first, second in ((canonical_pattern, alias_pattern), (alias_pattern, canonical_pattern)):
        alternatives = [rf",?\s*{relation}\s+['\"]?{second}['\"]?",
                        rf"\(\s*{relation}\s+['\"]?{second}['\"]?\s*\)"]
        if parenthetical_link:
            alternatives.append(rf"\(\s*['\"]?{second}['\"]?\s*\)")
        pattern = rf"{first}\s*(?:{'|'.join(alternatives)})"
        if re.search(pattern, text, re.I):
            return True
    return False
