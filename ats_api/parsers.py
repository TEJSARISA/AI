from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from typing import Iterable

from ats_api.nlp import clean_text, keyword_candidates, normalized_matching_text, safe_word_count
from ats_api.ontology import extract_ontology_skills, extract_role_families, normalize_phrase, normalize_skill

SECTION_ALIASES = {
    "summary": {"summary", "professional summary", "profile", "objective"},
    "skills": {"skills", "technical skills", "core skills", "competencies"},
    "experience": {"experience", "work experience", "professional experience", "employment", "employment history"},
    "education": {"education", "academic background"},
    "projects": {"projects", "project experience", "selected projects"},
    "certifications": {"certifications", "licenses"},
}

MONTH_PATTERN = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
ROLE_PHRASE_PATTERN = re.compile(
    r"\b(?:senior|jr|junior|lead|principal|associate|staff|entry[- ]level|full[- ]stack|backend|front[- ]end|frontend|"
    r"software|application|cloud|data|devops|qa|test|platform|product|support|mobile|web|java|python|react|node(?:\.js)?)"
    r"(?:\s+[a-z0-9+#./-]+){0,4}\s+"
    r"(?:engineer|developer|analyst|specialist|administrator|manager|architect|associate|intern)\b",
    flags=re.IGNORECASE,
)
EXPLICIT_YEARS_PATTERN = re.compile(r"\b(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b", flags=re.IGNORECASE)
DATE_RANGE_PATTERN = re.compile(
    rf"({MONTH_PATTERN}\s+\d{{4}}|\d{{4}})\s*[-–]\s*(present|{MONTH_PATTERN}\s+\d{{4}}|\d{{4}})",
    flags=re.IGNORECASE,
)
CONTACT_PATTERN = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", flags=re.IGNORECASE)


@dataclass(slots=True)
class ParsedDocument:
    raw_text: str
    cleaned_text: str
    normalized_text: str
    sections: dict[str, str]
    skills: list[str]
    keywords: list[str]
    role_targets: list[str]
    years_of_experience: float
    required_years: float | None
    bullets: list[str]
    word_count: int
    has_contact: bool

    @property
    def experience_text(self) -> str:
        parts = [
            self.sections.get("experience", ""),
            self.sections.get("projects", ""),
            self.sections.get("summary", ""),
        ]
        return "\n".join(part for part in parts if part).strip()


def parse_document(text: str, *, is_job_description: bool) -> ParsedDocument:
    cleaned = clean_text(text)
    normalized = normalized_matching_text(cleaned)
    sections = extract_sections(cleaned)
    skills = extract_skills(cleaned, sections.values())
    keywords = extract_keywords(cleaned, skills)
    role_targets = extract_roles(cleaned)
    years = estimate_years_of_experience(cleaned)
    required_years = extract_required_years(cleaned) if is_job_description else None
    bullets = extract_bullets(cleaned)
    word_count = safe_word_count(cleaned)
    has_contact = bool(CONTACT_PATTERN.search(cleaned))

    return ParsedDocument(
        raw_text=text,
        cleaned_text=cleaned,
        normalized_text=normalized,
        sections=sections,
        skills=skills,
        keywords=keywords,
        role_targets=role_targets,
        years_of_experience=years,
        required_years=required_years,
        bullets=bullets,
        word_count=word_count,
        has_contact=has_contact,
    )


def extract_sections(text: str) -> dict[str, str]:
    lines = [line.strip() for line in clean_text(text).splitlines()]
    sections: dict[str, list[str]] = {}
    current_key = "body"
    sections[current_key] = []

    for line in lines:
        if not line:
            continue

        normalized_line = normalize_phrase(line)
        matched_key = next(
            (key for key, aliases in SECTION_ALIASES.items() if normalized_line in aliases),
            None,
        )

        if matched_key:
            current_key = matched_key
            sections.setdefault(current_key, [])
            continue

        sections.setdefault(current_key, []).append(line)

    return {
        key: "\n".join(value).strip()
        for key, value in sections.items()
        if "\n".join(value).strip()
    }


def extract_skills(text: str, section_values: Iterable[str]) -> list[str]:
    detected = set(extract_ontology_skills(text))
    for section_text in section_values:
        for candidate in keyword_candidates(section_text, limit=20):
            skill = normalize_skill(candidate)
            if skill:
                detected.add(skill)
    return sorted(detected)


def extract_keywords(text: str, skills: list[str]) -> list[str]:
    keywords = list(skills)
    keywords.extend(keyword_candidates(text, limit=20))

    unique_keywords = []
    seen = set()
    for keyword in keywords:
        normalized = normalize_phrase(keyword)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        unique_keywords.append(keyword if keyword in skills else normalized)
        if len(unique_keywords) >= 18:
            break
    return unique_keywords


def extract_roles(text: str) -> list[str]:
    roles = set(extract_role_families(text))
    header_excerpt = "\n".join(clean_text(text).splitlines()[:6])

    for match in ROLE_PHRASE_PATTERN.findall(header_excerpt):
        roles.add(_prettify_role(match))

    explicit_patterns = [
        r"\b(?:hiring|looking for|seeking)\s+(?:an?|the)?\s*([^.:\n]{4,80})",
        r"\b(?:role|position|title)\s*[:\-]\s*([^.:\n]{4,80})",
    ]
    for pattern in explicit_patterns:
        found = re.search(pattern, text, flags=re.IGNORECASE)
        if found:
            roles.add(_prettify_role(found.group(1)))

    return sorted(role for role in roles if role)


def extract_required_years(text: str) -> float | None:
    matches = [float(match) for match in EXPLICIT_YEARS_PATTERN.findall(text)]
    return max(matches) if matches else None


def estimate_years_of_experience(text: str) -> float:
    explicit_years = [float(match) for match in EXPLICIT_YEARS_PATTERN.findall(text)]
    timeline_years = _sum_timeline_years(text)
    if explicit_years:
        return max(max(explicit_years), timeline_years)
    return timeline_years


def extract_bullets(text: str) -> list[str]:
    return [line.strip() for line in clean_text(text).splitlines() if re.match(r"^[-*•]", line.strip())]


def _sum_timeline_years(text: str) -> float:
    current_year = dt.date.today().year
    total = 0.0

    for start_raw, end_raw in DATE_RANGE_PATTERN.findall(text):
        start_year = _extract_year(start_raw)
        end_year = current_year if "present" in end_raw.lower() else _extract_year(end_raw)
        if start_year is None or end_year is None or end_year < start_year:
            continue
        total += max(0.5, end_year - start_year + 1)

    return min(total, 40.0)


def _extract_year(value: str) -> int | None:
    match = re.search(r"(19|20)\d{2}", value)
    return int(match.group(0)) if match else None


def _prettify_role(value: str) -> str:
    cleaned = normalize_phrase(value)
    cleaned = re.split(r"\b(?:with|for|who|to|responsible|required|preferred)\b", cleaned, maxsplit=1)[0]
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.title()

