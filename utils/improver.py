from __future__ import annotations

import re
from pathlib import Path

from utils.analyzer import extract_target_title

KNOWN_HEADINGS = {
    "summary": "PROFESSIONAL SUMMARY",
    "professional summary": "PROFESSIONAL SUMMARY",
    "profile": "PROFESSIONAL SUMMARY",
    "objective": "PROFESSIONAL SUMMARY",
    "skills": "SKILLS",
    "technical skills": "SKILLS",
    "core competencies": "SKILLS",
    "experience": "EXPERIENCE",
    "professional experience": "EXPERIENCE",
    "work experience": "EXPERIENCE",
    "projects": "PROJECTS",
    "selected projects": "PROJECTS",
    "training": "TRAINING",
    "certifications": "CERTIFICATIONS",
    "education": "EDUCATION",
}
CONTENT_SECTIONS = {"PROJECTS", "EXPERIENCE", "TRAINING", "CERTIFICATIONS", "EDUCATION"}
SOFT_SKILL_TERMS = {"agile", "communication", "problem solving", "leadership", "team player", "adaptability"}
SKILL_CATEGORY_LABELS = (
    "Languages",
    "Frameworks",
    "Tools/Platforms",
    "Soft Skills",
    "Databases",
    "Tools",
    "Platforms",
    "Libraries",
    "Cloud",
    "Technologies",
)


def generate_tailored_resume(
    resume_text: str,
    job_description: str,
    source_name: str,
    matched_skills: list[str],
    missing_skills: list[str],
    job_keywords: list[str],
) -> dict[str, str]:
    parsed = _parse_resume_sections(resume_text)
    header_lines = parsed["header_lines"] or ["Candidate Name", "Email | Phone | LinkedIn | Location"]
    normalized_sections = [
        (KNOWN_HEADINGS.get(_normalize_heading(heading), heading.upper()), lines)
        for heading, lines in parsed["sections"]
    ]
    has_summary_section = any(heading == "PROFESSIONAL SUMMARY" for heading, _ in normalized_sections)

    target_title = extract_target_title(job_description)
    supported_keywords = _select_supported_resume_keywords(
        resume_text=resume_text,
        matched_skills=matched_skills,
        job_keywords=job_keywords,
    )
    role_terms = _collect_alignment_phrases(job_description, job_keywords)
    summary_lines = _build_summary_lines(
        target_title=target_title,
        job_description=job_description,
        matched_skills=matched_skills,
        job_keywords=job_keywords,
        sections=normalized_sections,
        supported_keywords=supported_keywords,
        role_terms=role_terms,
    )
    skills_lines = _build_skills_section(
        sections=normalized_sections,
        matched_skills=matched_skills,
        job_keywords=job_keywords,
        missing_skills=missing_skills,
    )

    ordered_sections: list[tuple[str, list[str]]] = []
    inserted_skills = False
    inserted_role_focus = False

    for heading, lines in normalized_sections:
        if heading == "PROFESSIONAL SUMMARY":
            ordered_sections.append((heading, summary_lines))
            continue

        if heading == "SKILLS":
            ordered_sections.append((heading, skills_lines))
            inserted_skills = True
            continue

        section_lines = _polish_section_lines(heading, lines)
        if not inserted_role_focus and heading in {"EXPERIENCE", "PROJECTS", "TRAINING"}:
            section_lines = _insert_role_focus_line(section_lines, target_title, role_terms, supported_keywords)
            inserted_role_focus = True
        ordered_sections.append((heading, section_lines))

    if has_summary_section and not any(heading == "PROFESSIONAL SUMMARY" for heading, _ in ordered_sections):
        ordered_sections.insert(0, ("PROFESSIONAL SUMMARY", summary_lines))

    if not inserted_skills:
        insertion_index = 1 if has_summary_section and ordered_sections else 0
        ordered_sections.insert(insertion_index, ("SKILLS", skills_lines))

    draft_lines: list[str] = []
    draft_lines.extend(_normalize_header_lines(header_lines))

    for heading, lines in ordered_sections:
        cleaned_lines = [line for line in lines if line.strip()]
        if not cleaned_lines:
            continue
        draft_lines.extend(["", heading])
        draft_lines.extend(cleaned_lines)

    return {
        "text": "\n".join(draft_lines).strip(),
        "filename": _build_download_stem(source_name),
        "provider": "heuristic-preserve-style",
    }


def _parse_resume_sections(resume_text: str) -> dict[str, list]:
    lines = [line.rstrip() for line in resume_text.splitlines()]
    header_lines: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    current_heading: str | None = None
    current_lines: list[str] = []
    saw_section = False

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            if current_heading and current_lines and current_lines[-1] != "":
                current_lines.append("")
            elif not saw_section and header_lines and header_lines[-1] != "":
                header_lines.append("")
            continue

        normalized_heading = KNOWN_HEADINGS.get(_normalize_heading(stripped))
        if normalized_heading:
            saw_section = True
            if current_heading:
                sections.append((current_heading, _trim_blank_edges(current_lines)))
            current_heading = normalized_heading
            current_lines = []
            continue

        if saw_section and current_heading:
            current_lines.append(stripped)
        else:
            header_lines.append(stripped)

    if current_heading:
        sections.append((current_heading, _trim_blank_edges(current_lines)))

    return {"header_lines": _trim_blank_edges(header_lines), "sections": sections}


def _normalize_header_lines(lines: list[str]) -> list[str]:
    cleaned = []
    for index, line in enumerate(_trim_blank_edges(lines)):
        normalized = _normalize_inline_spacing(line)
        if index == 0:
            cleaned.append(normalized)
            continue
        cleaned.append(_normalize_contact_line(normalized))
    return cleaned


def _build_summary_lines(
    target_title: str,
    job_description: str,
    matched_skills: list[str],
    job_keywords: list[str],
    sections: list[tuple[str, list[str]]],
    supported_keywords: list[str],
    role_terms: list[str],
) -> list[str]:
    evidence_terms = _rank_summary_terms(_collect_resume_strengths(sections, matched_skills, job_keywords))

    first_sentence = (
        f"Entry-level {target_title} candidate with hands-on project experience in "
        f"{_join_terms(evidence_terms[:4], fallback='software delivery, automation, and technical problem-solving')}."
    )
    second_sentence = (
        "Aligned to roles focused on "
        f"{_join_terms(role_terms[:4], fallback='backend services, debugging, collaboration, and clean execution')}."
    )
    summary_lines = [first_sentence, second_sentence]
    if supported_keywords:
        summary_lines.append(
            "Matched job-profile keywords already reflected in this resume: "
            + _join_terms(supported_keywords[:6], fallback="role-relevant technical keywords")
            + "."
        )
    return summary_lines


def _build_skills_section(
    sections: list[tuple[str, list[str]]],
    matched_skills: list[str],
    job_keywords: list[str],
    missing_skills: list[str],
) -> list[str]:
    original_lines = []
    for heading, lines in sections:
        if heading == "SKILLS":
            original_lines.extend(lines)

    categorized = _parse_skill_categories(original_lines)
    ranking_terms = {_normalize(item) for item in matched_skills + job_keywords}

    if categorized:
        formatted_lines = []
        for label, values in categorized:
            ordered_values = _rank_terms(values, ranking_terms)
            formatted_lines.append(f"• {label}: {', '.join(ordered_values[:8])}")
        return formatted_lines

    fallback_terms = _unique_preserve_order(matched_skills + _select_skillish_keywords(job_keywords))
    truthful_terms = [term for term in fallback_terms if term not in missing_skills][:14]
    if truthful_terms:
        return [f"• Core Skills: {', '.join(truthful_terms)}"]
    return ["• Core Skills: Add the role-relevant technical skills that you can genuinely defend in interviews."]


def _polish_section_lines(heading: str, lines: list[str]) -> list[str]:
    polished: list[str] = []
    pending_bullet = False

    for raw_line in _trim_blank_edges(lines):
        line = _normalize_inline_spacing(raw_line)
        if not line:
            continue

        if line in {"•", "-", "*"}:
            pending_bullet = True
            continue

        if heading == "SKILLS":
            polished.append(line)
            pending_bullet = False
            continue

        if heading in CONTENT_SECTIONS:
            if pending_bullet or _is_bullet_line(line):
                polished.append(f"• {_strip_bullet(line)}")
                pending_bullet = False
                continue
            if line.lower().startswith("tech:"):
                polished.append("Tech: " + line.split(":", 1)[1].strip())
                pending_bullet = False
                continue
            polished.append(line)
            pending_bullet = False
            continue

        if pending_bullet or _is_bullet_line(line):
            polished.append(f"• {_strip_bullet(line)}")
            pending_bullet = False
        else:
            polished.append(line)
            pending_bullet = False

    return polished


def _parse_skill_categories(lines: list[str]) -> list[tuple[str, list[str]]]:
    categories: list[tuple[str, list[str]]] = []
    skill_text = "\n".join(_normalize_inline_spacing(raw_line) for raw_line in lines if raw_line.strip())
    label_pattern = "|".join(re.escape(label) for label in SKILL_CATEGORY_LABELS)
    skill_text = re.sub(r"(?<=\S)•\s*(?=[A-Za-z/& ]+:\s*)", "\n• ", skill_text)
    skill_text = re.sub(rf"(?<!^)(?<!\n)(?=(?:{label_pattern})\s*:)", "\n", skill_text)
    pending_label: str | None = None

    for raw_line in skill_text.splitlines():
        line = _normalize_inline_spacing(_strip_bullet(raw_line))
        if not line:
            continue

        if pending_label and ":" not in line:
            parts = [
                _normalize_inline_spacing(part)
                for part in re.split(r",|•", line)
                if _normalize_inline_spacing(part)
            ]
            if parts:
                categories.append((pending_label, _unique_preserve_order(parts)))
            pending_label = None
            continue

        if ":" not in line:
            continue

        label, values = line.split(":", 1)
        normalized_label = label.strip().title()
        cleaned_values = values.strip()
        if not cleaned_values:
            pending_label = normalized_label
            continue

        parts = [
            _normalize_inline_spacing(part)
            for part in re.split(r",|•", cleaned_values)
            if _normalize_inline_spacing(part)
        ]
        if not normalized_label or not parts:
            pending_label = normalized_label or None
            continue
        categories.append((normalized_label, _unique_preserve_order(parts)))
        pending_label = None

    return categories


def _collect_resume_strengths(
    sections: list[tuple[str, list[str]]],
    matched_skills: list[str],
    job_keywords: list[str],
) -> list[str]:
    strengths = list(matched_skills)

    for heading, lines in sections:
        if heading == "SKILLS":
            for _label, values in _parse_skill_categories(lines):
                strengths.extend(values[:4])

        if heading in {"PROJECTS", "TRAINING", "EXPERIENCE"}:
            block_text = " ".join(lines).lower()
            if "aws" in block_text:
                strengths.append("AWS")
            if "github" in block_text or "git" in block_text:
                strengths.append("Git/GitHub")
            if "ci/cd" in block_text or "codedeploy" in block_text:
                strengths.append("CI/CD")
            if "terraform" in block_text:
                strengths.append("Terraform")
            if "automation" in block_text:
                strengths.append("Automation")
            if "cloudwatch" in block_text or "monitor" in block_text:
                strengths.append("Monitoring")

    strengths.extend(_select_skillish_keywords(job_keywords)[:3])
    return _unique_preserve_order(strengths)


def _collect_alignment_phrases(job_description: str, job_keywords: list[str]) -> list[str]:
    lowered = job_description.lower()
    phrases = []
    phrase_bank = [
        "backend services",
        "rest apis",
        "resume parsing",
        "candidate matching",
        "sql",
        "postgresql",
        "python",
        "flask",
        "testing",
        "agile teams",
        "machine learning",
        "data analysis",
        "problem solving",
        "aws",
        "docker",
        "ci/cd workflows",
        "application development",
        "debugging",
        "scalability",
        "cross-functional collaboration",
    ]

    for phrase in phrase_bank:
        if phrase.replace("/", "") in lowered.replace("/", "") or phrase in lowered:
            phrases.append(_title_case_phrase(phrase))

    phrases.extend(_select_skillish_keywords(job_keywords))
    return _unique_preserve_order(phrases)


def _insert_role_focus_line(
    lines: list[str],
    target_title: str,
    role_terms: list[str],
    supported_keywords: list[str],
) -> list[str]:
    focus_terms = _unique_preserve_order(role_terms[:3] + supported_keywords[:3])
    if not focus_terms:
        return lines

    focus_line = (
        f"• Target role focus for {target_title}: "
        f"{_join_terms(focus_terms[:5], fallback='relevant technical work and delivery outcomes')}."
    )
    if any(_normalize(focus_line) == _normalize(line) for line in lines):
        return lines
    return [focus_line, *lines]


def _select_supported_resume_keywords(
    resume_text: str,
    matched_skills: list[str],
    job_keywords: list[str],
) -> list[str]:
    resume_normalized = _normalize_inline_spacing(resume_text).lower()
    supported = list(matched_skills)

    for keyword in _select_skillish_keywords(job_keywords):
        if _resume_contains_keyword(resume_normalized, keyword):
            supported.append(keyword)

    return _unique_preserve_order(supported)


def _resume_contains_keyword(resume_normalized: str, keyword: str) -> bool:
    lowered_keyword = keyword.lower().strip()
    if not lowered_keyword:
        return False

    condensed_resume = resume_normalized.replace("/", "").replace("-", " ")
    condensed_keyword = lowered_keyword.replace("/", "").replace("-", " ")
    if condensed_keyword in condensed_resume:
        return True

    tokens = [token for token in re.split(r"\s+", condensed_keyword) if token]
    return bool(tokens) and all(token in condensed_resume for token in tokens)


def _rank_summary_terms(values: list[str]) -> list[str]:
    unique_values = _unique_preserve_order(values)
    technical = [value for value in unique_values if value.lower() not in SOFT_SKILL_TERMS]
    soft = [value for value in unique_values if value.lower() in SOFT_SKILL_TERMS]
    return technical + soft


def _select_skillish_keywords(job_keywords: list[str]) -> list[str]:
    selected = []
    blocked = {
        "using",
        "build",
        "services",
        "services using",
        "experience",
        "resume",
        "maintain",
        "develop",
        "build maintain",
        "build ai",
        "application",
    }

    for keyword in job_keywords:
        lowered = keyword.lower().strip()
        if lowered in blocked:
            continue
        if len(lowered) < 3:
            continue
        if lowered.isdigit():
            continue
        if " " in lowered and lowered.count(" ") > 2:
            continue
        selected.append(_title_case_phrase(keyword))

    return _unique_preserve_order(selected)


def _rank_terms(values: list[str], ranking_terms: set[str]) -> list[str]:
    def sort_key(value: str) -> tuple[int, str]:
        normalized = _normalize(value)
        return (0 if normalized in ranking_terms else 1, value.lower())

    return sorted(_unique_preserve_order(values), key=sort_key)


def _normalize_contact_line(line: str) -> str:
    normalized = re.sub(r"(?<!^)(?<!\s)(Email:|Mobile:|Phone:|Github:|GitHub:|LinkedIn:)", r" \1", line)
    normalized = re.sub(r"\s+(Email:|Mobile:|Phone:|Github:|GitHub:|LinkedIn:)", r" \1", normalized)
    return normalized.replace("Github:", "GitHub:")


def _normalize_inline_spacing(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", value.strip())
    cleaned = re.sub(r"\s*:\s*", ": ", cleaned)
    cleaned = re.sub(r"\s*,\s*", ", ", cleaned)
    cleaned = re.sub(r"\s*[–—]\s*", " - ", cleaned)
    cleaned = re.sub(r"\s+([.,])", r"\1", cleaned)
    cleaned = cleaned.replace("https: //", "https://").replace("http: //", "http://")
    return cleaned.strip()


def _is_bullet_line(line: str) -> bool:
    return bool(re.match(r"^[-*•]", line.strip()))


def _strip_bullet(line: str) -> str:
    return re.sub(r"^[-*•\s]+", "", line).strip()


def _join_terms(values: list[str], fallback: str) -> str:
    if not values:
        return fallback
    if len(values) == 1:
        return values[0]
    if len(values) == 2:
        return f"{values[0]} and {values[1]}"
    return ", ".join(values[:-1]) + f", and {values[-1]}"


def _build_download_stem(source_name: str) -> str:
    stem = Path(source_name).stem.strip() or "resume"
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_") or "resume"
    return f"{safe_stem}_tailored_resume"


def _normalize_heading(value: str) -> str:
    return re.sub(r"[^a-z]+", " ", value.lower()).strip()


def _title_case_phrase(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip(" .:-"))
    titled = cleaned.title() or "Target Role"
    replacements = {
        "Rest Apis": "REST APIs",
        "Ci/Cd": "CI/CD",
        "Aws": "AWS",
        "Ai": "AI",
        "Nlp": "NLP",
        "Sql": "SQL",
        "Postgresql": "PostgreSQL",
        "Github": "GitHub",
        "Scikit-Learn": "Scikit-learn",
    }
    for original, replacement in replacements.items():
        titled = titled.replace(original, replacement)
    return titled


def _normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _trim_blank_edges(lines: list[str]) -> list[str]:
    trimmed = list(lines)
    while trimmed and not trimmed[0].strip():
        trimmed.pop(0)
    while trimmed and not trimmed[-1].strip():
        trimmed.pop()
    return trimmed


def _unique_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    unique_items: list[str] = []

    for item in items:
        normalized = item.strip()
        if not normalized:
            continue
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        unique_items.append(normalized)

    return unique_items
