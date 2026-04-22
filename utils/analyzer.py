from __future__ import annotations

import json
import os
import re
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILL_PATTERNS = {
    "Python": r"\bpython\b",
    "Java": r"\bjava\b",
    "JavaScript": r"\bjavascript\b",
    "TypeScript": r"\btypescript\b",
    "HTML": r"\bhtml\b",
    "CSS": r"\bcss\b",
    "React": r"\breact(?:\.js)?\b",
    "Node.js": r"\bnode(?:\.js)?\b",
    "Flask": r"\bflask\b",
    "Django": r"\bdjango\b",
    "FastAPI": r"\bfastapi\b",
    "SQL": r"\bsql\b",
    "PostgreSQL": r"\bpostgres(?:ql)?\b",
    "MySQL": r"\bmysql\b",
    "MongoDB": r"\bmongodb\b",
    "AWS": r"\baws\b|amazon web services",
    "Docker": r"\bdocker\b",
    "Kubernetes": r"\bkubernetes\b|\bk8s\b",
    "Git": r"\bgit\b",
    "CI/CD": r"\bci/?cd\b|continuous integration|continuous deployment",
    "REST APIs": r"\brest(?:ful)?\b|\bapis?\b",
    "GraphQL": r"\bgraphql\b",
    "Machine Learning": r"\bmachine learning\b|\bml\b",
    "Deep Learning": r"\bdeep learning\b",
    "NLP": r"\bnlp\b|natural language processing",
    "Data Analysis": r"\bdata analysis\b|\banalytics\b",
    "Pandas": r"\bpandas\b",
    "NumPy": r"\bnumpy\b",
    "Scikit-learn": r"\bscikit[- ]learn\b|\bsklearn\b",
    "TensorFlow": r"\btensorflow\b",
    "PyTorch": r"\bpytorch\b",
    "Power BI": r"\bpower bi\b",
    "Tableau": r"\btableau\b",
    "Excel": r"\bexcel\b",
    "Linux": r"\blinux\b",
    "Redis": r"\bredis\b",
    "Testing": r"\btesting\b|\bpytest\b|\bunit tests?\b",
    "Agile": r"\bagile\b",
    "Scrum": r"\bscrum\b",
    "Communication": r"\bcommunication\b",
    "Leadership": r"\bleadership\b",
    "Problem Solving": r"\bproblem solving\b",
    "OpenAI API": r"\bopenai\b|chatgpt|gpt-\d",
    "LLMs": r"\bllms?\b|large language models?",
}

SUMMARY_SECTIONS = ("summary", "profile", "objective")
SKILL_SECTIONS = ("skills", "technical skills", "core competencies")
EXPERIENCE_SECTIONS = ("experience", "work experience", "employment", "professional experience")
PROJECT_SECTIONS = ("projects", "project experience", "selected projects")
EDUCATION_SECTIONS = ("education", "academic background")
ACTION_VERBS = {
    "built",
    "created",
    "developed",
    "designed",
    "delivered",
    "implemented",
    "improved",
    "increased",
    "reduced",
    "launched",
    "optimized",
    "managed",
    "led",
    "collaborated",
    "automated",
    "analyzed",
    "drove",
    "owned",
    "scaled",
    "supported",
}
ATS_WEIGHTS = {
    "JD Alignment": 35,
    "Skills Coverage": 25,
    "ATS Format": 15,
    "Content Impact": 15,
    "Resume Completeness": 10,
}


def analyze_resume(resume_text: str, job_description: str) -> dict[str, Any]:
    documents = [resume_text, job_description]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=250)
    similarity_score = 0.0
    resume_keywords: list[str] = []
    job_keywords: list[str] = []

    try:
        matrix = vectorizer.fit_transform(documents)
    except ValueError as exc:
        if "empty vocabulary" not in str(exc).lower():
            raise
    else:
        similarity_score = round(float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0]) * 100, 2)
        feature_names = vectorizer.get_feature_names_out()
        resume_keywords = _top_keywords(feature_names, matrix.toarray()[0], limit=15)
        job_keywords = _top_keywords(feature_names, matrix.toarray()[1], limit=15)

    keyword_overlap = [term for term in job_keywords if term in set(resume_keywords)]
    keyword_overlap_score = round((len(keyword_overlap) / max(len(job_keywords), 1)) * 100, 2)

    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_description)
    if not job_skills:
        job_skills = [_prettify_term(term) for term in job_keywords[:10]]

    matched_skills, missing_skills = compare_skills(
        resume_skills=resume_skills,
        resume_keywords=resume_keywords,
        target_skills=job_skills,
    )
    skill_match_percentage = round((len(matched_skills) / max(len(job_skills), 1)) * 100, 2)

    diagnostics = collect_resume_diagnostics(resume_text, job_description)
    title_alignment_score = compute_title_alignment(resume_text, job_description)
    low_signal_mode = not resume_keywords and not job_keywords and not resume_skills and not job_skills

    if low_signal_mode:
        ats_breakdown = build_low_signal_breakdown()
    else:
        ats_breakdown = build_ats_breakdown(
            similarity_score=similarity_score,
            keyword_overlap_score=keyword_overlap_score,
            skill_match_percentage=skill_match_percentage,
            title_alignment_score=title_alignment_score,
            diagnostics=diagnostics,
            matched_skills=matched_skills,
            missing_skills=missing_skills,
        )
    ats_score = calculate_ats_score(ats_breakdown)
    ats_label = classify_ats_score(ats_score)

    suggestions = build_suggestions(
        ats_score=ats_score,
        ats_breakdown=ats_breakdown,
        resume_text=resume_text,
        missing_skills=missing_skills,
        similarity_score=similarity_score,
        keyword_overlap_score=keyword_overlap_score,
        skill_match_percentage=skill_match_percentage,
        resume_keywords=resume_keywords,
        job_keywords=job_keywords,
        diagnostics=diagnostics,
    )
    advanced_insights = maybe_generate_openai_feedback(
        resume_text=resume_text,
        job_description=job_description,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
    )
    ats_roadmap = build_ats_roadmap(
        ats_score=ats_score,
        ats_breakdown=ats_breakdown,
        missing_skills=missing_skills,
        diagnostics=diagnostics,
    )

    return {
        "resume_score": ats_score,
        "ats_score": ats_score,
        "ats_label": ats_label,
        "ats_breakdown": ats_breakdown,
        "ats_roadmap": ats_roadmap,
        "basic_keyword_score": keyword_overlap_score,
        "similarity_score": similarity_score,
        "skill_match_percentage": skill_match_percentage,
        "title_alignment_score": title_alignment_score,
        "resume_keywords": resume_keywords,
        "job_keywords": job_keywords,
        "keyword_overlap": keyword_overlap,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "suggestions": advanced_insights.get("suggestions") or suggestions,
        "summary": build_summary(ats_score, ats_label, matched_skills, missing_skills, ats_breakdown),
        "advanced_insights": advanced_insights,
        "diagnostics": diagnostics,
    }


def extract_skills(text: str) -> list[str]:
    lowered_text = text.lower()
    found_skills = []

    for skill_name, pattern in SKILL_PATTERNS.items():
        if re.search(pattern, lowered_text, flags=re.IGNORECASE):
            found_skills.append(skill_name)

    return sorted(found_skills)


def compare_skills(
    resume_skills: list[str],
    resume_keywords: list[str],
    target_skills: list[str],
) -> tuple[list[str], list[str]]:
    normalized_resume_terms = {_normalize_term(term) for term in resume_skills + resume_keywords}

    matched_skills = []
    missing_skills = []
    for skill in target_skills:
        if _normalize_term(skill) in normalized_resume_terms:
            matched_skills.append(skill)
        else:
            missing_skills.append(skill)

    return matched_skills, missing_skills


def collect_resume_diagnostics(resume_text: str, job_description: str) -> dict[str, Any]:
    lowered_resume = resume_text.lower()
    resume_lines = [line.strip() for line in resume_text.splitlines() if line.strip()]
    bullet_lines = [line for line in resume_lines if re.match(r"^[-*•]", line)]
    quantified_points = len(re.findall(r"\b\d+(?:\.\d+)?[%x+]?\b", resume_text))
    action_verb_hits = sum(
        1
        for line in resume_lines
        if any(re.search(rf"\b{verb}\b", line.lower()) for verb in ACTION_VERBS)
    )
    table_like_markers = resume_text.count("|") + resume_text.count("\t")

    return {
        "word_count": len(re.findall(r"\b\w+\b", resume_text)),
        "has_email": bool(re.search(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", resume_text, flags=re.IGNORECASE)),
        "has_phone": bool(
            re.search(
                r"(?:(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3}\)?[\s-]?)?\d{3}[\s-]?\d{4,})",
                resume_text,
            )
        ),
        "has_linkedin": "linkedin.com" in lowered_resume,
        "has_github": "github.com" in lowered_resume,
        "has_summary": any(section in lowered_resume for section in SUMMARY_SECTIONS),
        "has_skills_section": any(section in lowered_resume for section in SKILL_SECTIONS),
        "has_experience_section": any(section in lowered_resume for section in EXPERIENCE_SECTIONS),
        "has_projects_section": any(section in lowered_resume for section in PROJECT_SECTIONS),
        "has_education_section": any(section in lowered_resume for section in EDUCATION_SECTIONS),
        "bullet_line_count": len(bullet_lines),
        "quantified_points": quantified_points,
        "action_verb_hits": action_verb_hits,
        "table_like_markers": table_like_markers,
        "job_word_count": len(re.findall(r"\b\w+\b", job_description)),
    }


def compute_title_alignment(resume_text: str, job_description: str) -> float:
    target_title = extract_target_title(job_description)
    title_tokens = {
        token
        for token in re.findall(r"\b[a-zA-Z]{3,}\b", target_title.lower())
        if token not in {"role", "position", "looking", "hiring", "developer", "engineer"}
    }
    if not title_tokens:
        return 0.0

    header_excerpt = " ".join(line.strip() for line in resume_text.splitlines()[:8])
    matched = sum(1 for token in title_tokens if token in header_excerpt.lower())
    return round((matched / len(title_tokens)) * 100, 2)


def build_ats_breakdown(
    similarity_score: float,
    keyword_overlap_score: float,
    skill_match_percentage: float,
    title_alignment_score: float,
    diagnostics: dict[str, Any],
    matched_skills: list[str],
    missing_skills: list[str],
) -> list[dict[str, Any]]:
    jd_alignment_pct = _clamp_pct(
        similarity_score * 0.45 + keyword_overlap_score * 0.35 + title_alignment_score * 0.20
    )
    skills_pct = _clamp_pct(skill_match_percentage)
    ats_format_pct = _score_ats_format(diagnostics)
    content_impact_pct = _score_content_impact(diagnostics)
    completeness_pct = _score_completeness(diagnostics)

    breakdown_inputs = [
        (
            "JD Alignment",
            ATS_WEIGHTS["JD Alignment"],
            jd_alignment_pct,
            _build_alignment_note(similarity_score, keyword_overlap_score, title_alignment_score),
        ),
        (
            "Skills Coverage",
            ATS_WEIGHTS["Skills Coverage"],
            skills_pct,
            _build_skill_note(matched_skills, missing_skills),
        ),
        (
            "ATS Format",
            ATS_WEIGHTS["ATS Format"],
            ats_format_pct,
            _build_format_note(diagnostics),
        ),
        (
            "Content Impact",
            ATS_WEIGHTS["Content Impact"],
            content_impact_pct,
            _build_content_note(diagnostics),
        ),
        (
            "Resume Completeness",
            ATS_WEIGHTS["Resume Completeness"],
            completeness_pct,
            _build_completeness_note(diagnostics),
        ),
    ]

    breakdown = []
    for name, weight, pct_score, note in breakdown_inputs:
        weighted_score = round((pct_score / 100) * weight, 1)
        breakdown.append(
            {
                "name": name,
                "percent": round(pct_score),
                "score": weighted_score,
                "max_score": weight,
                "note": note,
            }
        )

    return breakdown


def build_low_signal_breakdown() -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "percent": 0,
            "score": 0.0,
            "max_score": weight,
            "note": "Not enough meaningful resume and job-profile content was detected to score this category reliably.",
        }
        for name, weight in ATS_WEIGHTS.items()
    ]


def calculate_ats_score(ats_breakdown: list[dict[str, Any]]) -> int:
    return round(sum(item["score"] for item in ats_breakdown))


def classify_ats_score(ats_score: int) -> str:
    if ats_score >= 85:
        return "Excellent"
    if ats_score >= 70:
        return "Strong"
    if ats_score >= 55:
        return "Moderate"
    return "Needs Work"


def build_suggestions(
    ats_score: int,
    ats_breakdown: list[dict[str, Any]],
    resume_text: str,
    missing_skills: list[str],
    similarity_score: float,
    keyword_overlap_score: float,
    skill_match_percentage: float,
    resume_keywords: list[str],
    job_keywords: list[str],
    diagnostics: dict[str, Any],
) -> list[str]:
    suggestions = []
    lowered_resume = resume_text.lower()

    if not resume_keywords and not job_keywords:
        suggestions.append(
            "Not enough meaningful text was detected to score the resume reliably. Add clearer skills, achievements, and role-specific content."
        )

    low_sections = [item for item in ats_breakdown if item["percent"] < 60]
    for section in low_sections:
        if section["name"] == "JD Alignment":
            suggestions.append(
                "Tailor the resume headline, summary, and recent experience bullets to mirror the target job profile more closely."
            )
        elif section["name"] == "Skills Coverage" and missing_skills:
            suggestions.append(
                "Add missing skills like "
                + ", ".join(missing_skills[:5])
                + " where they are genuinely accurate, especially in the skills section and recent experience bullets."
            )
        elif section["name"] == "ATS Format":
            suggestions.append(
                "Strengthen ATS readiness with clear contact details, a dedicated skills section, and standard headings such as Summary, Experience, and Education."
            )
        elif section["name"] == "Content Impact":
            suggestions.append(
                "Replace task-only bullets with measurable results that show impact, speed, cost savings, growth, or scale."
            )
        elif section["name"] == "Resume Completeness":
            suggestions.append(
                "Make the resume more complete by adding a concise summary plus clear Experience, Skills, and Education sections."
            )

    if keyword_overlap_score < 50 or skill_match_percentage < 50:
        suggestions.append(
            "Use exact job-description terminology for tools, platforms, and responsibilities so ATS systems can match your resume more confidently."
        )

    if similarity_score < 60:
        suggestions.append(
            "Bring the most role-relevant experience into the top half of the page so the document looks aligned within the first screen."
        )

    if diagnostics["quantified_points"] < 3:
        suggestions.append(
            "Add more quantified outcomes such as percentages, time saved, revenue impact, performance improvements, or delivery scale."
        )

    if not any(section in lowered_resume for section in SUMMARY_SECTIONS):
        suggestions.append("Add a professional summary tailored to the specific role you are applying for.")

    if not any(section in lowered_resume for section in SKILL_SECTIONS):
        suggestions.append("Create a dedicated technical skills section to improve ATS parsing and recruiter scanability.")

    if diagnostics["word_count"] < 180:
        suggestions.append("Add one or two more relevant projects or work achievements to make the resume more competitive.")

    if ats_score >= 80 and not suggestions:
        suggestions.append("The resume is already ATS-friendly. Focus on tighter wording and sharper impact metrics to push it even further.")

    return _unique_preserve_order(suggestions)[:5]


def build_summary(
    ats_score: int,
    ats_label: str,
    matched_skills: list[str],
    missing_skills: list[str],
    ats_breakdown: list[dict[str, Any]],
) -> str:
    if ats_score == 0 and not matched_skills and not missing_skills:
        return (
            "Low-confidence analysis: not enough meaningful resume or job-description terms were detected "
            "to compare the documents reliably."
        )

    strongest_section = max(ats_breakdown, key=lambda item: item["percent"])
    weakest_section = min(ats_breakdown, key=lambda item: item["percent"])
    strengths = ", ".join(matched_skills[:4]) if matched_skills else "general keyword alignment"
    gaps = ", ".join(missing_skills[:4]) if missing_skills else "no major skill gaps detected"

    return (
        f"{ats_label} ATS match ({ats_score}/100). Strongest ATS area: {strongest_section['name']}. "
        f"Strongest matched skills: {strengths}. Biggest gap: {weakest_section['name']}. Missing skills: {gaps}."
    )


def build_ats_roadmap(
    ats_score: int,
    ats_breakdown: list[dict[str, Any]],
    missing_skills: list[str],
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    target_score = 90
    gap_to_target = max(0, target_score - ats_score)
    weak_sections = sorted(ats_breakdown, key=lambda item: item["percent"])[:3]

    priority_actions: list[str] = []
    quick_wins: list[str] = []

    for section in weak_sections:
        if section["name"] == "JD Alignment":
            priority_actions.append(
                "Rewrite the headline, summary, and first 3 experience bullets using the exact role language from the job profile."
            )
            quick_wins.append(
                "Add exact phrases like resume parsing, candidate matching, backend services, and recruiter platform if they are accurate."
            )
        elif section["name"] == "Skills Coverage":
            if missing_skills:
                priority_actions.append(
                    "Add proof-backed mentions of "
                    + ", ".join(missing_skills[:5])
                    + " in skills and experience bullets where accurate."
                )
                quick_wins.append(
                    "Turn missing skills into evidence-based bullets instead of listing them without context."
                )
        elif section["name"] == "ATS Format":
            priority_actions.append(
                "Use standard ATS sections: Professional Summary, Core Skills, Professional Experience, Projects, and Education."
            )
            if not diagnostics["has_phone"] or not diagnostics["has_email"]:
                quick_wins.append("Ensure the resume header includes both a working email and phone number.")
        elif section["name"] == "Content Impact":
            priority_actions.append(
                "Replace task-only bullets with quantified achievements using numbers, percentages, scope, or time saved."
            )
            quick_wins.append("Add at least 2 more impact bullets with measurable outcomes.")
        elif section["name"] == "Resume Completeness":
            priority_actions.append(
                "Add missing sections such as Projects or Education and make the resume feel complete but concise."
            )
            quick_wins.append("Add one highly relevant project that mirrors the target role responsibilities.")

    if missing_skills:
        quick_wins.append("Top missing skills to validate and add: " + ", ".join(missing_skills[:5]) + ".")

    if gap_to_target == 0:
        priority_actions = ["Your resume is already in a 90+ ATS range. Focus on accuracy, clarity, and impact polishing."]
        quick_wins = ["Review the draft carefully and remove anything that is not fully true before sending it."]

    return {
        "target_score": target_score,
        "current_score": ats_score,
        "gap_to_target": gap_to_target,
        "priority_actions": _unique_preserve_order(priority_actions)[:4],
        "quick_wins": _unique_preserve_order(quick_wins)[:4],
    }


def maybe_generate_openai_feedback(
    resume_text: str,
    job_description: str,
    matched_skills: list[str],
    missing_skills: list[str],
) -> dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return {
            "enabled": False,
            "provider": "heuristic",
            "message": "Optional LLM feedback is available if you set OPENAI_API_KEY.",
            "suggestions": [],
        }

    try:
        from openai import OpenAI
    except ImportError:
        return {
            "enabled": False,
            "provider": "heuristic",
            "message": "Install the openai package to enable optional LLM feedback.",
            "suggestions": [],
        }

    client = OpenAI(api_key=api_key)
    prompt = {
        "resume_excerpt": resume_text[:3000],
        "job_description_excerpt": job_description[:3000],
        "matched_skills": matched_skills[:10],
        "missing_skills": missing_skills[:10],
        "task": (
            "Return JSON only with keys summary and suggestions. "
            "The suggestions value must be an array of up to 4 concise bullet-ready strings."
        ),
    }

    try:
        response = client.responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            input=[
                {
                    "role": "system",
                    "content": (
                        "You are a resume reviewer. Return valid JSON only. "
                        "Keep the feedback concise and actionable."
                    ),
                },
                {"role": "user", "content": json.dumps(prompt)},
            ],
            max_output_tokens=300,
        )
        payload = json.loads(response.output_text)
        suggestions = payload.get("suggestions", [])
        if not isinstance(suggestions, list):
            suggestions = []
        return {
            "enabled": True,
            "provider": "openai",
            "message": payload.get("summary", "Advanced feedback generated with OpenAI."),
            "suggestions": [str(item).strip() for item in suggestions if str(item).strip()][:4],
        }
    except Exception as exc:  # pragma: no cover - depends on optional external API
        return {
            "enabled": False,
            "provider": "heuristic",
            "message": f"LLM feedback was skipped: {exc}",
            "suggestions": [],
        }


def extract_target_title(job_description: str) -> str:
    normalized_text = re.sub(r"\s+", " ", job_description).strip()
    line_candidates = [line.strip(" -•:\t") for line in job_description.splitlines() if line.strip()]
    explicit_patterns = [
        r"\b(?:we are hiring|hiring|looking for|seeking)\s+(?:an?|the)?\s*([^.;:\n]{4,80})",
        r"\b(?:role|position|title)\s*[:\-]\s*([^.;:\n]{4,80})",
    ]

    for pattern in explicit_patterns:
        match = re.search(pattern, normalized_text, flags=re.IGNORECASE)
        if match:
            candidate = _clean_title_candidate(match.group(1))
            if candidate:
                return candidate

    title_word_pattern = (
        r"((?:Senior|Junior|Lead|Associate|Principal|Staff|Entry[- ]Level|Full[- ]Stack|Frontend|Front[- ]End|"
        r"Backend|Back[- ]End|Software|Application|Cloud|DevOps|Data|ML|AI|Platform|QA|Test|Support|Systems|"
        r"Business|Security|Product|Mobile|Web|Site Reliability|SRE|Solutions|Java|Python|React|Node(?:\.js)?)"
        r"(?:\s+[A-Za-z0-9.+#/&()-]+){0,4}\s+"
        r"(?:Engineer|Developer|Analyst|Specialist|Administrator|Consultant|Intern|Manager|Architect|Associate))"
    )
    title_matches = re.findall(title_word_pattern, normalized_text, flags=re.IGNORECASE)
    if title_matches:
        return _prettify_term(_clean_title_candidate(title_matches[0]))

    for line in line_candidates[:6]:
        candidate = _clean_title_candidate(line)
        if candidate and _looks_like_role_title(candidate):
            return _prettify_term(candidate)

    if line_candidates:
        return _prettify_term(line_candidates[0][:60])
    return "Target Role"


def _clean_title_candidate(value: str) -> str:
    candidate = value.strip(" .:-")
    candidate = re.split(r"\b(?:with|who|to|for|responsible|required|preferred)\b", candidate, maxsplit=1)[0]
    candidate = re.split(r"[|/]", candidate, maxsplit=1)[0]
    candidate = re.sub(r"\s+", " ", candidate).strip(" .:-")
    return candidate


def _looks_like_role_title(value: str) -> bool:
    lowered = value.lower()
    return bool(
        re.search(
            r"\b(engineer|developer|analyst|specialist|administrator|consultant|intern|manager|architect|associate)\b",
            lowered,
        )
    )


def _score_ats_format(diagnostics: dict[str, Any]) -> float:
    score = 0
    if diagnostics["has_email"]:
        score += 20
    if diagnostics["has_phone"]:
        score += 15
    if diagnostics["has_linkedin"] or diagnostics["has_github"]:
        score += 10
    if diagnostics["has_summary"]:
        score += 10
    if diagnostics["has_skills_section"]:
        score += 15
    if diagnostics["has_experience_section"]:
        score += 20
    if diagnostics["bullet_line_count"] >= 3:
        score += 10
    if diagnostics["table_like_markers"] <= 3:
        score += 10
    return _clamp_pct(score)


def _score_content_impact(diagnostics: dict[str, Any]) -> float:
    quant_count = diagnostics["quantified_points"]
    if quant_count >= 6:
        quant_score = 50
    elif quant_count >= 4:
        quant_score = 40
    elif quant_count >= 2:
        quant_score = 28
    elif quant_count >= 1:
        quant_score = 15
    else:
        quant_score = 0

    verb_hits = diagnostics["action_verb_hits"]
    if verb_hits >= 8:
        verb_score = 30
    elif verb_hits >= 5:
        verb_score = 22
    elif verb_hits >= 3:
        verb_score = 15
    elif verb_hits >= 1:
        verb_score = 8
    else:
        verb_score = 0

    bullet_count = diagnostics["bullet_line_count"]
    if bullet_count >= 8:
        structure_score = 20
    elif bullet_count >= 5:
        structure_score = 15
    elif bullet_count >= 3:
        structure_score = 10
    elif bullet_count >= 1:
        structure_score = 5
    else:
        structure_score = 0

    return _clamp_pct(quant_score + verb_score + structure_score)


def _score_completeness(diagnostics: dict[str, Any]) -> float:
    word_count = diagnostics["word_count"]
    if 250 <= word_count <= 900:
        word_score = 30
    elif 180 <= word_count < 250 or 900 < word_count <= 1100:
        word_score = 24
    elif 120 <= word_count < 180:
        word_score = 14
    elif word_count > 0:
        word_score = 6
    else:
        word_score = 0

    score = word_score
    if diagnostics["has_experience_section"]:
        score += 20
    if diagnostics["has_education_section"]:
        score += 15
    if diagnostics["has_projects_section"]:
        score += 10
    if diagnostics["has_skills_section"]:
        score += 15
    if diagnostics["has_summary"]:
        score += 10
    return _clamp_pct(score)


def _build_alignment_note(similarity_score: float, keyword_overlap_score: float, title_alignment_score: float) -> str:
    return (
        f"Semantic similarity {round(similarity_score)}%, keyword overlap {round(keyword_overlap_score)}%, "
        f"headline/title relevance {round(title_alignment_score)}%."
    )


def _build_skill_note(matched_skills: list[str], missing_skills: list[str]) -> str:
    if missing_skills:
        return (
            f"Matched {len(matched_skills)} priority skills. Missing examples include "
            + ", ".join(missing_skills[:4])
            + "."
        )
    return f"Matched {len(matched_skills)} priority skills with no major skill gaps detected."


def _build_format_note(diagnostics: dict[str, Any]) -> str:
    checks = []
    checks.append("email" if diagnostics["has_email"] else "missing email")
    checks.append("phone" if diagnostics["has_phone"] else "missing phone")
    checks.append("summary" if diagnostics["has_summary"] else "missing summary")
    checks.append("skills section" if diagnostics["has_skills_section"] else "missing skills section")
    checks.append("experience section" if diagnostics["has_experience_section"] else "missing experience section")
    return "ATS checks: " + ", ".join(checks) + "."


def _build_content_note(diagnostics: dict[str, Any]) -> str:
    return (
        f"{diagnostics['quantified_points']} quantified achievements, "
        f"{diagnostics['action_verb_hits']} action-oriented lines, "
        f"{diagnostics['bullet_line_count']} bullet lines detected."
    )


def _build_completeness_note(diagnostics: dict[str, Any]) -> str:
    return (
        f"{diagnostics['word_count']} words with "
        f"{'education' if diagnostics['has_education_section'] else 'no education'} and "
        f"{'projects' if diagnostics['has_projects_section'] else 'no projects'} sections detected."
    )


def _top_keywords(feature_names, weights, limit: int) -> list[str]:
    ranked_pairs = sorted(
        zip(feature_names, weights, strict=False),
        key=lambda item: item[1],
        reverse=True,
    )
    return [term for term, weight in ranked_pairs if weight > 0][:limit]


def _normalize_term(term: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", term.lower())


def _prettify_term(term: str) -> str:
    cleaned = term.replace("-", " ").strip(" .:-")
    return " ".join(word.capitalize() for word in cleaned.split())


def _clamp_pct(value: float) -> float:
    return round(max(0.0, min(100.0, value)), 2)


def _unique_preserve_order(items: list[str]) -> list[str]:
    seen = set()
    result = []
    for item in items:
        normalized = item.strip()
        if not normalized:
            continue
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(normalized)
    return result
