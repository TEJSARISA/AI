from __future__ import annotations

import base64
import re
from pathlib import Path

from flask import Flask, jsonify, make_response, render_template, request

from ats_api.parsers import ParsedDocument, parse_document
from ats_api.service import AtsService
from utils.improver import generate_tailored_resume
from utils.parser import DEFAULT_LAYOUT_PROFILE, extract_resume_document, read_text_file
from utils.pdf_export import resume_text_to_pdf_bytes

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_RESUME_PATH = BASE_DIR / "sample_data" / "sample_resume.txt"
SAMPLE_JOB_DESCRIPTION_PATH = BASE_DIR / "sample_data" / "sample_job_description.txt"
ATS_SERVICE = AtsService()
BREAKDOWN_METADATA = [
    ("semantic", "Semantic Match", 30),
    ("skills", "Skill Coverage", 20),
    ("experience", "Experience Relevance", 15),
    ("role_alignment", "Role Alignment", 10),
    ("keywords", "Keyword Optimization", 10),
    ("ats_compliance", "ATS Compliance", 10),
    ("impact", "Achievement Impact", 5),
]

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/sample-data")
def sample_data():
    return jsonify(
        {
            "resume_text": read_text_file(SAMPLE_RESUME_PATH),
            "job_description": read_text_file(SAMPLE_JOB_DESCRIPTION_PATH),
        }
    )


@app.post("/analyze")
def analyze():
    job_description = request.form.get("job_description", "").strip()
    resume_text = request.form.get("resume_text", "").strip()
    resume_file = request.files.get("resume")
    allow_resume_rewrite = request.form.get("allow_resume_rewrite") == "on"
    source_layout_profile = dict(DEFAULT_LAYOUT_PROFILE)

    if not job_description:
        return jsonify({"error": "Paste a job description before running the analysis."}), 400

    extracted_resume = resume_text
    source_name = "Pasted resume text"

    if resume_file and resume_file.filename:
        try:
            resume_document = extract_resume_document(resume_file)
            extracted_resume = str(resume_document["text"])
            source_layout_profile = dict(resume_document.get("layout_profile") or DEFAULT_LAYOUT_PROFILE)
            source_name = resume_file.filename
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        if not extracted_resume:
            return jsonify(
                {
                    "error": (
                        "No readable text was found in the uploaded resume. "
                        "Try a text-based PDF/TXT file or paste your resume text."
                    )
                }
            ), 400

    if not extracted_resume:
        return jsonify({"error": "Upload a resume PDF/TXT file or paste resume text."}), 400

    analysis = _build_ui_analysis(extracted_resume, job_description)

    analysis["source_name"] = source_name
    analysis["resume_preview"] = extracted_resume[:1200]
    analysis["ats_score_before"] = analysis["resume_score"]
    analysis["ats_score_after"] = None
    analysis["score_improvement"] = 0
    analysis["improved_resume"] = None
    analysis["ats_roadmap"] = _build_ui_roadmap(
        ats_score=analysis["ats_score"],
        breakdown=analysis["ats_breakdown"],
        missing_skills=analysis["missing_skills"],
        improvements=analysis["suggestions"],
    )

    if allow_resume_rewrite:
        improved_resume = generate_tailored_resume(
            resume_text=extracted_resume,
            job_description=job_description,
            source_name=source_name,
            matched_skills=analysis["matched_skills"],
            missing_skills=analysis["missing_skills"],
            job_keywords=analysis["job_keywords"],
        )
        improved_analysis = _build_ui_analysis(improved_resume["text"], job_description)

        analysis["ats_score_after"] = improved_analysis["resume_score"]
        analysis["score_improvement"] = improved_analysis["resume_score"] - analysis["resume_score"]
        analysis["match_level_after"] = improved_analysis["match_level"]
        analysis["improved_resume"] = {
            "text": improved_resume["text"],
            "filename": improved_resume["filename"],
            "pdf_filename": f"{improved_resume['filename']}.pdf",
            "provider": improved_resume["provider"],
            "pdf_style": source_layout_profile,
            "preview": improved_resume["text"][:1500],
            "summary": improved_analysis["summary"],
            "suggestions": improved_analysis["suggestions"],
        }
        analysis["ats_roadmap"] = improved_analysis["ats_roadmap"]

    return jsonify(analysis)


@app.post("/download-resume-pdf")
def download_resume_pdf():
    payload = request.get_json(silent=True) or {}
    resume_text = str(payload.get("text", "")).strip()
    filename = str(payload.get("filename", "tailored_resume")).strip() or "tailored_resume"
    pdf_style = payload.get("pdf_style")
    source_pdf_base64 = str(payload.get("source_pdf_base64", "")).strip()
    strict_format_mode = bool(payload.get("strict_format_mode"))

    if strict_format_mode and source_pdf_base64:
        try:
            pdf_bytes = base64.b64decode(source_pdf_base64)
        except Exception:
            return jsonify({"error": "The original PDF could not be restored for download."}), 400

        response = make_response(pdf_bytes)
        response.headers["Content-Type"] = "application/pdf"
        response.headers["Content-Disposition"] = f'attachment; filename="{filename}.pdf"'
        return response

    if not resume_text:
        return jsonify({"error": "No resume content was provided for PDF download."}), 400

    try:
        pdf_bytes = resume_text_to_pdf_bytes(resume_text, title=filename, layout_profile=pdf_style)
    except Exception:
        return jsonify(
            {
                "error": (
                    "We could not generate the PDF for this resume yet. "
                    "Please try again after removing unusual characters."
                )
            }
        ), 500

    response = make_response(pdf_bytes)
    response.headers["Content-Type"] = "application/pdf"
    response.headers["Content-Disposition"] = f'attachment; filename="{filename}.pdf"'
    return response


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "The uploaded file is too large. Please keep it under 4 MB."}), 413


def _build_download_stem(source_name: str) -> str:
    stem = Path(source_name).stem.strip() or "resume"
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_") or "resume"
    return f"{safe_stem}_tailored_resume"


def _build_ui_analysis(resume_text: str, job_description: str) -> dict[str, object]:
    parsed_resume = parse_document(resume_text, is_job_description=False)
    parsed_job = parse_document(job_description, is_job_description=True)

    if _is_low_signal(parsed_resume, parsed_job):
        zero_breakdown = [
            {
                "name": name,
                "percent": 0,
                "score": 0.0,
                "max_score": weight,
                "note": "Not enough meaningful resume and job-profile content was detected to score this category reliably.",
            }
            for _key, name, weight in BREAKDOWN_METADATA
        ]
        roadmap = _build_ui_roadmap(0, zero_breakdown, [], ["Add clearer, role-specific resume content before scoring again."])
        return {
            "resume_score": 0,
            "ats_score": 0,
            "ats_label": "Weak",
            "match_level": "Weak",
            "confidence": "Low",
            "skill_match_percentage": 0,
            "matched_skills": [],
            "missing_skills": [],
            "resume_keywords": [],
            "job_keywords": [],
            "suggestions": [
                "Not enough meaningful text was detected to score the resume reliably. Add clearer skills, experience, and role-specific content."
            ],
            "summary": (
                "Low-confidence analysis: not enough meaningful resume or job-profile content was detected "
                "to compare the documents reliably."
            ),
            "ats_breakdown": zero_breakdown,
            "ats_roadmap": roadmap,
            "strengths": [],
            "diagnostics": _build_diagnostics(parsed_resume),
        }

    score_result = ATS_SERVICE.score_resume(resume_text=resume_text, job_description=job_description)
    matched_skills = sorted(set(parsed_resume.skills) & set(parsed_job.skills))
    missing_skills = sorted(set(parsed_job.skills) - set(parsed_resume.skills))
    skill_match_percentage = round((len(matched_skills) / max(len(parsed_job.skills), 1)) * 100, 2)
    ats_breakdown = _build_breakdown(score_result, parsed_resume, parsed_job, matched_skills, missing_skills)
    improvements = list(score_result["improvements"])
    summary = _build_summary(score_result, ats_breakdown, matched_skills, missing_skills)
    roadmap = _build_ui_roadmap(
        int(score_result["ats_score"]),
        ats_breakdown,
        missing_skills,
        improvements,
    )

    return {
        "resume_score": int(score_result["ats_score"]),
        "ats_score": int(score_result["ats_score"]),
        "ats_label": str(score_result["match_level"]),
        "match_level": str(score_result["match_level"]),
        "confidence": str(score_result["confidence"]),
        "skill_match_percentage": skill_match_percentage,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "resume_keywords": parsed_resume.keywords,
        "job_keywords": parsed_job.keywords,
        "suggestions": improvements,
        "summary": summary,
        "ats_breakdown": ats_breakdown,
        "ats_roadmap": roadmap,
        "strengths": list(score_result["strengths"]),
        "diagnostics": _build_diagnostics(parsed_resume),
    }


def _build_breakdown(
    score_result: dict[str, object],
    parsed_resume: ParsedDocument,
    parsed_job: ParsedDocument,
    matched_skills: list[str],
    missing_skills: list[str],
) -> list[dict[str, object]]:
    breakdown_values = score_result["breakdown"]
    keyword_hits = sum(
        1 for keyword in parsed_job.keywords[:12] if normalize_for_match(keyword) in parsed_resume.normalized_text
    )
    job_keyword_count = max(1, len(parsed_job.keywords[:12]))
    sections_present = [section.title() for section in ("skills", "experience", "education", "projects") if section in parsed_resume.sections]
    action_bullets = sum(1 for bullet in parsed_resume.bullets if re.search(r"\b(increased|reduced|improved|built|developed|implemented|optimized|automated)\b", bullet, flags=re.IGNORECASE))
    metric_bullets = sum(1 for bullet in parsed_resume.bullets if re.search(r"\b\d+(?:\.\d+)?%?\b", bullet))

    notes = {
        "semantic": f"Semantic similarity score using the ATS engine runtime. Confidence: {score_result['confidence']}.",
        "skills": (
            f"Matched {len(matched_skills)} of {max(1, len(parsed_job.skills))} target skills."
            + (f" Missing: {', '.join(missing_skills[:4])}." if missing_skills else " No major skill gaps detected.")
        ),
        "experience": (
            f"Detected about {parsed_resume.years_of_experience:.1f} years of experience"
            + (
                f" against a {parsed_job.required_years:.1f}+ year target."
                if parsed_job.required_years is not None
                else " with relevant experience/project sections considered."
            )
        ),
        "role_alignment": (
            f"Resume roles: {', '.join(parsed_resume.role_targets[:2]) or 'not explicit'}; "
            f"job targets: {', '.join(parsed_job.role_targets[:2]) or 'not explicit'}."
        ),
        "keywords": f"Matched {keyword_hits} of {job_keyword_count} high-value job keywords without obvious stuffing.",
        "ats_compliance": f"Detected ATS-friendly sections: {', '.join(sections_present) or 'none'}.",
        "impact": f"Detected {action_bullets} action-focused bullets and {metric_bullets} measurable bullets.",
    }

    breakdown = []
    for key, name, weight in BREAKDOWN_METADATA:
        percent = int(breakdown_values[key])
        breakdown.append(
            {
                "name": name,
                "percent": percent,
                "score": round((percent / 100) * weight, 1),
                "max_score": weight,
                "note": notes[key],
            }
        )
    return breakdown


def _build_summary(
    score_result: dict[str, object],
    breakdown: list[dict[str, object]],
    matched_skills: list[str],
    missing_skills: list[str],
) -> str:
    strongest = max(breakdown, key=lambda item: item["percent"])
    weakest = min(breakdown, key=lambda item: item["percent"])
    strengths = ", ".join(matched_skills[:4]) if matched_skills else "limited skill overlap"
    gaps = ", ".join(missing_skills[:4]) if missing_skills else "no major missing skills detected"
    return (
        f"{score_result['match_level']} ATS match ({score_result['ats_score']}/100) with {score_result['confidence']} confidence. "
        f"Strongest factor: {strongest['name']}. Biggest gap: {weakest['name']}. "
        f"Best matched skills: {strengths}. Missing skills: {gaps}."
    )


def _build_ui_roadmap(
    ats_score: int,
    breakdown: list[dict[str, object]],
    missing_skills: list[str],
    improvements: list[str],
) -> dict[str, object]:
    target_score = 90
    gap_to_target = max(0, target_score - ats_score)
    weak_sections = [item["name"] for item in sorted(breakdown, key=lambda item: item["percent"])[:3]]
    quick_wins = []

    if missing_skills:
        quick_wins.append("Validate and add missing skills where accurate: " + ", ".join(missing_skills[:5]) + ".")

    section_win_map = {
        "Semantic Match": "Move the most job-relevant experience into the top half of the resume.",
        "Skill Coverage": "Add proof-backed skill mentions in both the skills section and experience bullets.",
        "Experience Relevance": "Clarify relevant years, projects, and domain experience.",
        "Role Alignment": "Align the headline or summary with the target role family.",
        "Keyword Optimization": "Mirror exact job-description terminology naturally across recent bullets.",
        "ATS Compliance": "Use standard section names and simple formatting for ATS parsing.",
        "Achievement Impact": "Add measurable outcomes with percentages, scale, or time saved.",
    }
    for section_name in weak_sections:
        if section_name in section_win_map:
            quick_wins.append(section_win_map[section_name])

    if gap_to_target == 0:
        improvements = ["This resume already sits in the 90+ target range. Focus on truthfulness, polish, and tighter wording."]
        quick_wins = ["Final-review the resume and remove anything you cannot confidently defend in an interview."]

    return {
        "current_score": ats_score,
        "target_score": target_score,
        "gap_to_target": gap_to_target,
        "priority_actions": improvements[:4],
        "quick_wins": quick_wins[:4],
    }


def _build_diagnostics(parsed_resume: ParsedDocument) -> dict[str, object]:
    return {
        "word_count": parsed_resume.word_count,
        "has_summary": "summary" in parsed_resume.sections,
        "has_skills_section": "skills" in parsed_resume.sections,
        "has_experience_section": "experience" in parsed_resume.sections,
        "has_projects_section": "projects" in parsed_resume.sections,
        "has_education_section": "education" in parsed_resume.sections,
        "bullet_line_count": len(parsed_resume.bullets),
    }


def _is_low_signal(parsed_resume: ParsedDocument, parsed_job: ParsedDocument) -> bool:
    return (
        parsed_resume.word_count < 8
        and parsed_job.word_count < 8
        and not parsed_resume.skills
        and not parsed_job.skills
        and not parsed_resume.keywords
        and not parsed_job.keywords
    )


def normalize_for_match(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()
