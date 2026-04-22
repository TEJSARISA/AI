from __future__ import annotations

from fastapi.testclient import TestClient

from ats_api.main import app
from ats_api.service import AtsService

client = TestClient(app)

STRONG_RESUME = """
Ananya Rao
Senior Python Backend Engineer

SUMMARY
Backend engineer with 5 years of experience building scalable recruiting and workflow platforms.

SKILLS
Python, FastAPI, Flask, PostgreSQL, SQL, Docker, AWS, CI/CD, Git, NLP, Scikit-learn, Testing, Agile

EXPERIENCE
- Built backend services using Python and FastAPI for an applicant tracking platform used by 200+ recruiters.
- Improved resume parsing accuracy by 24% using NLP pipelines and machine learning ranking models.
- Reduced API response time by 37% by optimizing PostgreSQL queries and async workflows.
- Deployed services on AWS with Docker and CI/CD pipelines.

PROJECTS
- Created candidate matching APIs with semantic search and role alignment scoring.

EDUCATION
Bachelor of Technology in Computer Science
"""

MATCHING_JOB = """
We are hiring a Senior Backend Engineer to build an AI-powered ATS platform.

Responsibilities:
- Build backend services using Python and FastAPI.
- Work with PostgreSQL and SQL databases.
- Improve resume parsing, semantic matching, and recruiter workflows.
- Deploy services using AWS, Docker, and CI/CD.
- Collaborate in Agile product teams and write tests.

Requirements:
- 4+ years of experience in backend engineering.
- Strong Python, FastAPI, SQL, PostgreSQL, Git, Testing, NLP, and Scikit-learn experience.
"""

WEAK_RESUME = """
Priya Sharma
Sales Executive

SUMMARY
Retail sales professional with strong communication skills.

EXPERIENCE
- Managed store walkthroughs and handled customer billing.
- Improved monthly upsell numbers in a consumer showroom.

EDUCATION
Bachelor of Commerce
"""


def test_ats_service_scores_strong_match_realistically() -> None:
    service = AtsService()

    result = service.score_resume(STRONG_RESUME, MATCHING_JOB)

    assert result["ats_score"] >= 75
    assert result["match_level"] in {"Medium", "Strong"}
    assert result["breakdown"]["semantic"] >= 45
    assert "Docker" not in result["missing_skills"]
    assert result["strengths"]


def test_ats_service_flags_weak_match_and_missing_skills() -> None:
    service = AtsService()

    result = service.score_resume(WEAK_RESUME, MATCHING_JOB)

    assert result["ats_score"] < 60
    assert result["match_level"] == "Weak"
    assert "Python" in result["missing_skills"]
    assert result["improvements"]


def test_score_endpoint_returns_expected_contract() -> None:
    response = client.post(
        "/api/v1/ats/score",
        json={"resume_text": STRONG_RESUME, "job_description": MATCHING_JOB},
    )

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {
        "ats_score",
        "match_level",
        "confidence",
        "breakdown",
        "missing_skills",
        "strengths",
        "improvements",
    }
    assert set(payload["breakdown"]) == {
        "semantic",
        "skills",
        "experience",
        "role_alignment",
        "keywords",
        "ats_compliance",
        "impact",
    }


def test_health_endpoint_reports_runtime_providers() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "provider" in payload["semantic_provider"] or payload["semantic_provider"]


def test_root_serves_resume_ui() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert "AI Resume Analyzer" in response.text
    assert "Analyze Resume" in response.text


def test_meta_endpoint_still_returns_api_links() -> None:
    response = client.get("/meta")

    assert response.status_code == 200
    payload = response.json()
    assert payload["ui"] == "/"
    assert payload["docs"] == "/docs"
    assert payload["score_endpoint"] == "/api/v1/ats/score"
