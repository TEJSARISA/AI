import sys
import unittest
from io import BytesIO
from pathlib import Path

from PyPDF2 import PdfReader
from werkzeug.datastructures import FileStorage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from resume_analyzer_web import app as flask_app
from utils.analyzer import analyze_resume
from utils.pdf_export import resume_text_to_pdf_bytes
from utils.parser import extract_resume_text

SAMPLE_RESUME = (PROJECT_ROOT / "sample_data" / "sample_resume.txt").read_text(encoding="utf-8")
SAMPLE_JOB_DESCRIPTION = (PROJECT_ROOT / "sample_data" / "sample_job_description.txt").read_text(
    encoding="utf-8"
)


class ResumeAnalyzerTests(unittest.TestCase):
    def test_analyze_resume_returns_expected_metrics(self) -> None:
        results = analyze_resume(SAMPLE_RESUME, SAMPLE_JOB_DESCRIPTION)

        self.assertGreater(results["resume_score"], 0)
        self.assertGreaterEqual(results["resume_score"], 50)
        self.assertGreater(results["skill_match_percentage"], 0)
        self.assertIn("Python", results["matched_skills"])
        self.assertIn("AWS", results["missing_skills"])
        self.assertTrue(results["suggestions"])
        self.assertEqual(len(results["ats_breakdown"]), 5)
        self.assertIn(results["ats_label"], {"Excellent", "Strong", "Moderate", "Needs Work"})
        self.assertEqual(results["ats_roadmap"]["target_score"], 90)

    def test_sample_data_endpoint(self) -> None:
        client = flask_app.test_client()
        response = client.get("/sample-data")

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertIn("resume_text", payload)
        self.assertIn("job_description", payload)

    def test_analyze_endpoint_accepts_pasted_resume_text(self) -> None:
        client = flask_app.test_client()
        response = client.post(
            "/analyze",
            data={
                "resume_text": SAMPLE_RESUME,
                "job_description": SAMPLE_JOB_DESCRIPTION,
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertIn("summary", payload)
        self.assertIn("matched_skills", payload)
        self.assertIn("missing_skills", payload)
        self.assertEqual(len(payload["ats_breakdown"]), 7)
        self.assertEqual(payload["ats_breakdown"][0]["name"], "Semantic Match")
        self.assertIn("ats_roadmap", payload)

    def test_analyze_resume_handles_stopword_only_input(self) -> None:
        results = analyze_resume("the and if but", "the and if but")

        self.assertEqual(results["resume_score"], 0)
        self.assertEqual(results["resume_keywords"], [])
        self.assertTrue(results["suggestions"])
        self.assertIn("not enough meaningful text", results["suggestions"][0].lower())

    def test_extract_resume_text_rejects_invalid_pdf(self) -> None:
        uploaded_file = FileStorage(stream=BytesIO(b"not a pdf"), filename="resume.pdf")

        with self.assertRaises(ValueError) as context:
            extract_resume_text(uploaded_file)

        self.assertIn("could not be read", str(context.exception).lower())

    def test_analyze_endpoint_handles_stopword_only_input_without_500(self) -> None:
        client = flask_app.test_client()
        response = client.post(
            "/analyze",
            data={
                "resume_text": "the and if but",
                "job_description": "the and if but",
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["resume_score"], 0)
        self.assertIn("Low-confidence analysis", payload["summary"])

    def test_analyze_endpoint_returns_friendly_error_for_bad_pdf(self) -> None:
        client = flask_app.test_client()
        response = client.post(
            "/analyze",
            data={
                "resume": (BytesIO(b"not a pdf"), "resume.pdf"),
                "job_description": SAMPLE_JOB_DESCRIPTION,
            },
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 400)
        payload = response.get_json()
        self.assertIn("could not be read", payload["error"].lower())

    def test_analyze_endpoint_generates_downloadable_improved_resume_with_permission(self) -> None:
        client = flask_app.test_client()
        response = client.post(
            "/analyze",
            data={
                "resume_text": SAMPLE_RESUME,
                "job_description": SAMPLE_JOB_DESCRIPTION,
                "allow_resume_rewrite": "on",
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertIsNotNone(payload["improved_resume"])
        self.assertIn("filename", payload["improved_resume"])
        self.assertIn("text", payload["improved_resume"])
        self.assertIn("Matched job-profile keywords already reflected in this resume", payload["improved_resume"]["text"])
        self.assertIn("EXPERIENCE", payload["improved_resume"]["text"])
        self.assertNotIn("ROLE ALIGNMENT HIGHLIGHTS", payload["improved_resume"]["text"])
        self.assertIn("pdf_style", payload["improved_resume"])
        self.assertIsNotNone(payload["ats_score_after"])
        self.assertGreaterEqual(payload["ats_score_after"], payload["ats_score_before"])
        self.assertEqual(len(payload["ats_breakdown"]), 7)
        self.assertIn("ats_roadmap", payload)
        self.assertGreaterEqual(payload["ats_score_after"], 60)

    def test_download_resume_pdf_returns_real_pdf(self) -> None:
        client = flask_app.test_client()
        response = client.post(
            "/download-resume-pdf",
            json={
                "text": "Candidate Name\n\nEXPERIENCE\n- Built ATS-friendly resume parser.",
                "filename": "candidate_resume",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Content-Type"], "application/pdf")
        self.assertIn("candidate_resume.pdf", response.headers["Content-Disposition"])
        self.assertTrue(response.data.startswith(b"%PDF-1.4"))

    def test_download_resume_pdf_handles_unicode_resume_text(self) -> None:
        client = flask_app.test_client()
        response = client.post(
            "/download-resume-pdf",
            json={
                "text": (
                    "Candidate Name\n"
                    "PROFESSIONAL SUMMARY\n"
                    "Built ATS‑friendly resumes for recruiter-facing workflows.\n"
                    "SKILLS\n"
                    "Python • Flask • SQL\n"
                ),
                "filename": "unicode_resume",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Content-Type"], "application/pdf")
        self.assertIn("unicode_resume.pdf", response.headers["Content-Disposition"])
        self.assertTrue(response.data.startswith(b"%PDF-1.4"))

    def test_download_resume_pdf_uses_requested_layout_profile(self) -> None:
        client = flask_app.test_client()
        response = client.post(
            "/download-resume-pdf",
            json={
                "text": "Candidate Name\nLinkedIn: https://example.com Email: user@example.com\n\nSKILLS\n• Python, Flask, SQL",
                "filename": "styled_resume",
                "pdf_style": {
                    "page_width": 595.276,
                    "page_height": 841.89,
                    "left_margin": 54.0,
                    "right_margin": 54.0,
                    "top_margin": 780.0,
                    "bottom_margin": 56.0,
                    "name_font_size": 24.0,
                    "contact_font_size": 9.0,
                    "section_font_size": 12.0,
                    "body_font_size": 10.0,
                    "line_height": 12.0,
                    "section_gap": 21.0,
                    "bullet_x": 55.5,
                    "bullet_indent": 64.0,
                },
            },
        )

        self.assertEqual(response.status_code, 200)
        reader = PdfReader(BytesIO(response.data))
        self.assertAlmostEqual(float(reader.pages[0].mediabox[2]), 595.276, places=2)
        self.assertAlmostEqual(float(reader.pages[0].mediabox[3]), 841.89, places=2)

    def test_analyze_pdf_upload_generates_tailored_resume_with_job_keywords(self) -> None:
        client = flask_app.test_client()
        original_bytes = resume_text_to_pdf_bytes(
            (
                "Candidate Name\n"
                "GitHub: https://github.com/example\n"
                "SUMMARY\nBuilt backend services with Python and Git.\n"
                "SKILLS\nPython, Git, SQL\n"
                "EXPERIENCE\n- Built APIs for internal tools.\n"
            )
        )

        analyze_response = client.post(
            "/analyze",
            data={
                "resume": (BytesIO(original_bytes), "candidate.pdf"),
                "job_description": (
                    "We are hiring a software engineer with Python, Git, SQL, testing, "
                    "and backend services experience."
                ),
                "allow_resume_rewrite": "on",
            },
            content_type="multipart/form-data",
        )

        self.assertEqual(analyze_response.status_code, 200)
        payload = analyze_response.get_json()
        self.assertEqual(payload["improved_resume"]["provider"], "heuristic-preserve-style")
        self.assertNotIn("strict_format_mode", payload["improved_resume"])
        self.assertIn("Matched job-profile keywords already reflected in this resume", payload["improved_resume"]["text"])
        self.assertIn("Target role focus", payload["improved_resume"]["text"])
        self.assertGreaterEqual(payload["ats_score_after"], payload["ats_score_before"])

        download_response = client.post(
            "/download-resume-pdf",
            json={
                "text": payload["improved_resume"]["text"],
                "filename": payload["improved_resume"]["filename"],
                "pdf_style": payload["improved_resume"]["pdf_style"],
            },
        )

        self.assertEqual(download_response.status_code, 200)
        self.assertEqual(download_response.headers["Content-Type"], "application/pdf")
        self.assertTrue(download_response.data.startswith(b"%PDF-1.4"))


if __name__ == "__main__":
    unittest.main()
