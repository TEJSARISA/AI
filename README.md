# AI Resume Analyzer and ATS Scoring Engine

A production-style web application that analyzes a resume against a target job description and returns an explainable ATS score, skill match insights, missing skills, improvement suggestions, and a downloadable tailored resume draft.

The project combines a clean Flask-based user interface with a FastAPI ATS scoring engine. It is designed to simulate real-world Applicant Tracking System behavior using semantic matching, skill coverage, keyword optimization, ATS compliance checks, experience relevance, and achievement-impact analysis.

## Live Workflow

1. Upload a resume in PDF or TXT format.
2. Paste a target job profile or job description.
3. Click **Analyze Resume**.
4. Review ATS score, matched skills, missing skills, breakdown, and improvement roadmap.
5. Optionally allow the app to generate a tailored resume draft with job-matching details and keywords.
6. Download the tailored resume as a PDF.

## Key Features

- Resume upload with PDF/TXT parsing
- Job description input and comparison
- ATS score from 0 to 100
- Match level classification: Weak, Medium, Strong
- Skill match percentage
- Matching skills and missing skills detection
- Seven-factor ATS score breakdown
- Roadmap to improve toward a 90+ ATS score
- Tailored resume draft generation with user permission
- Downloadable resume PDF output
- FastAPI scoring API with Swagger documentation
- Automated tests for API, resume analysis, PDF generation, and upload flows

## ATS Scoring Model

The ATS score is calculated using a weighted, multi-dimensional model:

| Factor | Weight | Purpose |
| --- | ---: | --- |
| Semantic Similarity | 30% | Measures meaning-level similarity between resume and job description |
| Skill Coverage | 20% | Checks how many job-required skills are present in the resume |
| Experience Relevance | 15% | Evaluates relevant experience, years, projects, and domain fit |
| Role Alignment | 10% | Checks whether the resume language matches the target role |
| Keyword Optimization | 10% | Measures natural use of important job-description keywords |
| ATS Compliance | 10% | Checks standard sections and parse-friendly formatting |
| Achievement Impact | 5% | Detects action verbs and measurable achievements |

## Tech Stack

### Frontend

- HTML
- CSS
- JavaScript
- Card-based responsive dashboard

### Backend

- Python
- Flask for the web UI workflow
- FastAPI for the production-style ATS scoring API

### AI / NLP / Parsing

- PyPDF2 for PDF text extraction
- scikit-learn for TF-IDF and cosine similarity fallback
- sentence-transformers-ready semantic matching design
- spaCy-ready parsing design
- Regex and custom ontology-based skill normalization

### Testing

- pytest
- FastAPI TestClient
- Flask test client

## Project Structure

```text
.
├── app.py                         # Flask launcher with browser-safe port handling
├── resume_analyzer_web.py          # Main Flask UI routes and analysis workflow
├── requirements.txt                # Python dependencies
├── README_ATS_API.md               # API-specific documentation
├── README_RESUME_ANALYZER.md       # UI-specific documentation
├── AI_Resume_Analyzer_ATS_Project_Report.docx
├── ats_api/
│   ├── main.py                     # FastAPI app and API routes
│   ├── models.py                   # Request/response schemas
│   ├── scoring.py                  # ATS scoring engine
│   ├── parsers.py                  # Resume and job description parsing
│   ├── nlp.py                      # NLP runtime and similarity utilities
│   ├── ontology.py                 # Skill and role normalization
│   └── service.py                  # Scoring service wrapper
├── utils/
│   ├── analyzer.py                 # Resume analysis helpers
│   ├── parser.py                   # PDF/TXT resume parsing
│   ├── improver.py                 # Tailored resume draft generation
│   └── pdf_export.py               # PDF output generation
├── templates/
│   └── index.html                  # Main UI template
├── static/
│   ├── style.css                   # Website styling
│   └── app.js                      # Frontend behavior
├── sample_data/
│   ├── sample_resume.txt
│   └── sample_job_description.txt
└── tests/
    ├── test_ats_api.py
    └── test_resume_analyzer.py
```

## Installation

Clone the repository:

```bash
git clone https://github.com/TEJSARISA/AI.git
cd AI
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Web App

Start the Flask web application:

```bash
python3 app.py
```

Then open the URL shown in the terminal. The launcher automatically avoids browser-blocked ports.

## Running the Combined UI + API Server

Start the FastAPI server:

```bash
uvicorn ats_api.main:app --host 127.0.0.1 --port 8000
```

Open the web UI:

```text
http://127.0.0.1:8000/
```

Open Swagger API documentation:

```text
http://127.0.0.1:8000/docs
```

## API Usage

Endpoint:

```http
POST /api/v1/ats/score
```

Example request:

```json
{
  "resume_text": "Python backend engineer with FastAPI, PostgreSQL, Docker, Git, CI/CD, and testing experience.",
  "job_description": "We are hiring a Backend Engineer with Python, FastAPI, PostgreSQL, Docker, Git, CI/CD, and testing experience."
}
```

Example response:

```json
{
  "ats_score": 76,
  "match_level": "Medium",
  "confidence": "High",
  "breakdown": {
    "semantic": 72,
    "skills": 85,
    "experience": 70,
    "role_alignment": 80,
    "keywords": 68,
    "ats_compliance": 75,
    "impact": 55
  },
  "missing_skills": [],
  "strengths": ["Good skill coverage across Python, FastAPI, PostgreSQL, Docker."],
  "improvements": ["Add more measurable achievements with percentages or business impact."]
}
```

## Testing

Run the test suite:

```bash
python3 -m pytest -q
```

Focused project tests:

```bash
python3 -m pytest -q tests/test_ats_api.py tests/test_resume_analyzer.py
```

## Resume Tailoring Behavior

The app does not blindly add fake skills. When the user gives permission to generate a tailored resume draft, the system uses the uploaded resume as the base and adds job-profile-aligned details only where they are supported by the resume content.

The tailored draft can include:

- Matched job-profile keywords in the summary
- Role-focused details in experience or project sections
- Reordered skills based on the target job description
- Improved ATS-friendly structure

## Match Level Logic

| Score Range | Match Level |
| --- | --- |
| 80-100 | Strong |
| 60-79 | Medium |
| 0-59 | Weak |

## Future Enhancements

- OpenAI or LLM-based resume rewrite with stricter user approval
- Login system and user history
- Database storage for analysis reports
- Recruiter dashboard for comparing multiple resumes
- Advanced PDF template preservation
- Cloud deployment with monitoring and authentication
- More detailed skill ontology for domain-specific scoring

## Author

**Sarisa Sai Tejesh**

- GitHub: [TEJSARISA](https://github.com/TEJSARISA)
- LinkedIn: [tejesh-sarisa](https://www.linkedin.com/in/tejesh-sarisa/)

## License

This project is created for academic and portfolio purposes. Add a license file before using it for commercial distribution.
