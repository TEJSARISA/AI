# ATS Scoring Engine API

FastAPI service for production-style ATS scoring with:

- semantic similarity
- skill coverage
- experience relevance
- role alignment
- keyword optimization
- ATS compliance
- achievement impact

## Run

```bash
python3 -m pip install -r requirements.txt
uvicorn ats_api.main:app --reload --port 8000
```

Open:

- `http://127.0.0.1:8000/docs` for Swagger UI
- `http://127.0.0.1:8000/health` for readiness

## API

### `POST /api/v1/ats/score`

Request:

```json
{
  "resume_text": "Senior Python engineer with FastAPI and AWS experience...",
  "job_description": "We are hiring a backend engineer to build ATS services..."
}
```

Response:

```json
{
  "ats_score": 84,
  "match_level": "Strong",
  "confidence": "Medium",
  "breakdown": {
    "semantic": 82,
    "skills": 88,
    "experience": 79,
    "role_alignment": 85,
    "keywords": 76,
    "ats_compliance": 90,
    "impact": 72
  },
  "missing_skills": ["Kubernetes"],
  "strengths": [
    "Strong semantic alignment with the target job description."
  ],
  "improvements": [
    "Add missing skills from the job description where accurate: Kubernetes."
  ]
}
```

## Runtime behavior

- Uses `sentence-transformers` with `all-MiniLM-L6-v2` when installed.
- Uses `spaCy` parsing when installed.
- Falls back to deterministic local scoring when those packages are not available, so the API remains functional.

## Optional model setup

For best results:

```bash
python3 -m pip install sentence-transformers spacy
python3 -m spacy download en_core_web_sm
```
