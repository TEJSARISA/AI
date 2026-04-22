# AI Resume Analyzer

A beginner-friendly Flask web app that compares a resume against a job description and shows:

- Resume score out of 100
- Skill match percentage
- Matching and missing skills
- Improvement suggestions
- Keyword overlap and TF-IDF similarity

## Project Structure

```text
app.py
templates/index.html
static/style.css
static/app.js
utils/parser.py
utils/analyzer.py
sample_data/sample_resume.txt
sample_data/sample_job_description.txt
```

## Features

- Upload a resume in PDF or TXT format
- Paste a job description
- Run basic keyword analysis
- Run TF-IDF + cosine similarity analysis
- Show instant results in a dashboard
- Load sample data for a presentation/demo flow
- Optional OpenAI-powered feedback if `OPENAI_API_KEY` is set

## Run Locally

```bash
python3 -m pip install -r requirements.txt
python3 app.py
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000)

Important: open the Flask URL above in your browser. Do not open the root `index.html` file directly, because this project renders through Flask templates.

## Demo Flow

1. Open the app in your browser.
2. Click `Load Sample Data` or upload your own resume.
3. Paste a job description.
4. Click `Analyze Resume`.
5. Review the score, skills, and suggestions cards.

## Optional OpenAI Setup

Set these environment variables if you want the app to add LLM-based suggestions:

```bash
export OPENAI_API_KEY="your_api_key"
export OPENAI_MODEL="gpt-4.1-mini"
```

The app works without these variables by using local NLP logic only.
