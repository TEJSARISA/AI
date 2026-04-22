from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.wsgi import WSGIMiddleware

from ats_api.models import AtsScoreRequest, AtsScoreResponse, BreakdownModel, HealthResponse
from ats_api.nlp import load_sentence_encoder, load_spacy_runtime
from ats_api.service import AtsService
from resume_analyzer_web import app as resume_ui_app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("ats_api")

@asynccontextmanager
async def lifespan(_app: FastAPI):
    _spacy_runtime, parsing_provider = load_spacy_runtime()
    _encoder, semantic_provider = load_sentence_encoder()
    logger.info(
        "ATS API startup complete",
        extra={
            "semantic_provider": semantic_provider,
            "parsing_provider": parsing_provider,
        },
    )
    yield

app = FastAPI(
    title="ATS Scoring Engine API",
    description=(
        "Production-ready ATS scoring API with semantic similarity, skill coverage, "
        "experience relevance, role alignment, keyword optimization, ATS compliance, and impact scoring."
    ),
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = AtsService()


@app.get("/meta", tags=["meta"])
async def root() -> dict[str, str]:
    return {
        "service": "ATS Scoring Engine API",
        "ui": "/",
        "docs": "/docs",
        "health": "/health",
        "score_endpoint": "/api/v1/ats/score",
    }


@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    _spacy_runtime, parsing_provider = load_spacy_runtime()
    _encoder, semantic_provider = load_sentence_encoder()
    return HealthResponse(
        status="ok",
        service="ATS Scoring Engine API",
        version=app.version,
        semantic_provider=semantic_provider,
        parsing_provider=parsing_provider,
    )


@app.post("/api/v1/ats/score", response_model=AtsScoreResponse, tags=["scoring"])
async def score_resume(payload: AtsScoreRequest) -> AtsScoreResponse:
    try:
        result = service.score_resume(
            resume_text=payload.resume_text,
            job_description=payload.job_description,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive API guard
        logger.exception("Unhandled ATS scoring failure")
        raise HTTPException(status_code=500, detail="ATS scoring failed unexpectedly.") from exc

    return AtsScoreResponse(
        ats_score=int(result["ats_score"]),
        match_level=str(result["match_level"]),
        confidence=str(result["confidence"]),
        breakdown=BreakdownModel(**result["breakdown"]),
        missing_skills=list(result["missing_skills"]),
        strengths=list(result["strengths"]),
        improvements=list(result["improvements"]),
    )


app.mount("/", WSGIMiddleware(resume_ui_app))
