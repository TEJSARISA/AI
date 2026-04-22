from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class AtsScoreRequest(BaseModel):
    resume_text: str = Field(..., min_length=20, description="Plain text resume content")
    job_description: str = Field(..., min_length=20, description="Target job description")

    @field_validator("resume_text", "job_description")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 20:
            raise ValueError("Input text must contain at least 20 meaningful characters.")
        return cleaned


class BreakdownModel(BaseModel):
    semantic: int
    skills: int
    experience: int
    role_alignment: int
    keywords: int
    ats_compliance: int
    impact: int


class AtsScoreResponse(BaseModel):
    ats_score: int = Field(..., ge=0, le=100)
    match_level: Literal["Weak", "Medium", "Strong"]
    confidence: Literal["Low", "Medium", "High"]
    breakdown: BreakdownModel
    missing_skills: list[str]
    strengths: list[str]
    improvements: list[str]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    version: str
    semantic_provider: str
    parsing_provider: str

