from __future__ import annotations

from ats_api.scoring import AtsScoringEngine


class AtsService:
    def __init__(self) -> None:
        self.engine = AtsScoringEngine()

    def score_resume(self, resume_text: str, job_description: str) -> dict[str, object]:
        return self.engine.score(resume_text=resume_text, job_description=job_description)

