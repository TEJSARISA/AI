from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass

from ats_api.nlp import (
    capped_ratio,
    clean_text,
    jaccard_similarity,
    keyword_candidates,
    load_sentence_encoder,
    load_spacy_runtime,
    semantic_similarity_score,
    smooth_density_score,
)
from ats_api.ontology import COMPLEX_FORMATTING_MARKERS, normalize_phrase
from ats_api.parsers import ParsedDocument, parse_document

logger = logging.getLogger("ats_api.engine")

WEIGHTS = {
    "semantic": 0.30,
    "skills": 0.20,
    "experience": 0.15,
    "role_alignment": 0.10,
    "keywords": 0.10,
    "ats_compliance": 0.10,
    "impact": 0.05,
}
ACTION_VERBS = {
    "increased",
    "reduced",
    "improved",
    "optimized",
    "built",
    "developed",
    "designed",
    "delivered",
    "implemented",
    "launched",
    "automated",
    "scaled",
    "boosted",
    "generated",
    "streamlined",
    "led",
}


@dataclass(slots=True)
class ScoreContext:
    resume: ParsedDocument
    job: ParsedDocument
    matched_skills: list[str]
    missing_skills: list[str]
    semantic_provider: str


class AtsScoringEngine:
    def score(self, resume_text: str, job_description: str) -> dict[str, object]:
        resume = parse_document(resume_text, is_job_description=False)
        job = parse_document(job_description, is_job_description=True)

        semantic_score, semantic_provider = semantic_similarity_score(resume.cleaned_text, job.cleaned_text)
        matched_skills, missing_skills = self._match_skills(resume.skills, job.skills)
        context = ScoreContext(
            resume=resume,
            job=job,
            matched_skills=matched_skills,
            missing_skills=missing_skills,
            semantic_provider=semantic_provider,
        )

        module_scores = {
            "semantic": semantic_score,
            "skills": self._score_skill_coverage(context),
            "experience": self._score_experience_relevance(context),
            "role_alignment": self._score_role_alignment(context),
            "keywords": self._score_keyword_optimization(context),
            "ats_compliance": self._score_ats_compliance(context),
            "impact": self._score_achievement_impact(context),
        }

        ats_score = round(sum(module_scores[key] * WEIGHTS[key] for key in WEIGHTS))
        match_level = self._match_level(ats_score)
        confidence = self._confidence_level(context)
        strengths = self._strengths(context, module_scores)
        improvements = self._improvements(context, module_scores)

        logger.info(
            "ATS score computed",
            extra={
                "ats_score": ats_score,
                "match_level": match_level,
                "semantic_provider": semantic_provider,
                "missing_skill_count": len(missing_skills),
            },
        )

        return {
            "ats_score": ats_score,
            "match_level": match_level,
            "confidence": confidence,
            "breakdown": {key: round(value) for key, value in module_scores.items()},
            "missing_skills": missing_skills,
            "strengths": strengths,
            "improvements": improvements,
        }

    def _match_skills(self, resume_skills: list[str], job_skills: list[str]) -> tuple[list[str], list[str]]:
        resume_set = set(resume_skills)
        job_set = set(job_skills)
        matched = sorted(job_set & resume_set)
        missing = sorted(job_set - resume_set)
        return matched, missing

    def _score_skill_coverage(self, context: ScoreContext) -> int:
        if not context.job.skills:
            return 65
        return round(capped_ratio(len(context.matched_skills), len(context.job.skills)) * 100)

    def _score_experience_relevance(self, context: ScoreContext) -> int:
        experience_text = context.resume.experience_text
        presence_score = 100 if context.resume.sections.get("experience") else 70 if experience_text else 20

        required_years = context.job.required_years
        if required_years:
            years_score = round(min(1.0, context.resume.years_of_experience / required_years) * 100)
        else:
            years_score = 90 if context.resume.years_of_experience >= 1 else 45 if experience_text else 10

        domain_terms = {
            normalize_phrase(skill)
            for skill in (context.job.skills + context.job.keywords[:8])
            if len(normalize_phrase(skill)) > 2
        }
        experience_terms = set(keyword_candidates(experience_text, limit=25))
        domain_score = round(jaccard_similarity(domain_terms, experience_terms) * 100) if domain_terms else 60
        return round(presence_score * 0.35 + years_score * 0.40 + domain_score * 0.25)

    def _score_role_alignment(self, context: ScoreContext) -> int:
        if not context.job.role_targets:
            return 70

        resume_roles = {normalize_phrase(role) for role in context.resume.role_targets}
        job_roles = {normalize_phrase(role) for role in context.job.role_targets}

        exact_overlap = resume_roles & job_roles
        if exact_overlap:
            return 100

        resume_tokens = {token for role in resume_roles for token in role.split() if len(token) > 2}
        job_tokens = {token for role in job_roles for token in role.split() if len(token) > 2}
        overlap = jaccard_similarity(resume_tokens, job_tokens)
        if overlap == 0 and context.resume.role_targets:
            return 20
        if overlap == 0:
            return 45
        return round(overlap * 100)

    def _score_keyword_optimization(self, context: ScoreContext) -> int:
        target_keywords = [normalize_phrase(keyword) for keyword in context.job.keywords[:15]]
        if not target_keywords:
            return 60

        resume_text = context.resume.normalized_text
        resume_word_count = max(context.resume.word_count, 1)
        keyword_occurrences = Counter()
        for keyword in target_keywords:
            if not keyword:
                continue
            count = len(re.findall(rf"(?<!\w){re.escape(keyword)}(?!\w)", resume_text))
            if count:
                keyword_occurrences[keyword] = count

        coverage_score = capped_ratio(len(keyword_occurrences), len(target_keywords)) * 100
        density = sum(keyword_occurrences.values()) / resume_word_count
        density_score = smooth_density_score(density)
        stuffing_penalty = 0
        if keyword_occurrences:
            if max(keyword_occurrences.values()) >= 8:
                stuffing_penalty += 15
            if density > 0.12:
                stuffing_penalty += 20

        score = round((coverage_score * 0.7) + (density_score * 0.3) - stuffing_penalty)
        return max(0, min(100, score))

    def _score_ats_compliance(self, context: ScoreContext) -> int:
        sections = context.resume.sections
        score = 0
        if sections.get("experience"):
            score += 25
        if sections.get("skills"):
            score += 20
        if sections.get("education"):
            score += 15
        if sections.get("projects"):
            score += 10
        if context.resume.has_contact:
            score += 10

        normalized = context.resume.normalized_text
        formatting_score = 20
        if "|" in context.resume.raw_text or "\t" in context.resume.raw_text:
            formatting_score -= 8
        marker_hits = sum(1 for marker in COMPLEX_FORMATTING_MARKERS if marker in normalized)
        formatting_score -= marker_hits * 4
        formatting_score = max(0, formatting_score)

        return max(0, min(100, score + formatting_score))

    def _score_achievement_impact(self, context: ScoreContext) -> int:
        content = context.resume.sections.get("experience", "") + "\n" + context.resume.sections.get("projects", "")
        lines = [line.strip(" -•") for line in clean_text(content).splitlines() if line.strip()]
        if not lines:
            return 10

        action_lines = 0
        metric_lines = 0
        combined_lines = 0
        for line in lines:
            lowered = line.lower()
            has_action = any(verb in lowered for verb in ACTION_VERBS)
            has_metric = bool(re.search(r"\b\d+(?:\.\d+)?%?\b|\b(?:million|billion|kpi|roi|mttr)\b", lowered))
            if has_action:
                action_lines += 1
            if has_metric:
                metric_lines += 1
            if has_action and has_metric:
                combined_lines += 1

        score = min(100, (action_lines * 12) + (metric_lines * 15) + (combined_lines * 8))
        return round(score)

    def _match_level(self, score: int) -> str:
        if score >= 80:
            return "Strong"
        if score >= 60:
            return "Medium"
        return "Weak"

    def _confidence_level(self, context: ScoreContext) -> str:
        _spacy_runtime, spacy_provider = load_spacy_runtime()
        _encoder, embedding_provider = load_sentence_encoder()

        minimum_word_count = min(context.resume.word_count, context.job.word_count)
        if minimum_word_count < 60:
            return "Low"
        if spacy_provider.startswith("en_core") and embedding_provider != "tfidf-fallback":
            return "High"
        if minimum_word_count >= 120:
            return "Medium"
        return "Low"

    def _strengths(self, context: ScoreContext, module_scores: dict[str, int]) -> list[str]:
        strengths = []
        if module_scores["semantic"] >= 75:
            strengths.append("Strong semantic alignment with the target job description.")
        if module_scores["skills"] >= 70 and context.matched_skills:
            strengths.append("Good skill coverage across " + ", ".join(context.matched_skills[:5]) + ".")
        if module_scores["experience"] >= 70:
            strengths.append("Relevant experience content is present for the target role.")
        if module_scores["ats_compliance"] >= 80:
            strengths.append("Resume structure is ATS-friendly with standard, parseable sections.")
        if module_scores["impact"] >= 60:
            strengths.append("Experience bullets contain measurable action-oriented achievements.")

        return strengths[:4] or ["Some relevant overlap was detected, but the resume needs stronger alignment."]

    def _improvements(self, context: ScoreContext, module_scores: dict[str, int]) -> list[str]:
        improvements: list[str] = []
        missing_sections = [
            label
            for label in ("skills", "experience", "education", "projects")
            if label not in context.resume.sections
        ]

        if context.missing_skills:
            improvements.append(
                "Add missing skills from the job description where accurate: "
                + ", ".join(context.missing_skills[:6])
                + "."
            )
        if missing_sections:
            improvements.append(
                "Add missing ATS sections: " + ", ".join(section.title() for section in missing_sections) + "."
            )
        if module_scores["role_alignment"] < 60:
            improvements.append("Align the resume headline and summary more clearly to the target role family.")
        if module_scores["keywords"] < 65:
            improvements.append("Mirror more job-description terminology naturally in skills and experience bullets.")
        if module_scores["impact"] < 50:
            improvements.append("Add measurable achievements with metrics such as %, scale, time saved, or business impact.")
        if module_scores["ats_compliance"] < 70:
            improvements.append("Use simple ATS-friendly formatting and avoid tables, graphics, or multi-column layouts.")
        if module_scores["experience"] < 60:
            improvements.append("Surface more role-relevant experience and clearly show years, scope, and domain fit.")

        deduped = []
        seen = set()
        for item in improvements:
            normalized = normalize_phrase(item)
            if normalized in seen:
                continue
            seen.add(normalized)
            deduped.append(item)
        return deduped[:6]

