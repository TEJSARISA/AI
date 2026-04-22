from __future__ import annotations

import re
from functools import lru_cache


SKILL_ONTOLOGY: dict[str, tuple[str, ...]] = {
    "Python": ("python", "python3"),
    "Java": ("java", "java se", "java ee"),
    "JavaScript": ("javascript", "js"),
    "TypeScript": ("typescript", "ts"),
    "C++": ("c++", "cpp"),
    "C": (" c ",),
    "SQL": ("sql", "t-sql", "pl/sql"),
    "PostgreSQL": ("postgresql", "postgres", "postgre"),
    "MySQL": ("mysql",),
    "MongoDB": ("mongodb", "mongo db"),
    "Redis": ("redis",),
    "React": ("react", "react.js", "reactjs"),
    "Node.js": ("node", "node.js", "nodejs"),
    "FastAPI": ("fastapi",),
    "Flask": ("flask",),
    "Django": ("django",),
    "REST APIs": ("rest api", "rest apis", "restful api", "restful apis", "api development"),
    "GraphQL": ("graphql",),
    "Docker": ("docker", "containerization"),
    "Kubernetes": ("kubernetes", "k8s"),
    "AWS": ("aws", "amazon web services"),
    "Azure": ("azure", "microsoft azure"),
    "GCP": ("gcp", "google cloud", "google cloud platform"),
    "CI/CD": ("ci/cd", "ci cd", "continuous integration", "continuous deployment"),
    "Git": ("git", "github", "gitlab", "bitbucket"),
    "Linux": ("linux",),
    "NLP": ("nlp", "natural language processing"),
    "Machine Learning": ("machine learning", "ml"),
    "Deep Learning": ("deep learning", "neural networks"),
    "Scikit-learn": ("scikit-learn", "sklearn"),
    "TensorFlow": ("tensorflow",),
    "PyTorch": ("pytorch",),
    "Pandas": ("pandas",),
    "NumPy": ("numpy",),
    "Data Analysis": ("data analysis", "analytics", "data analytics"),
    "Testing": ("testing", "unit testing", "pytest", "qa", "quality assurance"),
    "Agile": ("agile", "scrum", "kanban"),
    "Communication": ("communication", "stakeholder communication"),
    "Problem Solving": ("problem solving", "problem-solving", "troubleshooting"),
    "OpenAI API": ("openai api", "gpt api", "chatgpt api", "openai"),
    "LLMs": ("llm", "llms", "large language model", "large language models"),
}

ROLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Software Engineer": ("software engineer", "software developer", "application developer", "engineer"),
    "Backend Engineer": ("backend engineer", "backend developer", "api engineer", "server-side engineer"),
    "Frontend Engineer": ("frontend engineer", "front-end developer", "ui engineer"),
    "Full Stack Engineer": ("full stack", "full-stack", "fullstack"),
    "Data Scientist": ("data scientist", "machine learning engineer", "ml engineer"),
    "Data Analyst": ("data analyst", "analytics engineer", "business analyst"),
    "DevOps Engineer": ("devops engineer", "site reliability engineer", "sre", "platform engineer"),
    "QA Engineer": ("qa engineer", "test engineer", "quality engineer"),
    "Cloud Engineer": ("cloud engineer", "cloud architect", "cloud developer"),
    "Product Manager": ("product manager",),
}

COMPLEX_FORMATTING_MARKERS = (
    "table",
    "textbox",
    "text box",
    "graphic",
    "image",
    "icon",
    "chart",
    "smartart",
    ".png",
    ".jpg",
    ".jpeg",
    ".svg",
)


def normalize_phrase(value: str) -> str:
    lowered = value.lower().strip()
    lowered = lowered.replace("&", " and ")
    lowered = re.sub(r"[^a-z0-9+#/. -]+", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered)
    return lowered.strip()


@lru_cache(maxsize=1)
def skill_pattern_map() -> dict[str, re.Pattern[str]]:
    patterns: dict[str, re.Pattern[str]] = {}
    for canonical, variants in SKILL_ONTOLOGY.items():
        escaped = []
        for variant in variants:
            cleaned = normalize_phrase(variant)
            token = re.escape(cleaned).replace(r"\ ", r"\s+")
            escaped.append(token)
        patterns[canonical] = re.compile(rf"(?<!\w)(?:{'|'.join(escaped)})(?!\w)", flags=re.IGNORECASE)
    return patterns


@lru_cache(maxsize=1)
def skill_lookup() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for canonical, variants in SKILL_ONTOLOGY.items():
        mapping[normalize_phrase(canonical)] = canonical
        for variant in variants:
            mapping[normalize_phrase(variant)] = canonical
    return mapping


@lru_cache(maxsize=1)
def role_lookup() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for canonical, variants in ROLE_KEYWORDS.items():
        mapping[normalize_phrase(canonical)] = canonical
        for variant in variants:
            mapping[normalize_phrase(variant)] = canonical
    return mapping


def normalize_skill(term: str) -> str | None:
    normalized = normalize_phrase(term)
    return skill_lookup().get(normalized)


def extract_ontology_skills(text: str) -> list[str]:
    normalized_text = normalize_phrase(f" {text} ")
    detected = [
        canonical
        for canonical, pattern in skill_pattern_map().items()
        if pattern.search(normalized_text)
    ]
    return sorted(set(detected))


def extract_role_families(text: str) -> list[str]:
    normalized_text = normalize_phrase(text)
    detected = []
    for canonical, variants in ROLE_KEYWORDS.items():
        if any(normalize_phrase(variant) in normalized_text for variant in variants):
            detected.append(canonical)
    return detected

