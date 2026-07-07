"""Skill / entity extraction.

This is the "simple NLP" layer requested in the brief. Instead of relying on an
external LLM (which needs API keys and a network round-trip), we use a curated
skills *taxonomy*: a dictionary that maps a canonical skill name to the category
it belongs to and to the surface forms ("aliases") that may appear in free text.

Extraction is then a matter of scanning the text for any alias with careful
token boundaries so that, e.g. ``c`` does not match inside ``c++`` and ``java``
does not match inside ``javascript``.

The taxonomy is deliberately kept in one place so it is easy to extend: add a
row to :data:`SKILLS` and both the resume side and the JD side pick it up.
"""

from __future__ import annotations

import re
from typing import Dict, List, NamedTuple

# --------------------------------------------------------------------------- #
# Taxonomy: canonical name -> (category, [aliases/surface forms])              #
# The canonical name is what we report; aliases are what we look for.          #
# --------------------------------------------------------------------------- #
_RAW_SKILLS: Dict[str, tuple] = {
    # ---- Programming languages -------------------------------------------- #
    "Python": ("Language", ["python", "py"]),
    "Java": ("Language", ["java"]),
    "JavaScript": ("Language", ["javascript", "java script", "js", "ecmascript"]),
    "TypeScript": ("Language", ["typescript", "ts"]),
    "C++": ("Language", ["c++", "cpp"]),
    "C#": ("Language", ["c#", "c sharp", "csharp"]),
    "C": ("Language", ["c language", "c programming"]),
    "Go": ("Language", ["golang", "go lang"]),
    "Rust": ("Language", ["rust"]),
    "Ruby": ("Language", ["ruby"]),
    "PHP": ("Language", ["php"]),
    "Swift": ("Language", ["swift"]),
    "Kotlin": ("Language", ["kotlin"]),
    "Scala": ("Language", ["scala"]),
    "R": ("Language", ["r programming", "rlang", "r language"]),
    "MATLAB": ("Language", ["matlab"]),
    "SQL": ("Language", ["sql", "sql server", "ms sql", "mssql", "microsoft sql"]),
    "Bash": ("Language", ["bash", "shell scripting", "shell script"]),
    # ---- Frontend --------------------------------------------------------- #
    "HTML": ("Frontend", ["html", "html5"]),
    "CSS": ("Frontend", ["css", "css3"]),
    "React": ("Frontend", ["react", "react.js", "reactjs"]),
    "Angular": ("Frontend", ["angular", "angularjs"]),
    "Vue": ("Frontend", ["vue", "vue.js", "vuejs"]),
    "Svelte": ("Frontend", ["svelte"]),
    "Next.js": ("Frontend", ["next.js", "nextjs"]),
    "Redux": ("Frontend", ["redux"]),
    "jQuery": ("Frontend", ["jquery"]),
    "Tailwind CSS": ("Frontend", ["tailwind", "tailwindcss", "tailwind css"]),
    "Bootstrap": ("Frontend", ["bootstrap"]),
    "Sass": ("Frontend", ["sass", "scss"]),
    # ---- Backend / frameworks --------------------------------------------- #
    "Node.js": ("Backend", ["node.js", "nodejs", "node js"]),
    "Express": ("Backend", ["express", "express.js", "expressjs"]),
    "Django": ("Backend", ["django"]),
    "Flask": ("Backend", ["flask"]),
    "FastAPI": ("Backend", ["fastapi", "fast api"]),
    "Spring": ("Backend", ["spring", "spring boot", "springboot"]),
    "Ruby on Rails": ("Backend", ["rails", "ruby on rails"]),
    "Laravel": ("Backend", ["laravel"]),
    ".NET": ("Backend", [".net", "dotnet", "asp.net", "asp net"]),
    "GraphQL": ("Backend", ["graphql"]),
    "REST API": ("Backend", ["rest", "rest api", "restful", "restful api"]),
    "gRPC": ("Backend", ["grpc"]),
    # ---- Databases -------------------------------------------------------- #
    "PostgreSQL": ("Database", ["postgresql", "postgres", "psql"]),
    "MySQL": ("Database", ["mysql"]),
    "MongoDB": ("Database", ["mongodb", "mongo"]),
    "Redis": ("Database", ["redis"]),
    "SQLite": ("Database", ["sqlite"]),
    "Oracle": ("Database", ["oracle db", "oracle database"]),
    "Cassandra": ("Database", ["cassandra"]),
    "DynamoDB": ("Database", ["dynamodb", "dynamo db"]),
    "Elasticsearch": ("Database", ["elasticsearch", "elastic search"]),
    "Snowflake": ("Database", ["snowflake"]),
    "BigQuery": ("Database", ["bigquery", "big query"]),
    # ---- Cloud / DevOps --------------------------------------------------- #
    "AWS": ("Cloud/DevOps", ["aws", "amazon web services"]),
    "Azure": ("Cloud/DevOps", ["azure", "microsoft azure"]),
    "GCP": ("Cloud/DevOps", ["gcp", "google cloud", "google cloud platform"]),
    "Docker": ("Cloud/DevOps", ["docker"]),
    "Kubernetes": ("Cloud/DevOps", ["kubernetes", "k8s"]),
    "Terraform": ("Cloud/DevOps", ["terraform"]),
    "Ansible": ("Cloud/DevOps", ["ansible"]),
    "Jenkins": ("Cloud/DevOps", ["jenkins"]),
    "CI/CD": ("Cloud/DevOps", ["ci/cd", "cicd", "ci cd", "continuous integration"]),
    "GitHub Actions": ("Cloud/DevOps", ["github actions"]),
    "GitOps": ("Cloud/DevOps", ["gitops", "git ops"]),
    "Infrastructure as Code": ("Cloud/DevOps", ["infrastructure as code", "iac"]),
    "Containerization": ("Cloud/DevOps", ["containerization", "containerisation"]),
    "Prometheus": ("Cloud/DevOps", ["prometheus"]),
    "Grafana": ("Cloud/DevOps", ["grafana"]),
    "Linux": ("Cloud/DevOps", ["linux", "unix"]),
    "Nginx": ("Cloud/DevOps", ["nginx"]),
    # ---- Data / ML -------------------------------------------------------- #
    "Machine Learning": ("Data/ML", ["machine learning", "ml"]),
    "Deep Learning": ("Data/ML", ["deep learning"]),
    "NLP": ("Data/ML", ["nlp", "natural language processing"]),
    "Computer Vision": ("Data/ML", ["computer vision"]),
    "PyTorch": ("Data/ML", ["pytorch", "torch"]),
    "TensorFlow": ("Data/ML", ["tensorflow", "tensor flow"]),
    "Keras": ("Data/ML", ["keras"]),
    "scikit-learn": ("Data/ML", ["scikit-learn", "sklearn", "scikit learn"]),
    "Pandas": ("Data/ML", ["pandas"]),
    "NumPy": ("Data/ML", ["numpy"]),
    "Spark": ("Data/ML", ["spark", "pyspark", "apache spark"]),
    "Hadoop": ("Data/ML", ["hadoop"]),
    "Kafka": ("Data/ML", ["kafka", "apache kafka"]),
    "Airflow": ("Data/ML", ["airflow"]),
    "Tableau": ("Data/ML", ["tableau"]),
    "Power BI": ("Data/ML", ["power bi", "powerbi"]),
    "Data Analysis": ("Data/ML", ["data analysis", "data analytics"]),
    "Statistics": ("Data/ML", ["statistics", "statistical analysis"]),
    "LLM": ("Data/ML", ["llm", "large language model", "large language models"]),
    "Generative AI": ("Data/ML", ["generative ai", "genai"]),
    "Prompt Engineering": ("Data/ML", ["prompt engineering"]),
    "Retrieval-Augmented Generation": (
        "Data/ML",
        ["rag", "retrieval augmented generation", "retrieval-augmented generation"],
    ),
    "AI Agents": ("Data/ML", ["ai agent", "agentic", "multi-agent", "multi agent"]),
    # ---- Tools / practices ------------------------------------------------ #
    "Git": ("Tools/Practices", ["git", "github", "gitlab", "version control"]),
    "Jira": ("Tools/Practices", ["jira"]),
    "Agile": ("Tools/Practices", ["agile"]),
    "Scrum": ("Tools/Practices", ["scrum"]),
    "Kanban": ("Tools/Practices", ["kanban"]),
    "Unit Testing": ("Tools/Practices", ["unit testing", "unit test", "pytest", "junit"]),
    "TDD": ("Tools/Practices", ["tdd", "test driven development", "test-driven development"]),
    "Microservices": ("Tools/Practices", ["microservices", "microservice"]),
    "OOP": ("Tools/Practices", ["oop", "object oriented programming", "object-oriented"]),
    "DBMS": (
        "Tools/Practices",
        ["dbms", "database management system", "data base management system"],
    ),
    "Data Structures and Algorithms": (
        "Tools/Practices",
        [
            "data structures and algorithms",
            "data structure and algorithm",
            "data structures & algorithms",
            "data structure & algorithm",
            "data structures",
            "data structure",
            "algorithms",
            "algorithm",
            "dsa",
        ],
    ),
    # ---- Soft skills ------------------------------------------------------ #
    "Communication": ("Soft Skill", ["communication", "communication skills"]),
    "Leadership": ("Soft Skill", ["leadership", "team lead", "mentoring"]),
    "Teamwork": ("Soft Skill", ["teamwork", "collaboration", "collaborative"]),
    "Problem Solving": ("Soft Skill", ["problem solving", "problem-solving"]),
    "Project Management": ("Soft Skill", ["project management"]),
}

# Preferred display order for categories.
CATEGORY_ORDER: List[str] = [
    "Language",
    "Frontend",
    "Backend",
    "Database",
    "Cloud/DevOps",
    "Data/ML",
    "Tools/Practices",
    "Soft Skill",
]

# Characters that count as "part of a token". Used to build boundaries so that
# a skill only matches a whole token (e.g. ``java`` will not match
# ``javascript``, and ``c`` inside ``c++`` is resolved to the longer match).
# Note: ``.`` ``/`` ``-`` are deliberately NOT included, so that a skill at the
# end of a sentence ("Flask.") or in a slash list ("Python/Django") still
# matches. ``+`` and ``#`` stay in so ``c`` cannot leak out of ``c++`` / ``c#``.
_TOKEN_CHARS = r"A-Za-z0-9+#"
_LEFT = rf"(?<![{_TOKEN_CHARS}])"
_RIGHT = rf"(?![{_TOKEN_CHARS}])"

# Regular-plural normalisation.
# ---------------------------------------------------------------------------- #
# Because the right boundary treats a trailing ``s`` as part of the token, a
# literal alias like ``llm`` fails to match ``LLMs`` and ``rest api`` fails to
# match ``REST APIs`` — a singular alias silently misses the plural surface form
# (and vice-versa). We fix this at compile time by allowing an OPTIONAL trailing
# ``s`` / ``es`` on any alias that ends in a letter.
#
# It is deliberately *add-only*: we never make an existing trailing ``s``
# optional, so acronyms/words where the ``s`` is not a plural marker
# (``AWS`` → not ``aw``, ``CSS`` → not ``cs``, ``pandas`` → not ``panda``,
# ``Redis`` → not ``redi``) can never be truncated into a false match.
#
# Symbol-terminated aliases (``c++``, ``c#``) are left untouched. A tiny
# blocklist suppresses auto-pluralisation where the plural collides with a
# common unrelated word (``oop`` → ``oops`` the interjection).
_NO_AUTO_PLURAL = {"oop"}


def _alias_regex(alias: str) -> str:
    """Regex body for one alias: whitespace-tolerant and plural-tolerant."""
    escaped = re.escape(alias).replace(r"\ ", r"\s+")
    if alias[-1:].isalpha() and alias.lower() not in _NO_AUTO_PLURAL:
        escaped += r"(?:es|s)?"
    return escaped


def _compile(alias: str) -> "re.Pattern[str]":
    """Compile a case-insensitive, whitespace-/plural-tolerant, boundary-aware regex."""
    return re.compile(_LEFT + _alias_regex(alias) + _RIGHT, re.IGNORECASE)


# canonical -> {"category": str, "patterns": [compiled regex, ...]}
SKILLS: Dict[str, dict] = {
    canonical: {
        "category": category,
        "patterns": [_compile(a) for a in aliases],
    }
    for canonical, (category, aliases) in _RAW_SKILLS.items()
}


def category_of(skill: str) -> str:
    """Return the category for a canonical skill (``"Other"`` if unknown)."""
    entry = SKILLS.get(skill)
    return entry["category"] if entry else "Other"


class SkillSpan(NamedTuple):
    """A single occurrence of a skill inside a piece of text."""

    start: int
    end: int
    skill: str
    category: str
    matched_text: str


def find_skill_spans(text: str) -> List[SkillSpan]:
    """Return non-overlapping skill occurrences, longest match preferred.

    Overlap resolution matters for phrases like ``spring boot`` (which should be
    reported as ``Spring`` once) or ``data analysis`` overlapping ``data``.
    """
    if not text:
        return []

    raw: List[SkillSpan] = []
    for skill, entry in SKILLS.items():
        for pattern in entry["patterns"]:
            for m in pattern.finditer(text):
                raw.append(
                    SkillSpan(m.start(), m.end(), skill, entry["category"], m.group(0))
                )

    # Greedy longest-first, left-to-right selection to drop overlaps.
    raw.sort(key=lambda s: (s.start, -(s.end - s.start)))
    chosen: List[SkillSpan] = []
    last_end = -1
    for span in raw:
        if span.start >= last_end:
            chosen.append(span)
            last_end = span.end
    return chosen


def extract_skills(text: str) -> Dict[str, str]:
    """Extract the *set* of skills present in ``text``.

    Returns a mapping of ``canonical skill -> category`` (deduplicated).
    """
    found: Dict[str, str] = {}
    for span in find_skill_spans(text):
        found[span.skill] = span.category
    return found


def group_by_category(skills) -> Dict[str, List[str]]:
    """Group an iterable of canonical skills into ordered category buckets."""
    buckets: Dict[str, List[str]] = {}
    for skill in skills:
        buckets.setdefault(category_of(skill), []).append(skill)
    # Return in canonical category order, skills sorted alphabetically.
    ordered: Dict[str, List[str]] = {}
    for cat in CATEGORY_ORDER + ["Other"]:
        if cat in buckets:
            ordered[cat] = sorted(buckets[cat])
    return ordered
