# backend/nlp_utils.py
from sentence_transformers import SentenceTransformer, util
import spacy
import re
from backend.skills import normalize_skill_name

# Load model once
embedder = SentenceTransformer("all-MiniLM-L6-v2")
nlp = spacy.load("en_core_web_sm")

def get_embedding(text: str):
    return embedder.encode(text, convert_to_tensor=True)

def compute_similarity(resume_text: str, jd_text: str) -> float:
    emb_resume = get_embedding(resume_text)
    emb_jd = get_embedding(jd_text)
    score = util.cos_sim(emb_resume, emb_jd).item()
    return round(score * 100, 2)  # percentage

def extract_skills(text: str):
    doc = nlp(text)
    tokens = [token.text.lower() for token in doc if token.is_alpha]
    common_skills = [
        "python", "java", "c++", "html", "css", "javascript",
        "fastapi", "react", "sql", "postgresql", "mysql",
        "machine learning", "deep learning", "nlp", "data science",
        "git", "github", "docker", "aws", "streamlit"
    ]
    found = []
    for skill in common_skills:
        pattern = re.compile(r"\b" + re.escape(skill) + r"\b", re.IGNORECASE)
        if pattern.search(text):
            found.append(skill)
    return list(set(found))

def get_missing_skills(resume_text: str, jd_text: str):
    resume_skills = set(extract_skills(resume_text))
    jd_skills = set(extract_skills(jd_text))
    return list(jd_skills - resume_skills)


def enrich_secondary_skills(text: str, primary_skills: list):
    """
    用 NLP 补充 Secondary 技能
    - 提取名词短语
    - 排除已在 Primary 中的技能
    """
    doc = nlp(text)
    phrases = set()
    for nc in doc.noun_chunks:
        candidate = nc.text.strip().lower()
        if 2 <= len(candidate.split()) <= 4 and len(candidate) < 40:
            phrases.add(candidate)
    # 排除 Primary
    secondary = [p for p in phrases if normalize_skill_name(p) not in map(normalize_skill_name, primary_skills)]
    return secondary