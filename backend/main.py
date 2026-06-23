# backend/main.py
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from backend.utils import get_text_from_file, clean_text
from backend.nlp_utils import compute_similarity, get_missing_skills
from backend.skills import extract_skills_categorized, rank_missing_skills
from backend.llm_utils import extract_skills_with_llm
from backend.skill_extraction import extract_skills_full, verify_resume_jd_extractions
from backend.extraction_log import save_extraction_log, list_extraction_logs, get_extraction_log
app = FastAPI(title="AI Resume–JD Matcher")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload_resume")
async def upload_resume(file: UploadFile = File(...)):
    content = await file.read()
    text = get_text_from_file(file.filename, content)
    if not text:
        return JSONResponse({"error": "Could not extract text"}, status_code=400)
    return {"filename": file.filename, "text_snippet": text[:500], "full_text": text}


@app.post("/submit_jd")
async def submit_jd(jd_text: str = Form(...)):
    text = clean_text(jd_text)
    if not text:
        return JSONResponse({"error": "Empty JD"}, status_code=400)
    return {"jd_snippet": text[:500], "full_text": text}


class TextIn(BaseModel):
    text: str


class ExtractIn(BaseModel):
    text: str
    source_type: str = "unknown"  # resume | jd | unknown


@app.post("/extract_skills")
async def extract_skills_endpoint(payload: TextIn):
    text = payload.text or ""
    if not text.strip():
        return JSONResponse({"error": "Empty text"}, status_code=400)
    categorized = extract_skills_categorized(text)
    return categorized


@app.post("/extract_skills_enhanced")
async def extract_skills_enhanced_endpoint(payload: ExtractIn):
    """LLM primary/secondary + NLP vocabulary boost. Call separately per document."""
    text = payload.text or ""
    if not text.strip():
        return JSONResponse({"error": "Empty text"}, status_code=400)
    stype = (payload.source_type or "unknown").lower()
    result = extract_skills_full(text, source_type=stype)
    log_ref = save_extraction_log(
        result,
        source_type=stype,
        text=text,
        llm_raw=result.get("llm_raw"),
    )
    result["log_id"] = log_ref["id"]
    return result


@app.get("/admin/extraction_logs")
def admin_list_extraction_logs(limit: int = 50):
    """List recent extraction runs (newest first)."""
    return {"logs": list_extraction_logs(limit=min(limit, 200))}


@app.get("/admin/extraction_logs/{log_id}")
def admin_get_extraction_log(log_id: str):
    """Full detail for one extraction: LLM output, primary, secondary, NLP hits."""
    record = get_extraction_log(log_id)
    if not record:
        return JSONResponse({"error": "Log not found"}, status_code=404)
    return record


class ExtractionsIn(BaseModel):
    resume_extraction: dict
    jd_extraction: dict


@app.post("/verify_extractions")
async def verify_extractions_endpoint(payload: ExtractionsIn):
    """
    Cross-verify resume vs JD using shared secondary skills to mark Keyword✓ on primaries.
    """
    return verify_resume_jd_extractions(
        payload.resume_extraction or {},
        payload.jd_extraction or {},
    )


@app.post("/match")
async def match(resume_text: str = Form(...), jd_text: str = Form(...)):
    # existing similarity
    score = compute_similarity(resume_text, jd_text)
    missing = get_missing_skills(resume_text, jd_text)

    # new skill categorization and overlap metrics
    resume_sk = extract_skills_categorized(resume_text)
    jd_sk = extract_skills_categorized(jd_text)

    # resume_set = set(resume_sk["technical"] + resume_sk["tools"] + resume_sk["soft_skills"])
    # jd_set = set(jd_sk["technical"] + jd_sk["tools"] + jd_sk["soft_skills"])
    resume_set = set(resume_sk.get("primary", []))
    jd_set = set(jd_sk.get("primary", []))
    overlap = resume_set.intersection(jd_set)

    # ranked missing skills by frequency in JD
    ranked_missing = rank_missing_skills(resume_text, jd_text)

    return {
        "match_score": score,
        "missing_skills": missing,
        "ranked_missing_skills": ranked_missing,
        "resume_skills": resume_sk,
        "jd_skills": jd_sk,
        "overlap_count": len(overlap),
        "resume_skill_count": len(resume_set),
        "jd_skill_count": len(jd_set),
    }

# @app.post("/llm_extract_and_match")
# def llm_extract_and_match(resume_text: str = Form(None), jd_text: str = Form(None)):
#     result = {}

#     # Helper to clean LLM output
#     def clean_llm_output(llm_dict):
#         if not llm_dict or "skills" not in llm_dict:
#             return []
#         # just get the list of skills
#         return [s.strip() for s in llm_dict["skills"] if s.strip()]

#     if resume_text:
#         raw_resume = extract_skills_with_llm(resume_text)  # returns dict
#         resume_skills = clean_llm_output(raw_resume)
#         result["resume_skills"] = resume_skills
#     else:
#         resume_skills = []

#     if jd_text:
#         raw_jd = extract_skills_with_llm(jd_text)
#         jd_skills = clean_llm_output(raw_jd)
#         result["jd_skills"] = jd_skills
#     else:
#         jd_skills = []

#     # run matching if both sides exist
#     if resume_skills and jd_skills:
#         resume_set = set(resume_skills)
#         jd_set = set(jd_skills)

#         matched = list(resume_set.intersection(jd_set))
#         missing = list(jd_set - resume_set)

#         result.update({
#             "matched_skills": matched,
#             "missing_skills": missing,
#             "overlap_count": len(matched),
#             "resume_skill_count": len(resume_set),
#             "jd_skill_count": len(jd_set),
#         })
#     else:
#         result.update({
#             "matched_skills": [],
#             "missing_skills": [],
#             "overlap_count": 0,
#             "resume_skill_count": len(resume_skills),
#             "jd_skill_count": len(jd_skills),
#         })

#     if not result:
#         return JSONResponse({"error": "No input provided"}, status_code=400)

#     return result


# main.py
@app.post("/llm_extract_and_match")
def llm_extract_and_match(resume_text: str = Form(None), jd_text: str = Form(None)):
    result = {}

    # Resume 板块
    resume_sk = extract_skills_with_llm(resume_text) if resume_text else {"primary": [], "secondary": [], "status": "success"}
    result["resume_skills"] = resume_sk

    # JD 板块
    jd_sk = extract_skills_with_llm(jd_text) if jd_text else {"primary": [], "secondary": [], "status": "success"}
    result["jd_skills"] = jd_sk

    # 如果 LLM 超时，直接返回提示
    if resume_sk.get("status") == "timeout" or jd_sk.get("status") == "timeout":
        return {
            "llm_status": "timeout",
            "message": "LLM request timed out. Please try again later."
        }
    

    # Primary 匹配逻辑
    res_set = set(resume_sk.get("primary", []))
    jd_set = set(jd_sk.get("primary", []))
    matched = list(res_set & jd_set)
    missing = list(jd_set - res_set)

    # Skill Details
    skill_details = []
    for s in jd_set:
        skill_details.append({
            "skill": s,
            "primary": s in res_set,
            "secondary": s in resume_sk.get("secondary", []),
            "status": "Strong Match" if s in matched else ("Missing" if s in missing else "Partial"),
            "evidence": "..."
        })

    result.update({
        "matched_skills": matched,
        "missing_skills": missing,
        "overlap_count": len(matched),
        "resume_skill_count": len(res_set),
        "jd_skill_count": len(jd_set),
        "skill_details": skill_details,
        "llm_status": "success"
    })

    return result