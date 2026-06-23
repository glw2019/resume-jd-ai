import os
import html
import io
import tempfile
import subprocess
import textwrap
import shutil
from pathlib import Path

import fitz  # PyMuPDF
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFont


# -------------------------------------------------
# Basic config
# -------------------------------------------------

os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

session = requests.Session()
session.trust_env = False

API_URL = "http://127.0.0.1:8000"

DEFAULT_SKILLS = {
    "technical": [],
    "tools": [],
    "soft_skills": [],
    "other_phrases": [],
}

st.set_page_config(
    page_title="AI Resume–JD Assistant",
    page_icon="📄",
    layout="wide",
)


# -------------------------------------------------
# Styles
# -------------------------------------------------

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    .app-title {
        font-size: 1.8rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }

    .app-subtitle {
        color: #6b7280;
        font-size: 0.95rem;
        margin-bottom: 1.2rem;
    }

    .panel {
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        background: #ffffff;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }

    .panel-title {
        font-size: 1.05rem;
        font-weight: 750;
        margin-bottom: 0.8rem;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }

    .hint {
        color: #6b7280;
        font-size: 0.85rem;
        margin-top: 0.3rem;
    }

    .tag {
        display: inline-block;
        padding: 0.28rem 0.58rem;
        margin: 0.16rem 0.18rem 0.16rem 0;
        border-radius: 999px;
        font-size: 0.84rem;
        border: 1px solid #e5e7eb;
        background: #f9fafb;
    }

    .tag-blue {
        background: #eff6ff;
        border-color: #bfdbfe;
        color: #1d4ed8;
    }

    .tag-green {
        background: #ecfdf5;
        border-color: #bbf7d0;
        color: #047857;
    }

    .tag-orange {
        background: #fff7ed;
        border-color: #fed7aa;
        color: #c2410c;
    }

    .tag-red {
        background: #fef2f2;
        border-color: #fecaca;
        color: #b91c1c;
    }

    .score-circle {
        width: 132px;
        height: 132px;
        border-radius: 999px;
        background: linear-gradient(135deg, #3b82f6, #8b5cf6);
        color: white;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 2rem;
        font-weight: 800;
        margin: 0.5rem auto 0.2rem auto;
    }

    .score-label {
        text-align: center;
        font-weight: 700;
        margin-bottom: 1rem;
    }

    .metric-row {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.7rem;
        margin-bottom: 1rem;
    }

    .mini-metric {
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 0.75rem;
        background: #f9fafb;
    }

    .mini-metric-value {
        font-size: 1.25rem;
        font-weight: 800;
    }

    .mini-metric-label {
        color: #6b7280;
        font-size: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------
# State
# -------------------------------------------------

def init_state():
    defaults = {
        "resume_text": "",
        "resume_filename": "",
        "resume_bytes": None,
        "resume_type": "",
        "jd_text": "",
        "jd_clean": "",
        "job_title": "",
        "company_name": "",
        "resume_skills": DEFAULT_SKILLS.copy(),
        "jd_skills": DEFAULT_SKILLS.copy(),
        "match_result": None,
        "llm_result": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


# -------------------------------------------------
# Helper functions
# -------------------------------------------------

def show_backend_error(resp, fallback_message: str):
    try:
        detail = resp.json()
    except Exception:
        detail = resp.text

    st.error(f"{fallback_message} Status code: {resp.status_code}")
    st.code(str(detail))


def safe_list(value):
    if not value:
        return []
    if isinstance(value, list):
        return value
    return [value]


def render_tags(items, tag_class="tag", empty_text="No items detected."):
    items = safe_list(items)

    if not items:
        st.caption(empty_text)
        return

    tags_html = ""
    for item in items:
        safe_item = html.escape(str(item))
        tags_html += f'<span class="tag {tag_class}">{safe_item}</span>'

    st.markdown(tags_html, unsafe_allow_html=True)

def importance_stars(count: int) -> str:
    """
    Convert importance count into 1-5 stars.
    Current Phase 1 rule:
    - 1 mention  -> ★
    - 2 mentions -> ★★
    - 3 mentions -> ★★★
    - 4 mentions -> ★★★★
    - >=5        -> ★★★★★
    """
    try:
        count = int(count)
    except Exception:
        count = 1

    count = max(1, min(count, 5))
    return "★" * count


def render_missing_skill_rows(ranked_missing):
    """
    Display missing skills with visual importance stars.
    Phase 1: importance is based on count_in_jd.
    """
    if not ranked_missing:
        st.success("No missing skills detected by the traditional matcher.")
        return

    rows_html = ""

    for item in ranked_missing:
        skill = html.escape(str(item.get("skill", "")))
        count = item.get("count_in_jd", 1)
        stars = importance_stars(count)

        rows_html += f"""
        <div style="
            display: flex;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 0.65rem;
        ">
            <span class="tag tag-red">{skill}</span>
            <span style="
                color: #facc15;
                font-size: 1.25rem;
                letter-spacing: 0.08rem;
                line-height: 1;
            ">{stars}</span>
        </div>
        """

    st.markdown(rows_html, unsafe_allow_html=True)

def extract_skills(text: str):
    if not text or not text.strip():
        return DEFAULT_SKILLS.copy()

    resp = session.post(
        f"{API_URL}/extract_skills",
        json={"text": text},
        timeout=60,
    )

    if resp.status_code == 200:
        return resp.json()

    show_backend_error(resp, "Failed to extract skills.")
    return DEFAULT_SKILLS.copy()

def normalize_skill_name(skill: str) -> str:
    """统一大小写和符号，便于 Resume/JD 主技能匹配"""
    return skill.strip().lower()

def merge_skill_lists(list1, list2):
    """合并两个技能列表去重，并保持顺序"""
    seen = set()
    result = []
    for item in (list1 or []) + (list2 or []):
        name = item.get('name', item) if isinstance(item, dict) else item
        n = normalize_skill_name(name)
        if n not in seen:
            seen.add(n)
            result.append(item)
    return result

def split_primary_secondary(skills: list):
    """
    从 LLM 输出或 NLP 提取技能列表中拆分主技能和二级技能。
    主技能：首要关键词，二级技能：次要关键词或括号/说明内容。
    返回：
        primary: list of primary skill dicts
        secondary_map: dict {primary_skill_lower: list of secondary skill strings}
    """
    primary = []
    secondary_map = {}

    for skill in skills:
        if isinstance(skill, dict):
            name = skill.get("name", "")
            importance = skill.get("importance", 3)
            secondary = skill.get("secondary", [])
        else:
            name = skill
            importance = 3
            secondary = []

        primary.append({"name": name, "importance": importance})
        if secondary:
            secondary_map[name.lower()] = secondary

    return primary, secondary_map

def merge_and_rank_skills(nlp_skills, llm_skills):
    """
    合并 NLP 和 LLM 输出技能，去重，按 importance 排序
    """
    merged = {}
    for skill in nlp_skills + llm_skills:
        if isinstance(skill, dict):
            name = skill.get("name", skill)
            importance = skill.get("importance", 3)
        else:
            name = skill
            importance = 3
        key = name.lower()
        if key not in merged:
            merged[key] = {"name": name, "importance": importance}

    # 按 importance 降序
    sorted_skills = sorted(merged.values(), key=lambda x: x["importance"], reverse=True)
    return sorted_skills

def call_parse_resume(uploaded_file):
    file_bytes = uploaded_file.getvalue()
    files = {
        "file": (
            uploaded_file.name,
            file_bytes,
            uploaded_file.type or "application/octet-stream",
        )
    }

    return session.post(
        f"{API_URL}/upload_resume",
        files=files,
        timeout=120,
    )


def call_submit_jd(jd_text: str):
    return session.post(
        f"{API_URL}/submit_jd",
        data={"jd_text": jd_text},
        timeout=60,
    )


def call_match():
    return session.post(
        f"{API_URL}/match",
        data={
            "resume_text": st.session_state.resume_text,
            "jd_text": st.session_state.jd_text,
        },
        timeout=120,
    )


def call_llm_match():
    return session.post(
        f"{API_URL}/llm_extract_and_match",
        data={
            "resume_text": st.session_state.resume_text,
            "jd_text": st.session_state.jd_text,
        },
        timeout=180,
    )

def run_full_analysis(uploaded_file):
    """
    One-click analysis pipeline:
    1. Parse resume
    2. Submit JD
    3. Extract resume skills
    4. Extract JD skills
    5. Run traditional match
    6. Run LLM-based match
    """
    if uploaded_file is None:
        st.error("Please upload a resume first.")
        return

    if not st.session_state.jd_text.strip():
        st.error("Please paste a job description first.")
        return

    progress = st.progress(0)
    status = st.empty()

    try:
        # 1. Parse resume
        status.info("Parsing resume...")
        resume_resp = call_parse_resume(uploaded_file)

        if resume_resp.status_code != 200:
            show_backend_error(resume_resp, "Failed to upload/parse resume.")
            return

        resume_data = resume_resp.json()
        st.session_state.resume_text = resume_data.get("full_text", "")
        progress.progress(20)

        if not st.session_state.resume_text.strip():
            st.error("Resume text extraction returned empty content.")
            return

        # 2. Submit / clean JD
        status.info("Processing job description...")
        jd_resp = call_submit_jd(st.session_state.jd_text)

        if jd_resp.status_code != 200:
            show_backend_error(jd_resp, "Failed to submit JD.")
            return

        st.session_state.jd_clean = jd_resp.json().get("full_text", "")
        progress.progress(40)

        # 3. Extract traditional skills
        status.info("Extracting skills...")
        st.session_state.resume_skills = extract_skills(st.session_state.resume_text)
        st.session_state.jd_skills = extract_skills(st.session_state.jd_clean)
        progress.progress(60)

        # 4. Traditional match
        status.info("Running traditional matching...")
        match_resp = call_match()

        if match_resp.status_code == 200:
            st.session_state.match_result = match_resp.json()
        else:
            show_backend_error(match_resp, "Traditional matching failed.")
            st.session_state.match_result = None

        progress.progress(80)

        # 5. LLM match
        status.info("Running LLM-based matching...")
        llm_resp = call_llm_match()

        if llm_resp.status_code == 200:
            st.session_state.llm_result = llm_resp.json()
        else:
            show_backend_error(llm_resp, "LLM-based matching failed.")
            st.session_state.llm_result = None

        progress.progress(100)
        status.success("Analysis completed.")

    except Exception as e:
        st.error("Analysis failed.")
        st.exception(e)
    finally:
        progress.empty()

def pdf_to_long_image(pdf_bytes: bytes, zoom: float = 1.6) -> Image.Image:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []

    for page in doc:
        matrix = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
        images.append(img)

    if not images:
        raise ValueError("No pages found in PDF.")

    max_width = max(img.width for img in images)
    total_height = sum(img.height for img in images)

    long_img = Image.new("RGB", (max_width, total_height), "white")

    y = 0
    for img in images:
        if img.width < max_width:
            canvas = Image.new("RGB", (max_width, img.height), "white")
            x = (max_width - img.width) // 2
            canvas.paste(img, (x, 0))
            img = canvas

        long_img.paste(img, (0, y))
        y += img.height

    return long_img

def find_libreoffice_executable():
    candidates = [
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
    ]

    for path in candidates:
        if os.path.exists(path):
            return path

    return shutil.which("soffice") or shutil.which("libreoffice")


def office_to_pdf_bytes(file_bytes: bytes, filename: str) -> bytes:
    """
    Convert DOC/DOCX to PDF using LibreOffice headless mode.
    Requires LibreOffice installed on Windows.
    """
    soffice = find_libreoffice_executable()

    if not soffice:
        raise RuntimeError(
            "LibreOffice was not found. Please install LibreOffice to preview DOC/DOCX files visually."
        )

    suffix = Path(filename).suffix.lower()

    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = Path(tmpdir) / f"input{suffix}"
        output_dir = Path(tmpdir)

        input_path.write_bytes(file_bytes)

        cmd = [
            soffice,
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(output_dir),
            str(input_path),
        ]

        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )

        pdf_path = output_dir / "input.pdf"

        if not pdf_path.exists():
            raise RuntimeError(
                f"LibreOffice conversion failed.\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}"
            )

        return pdf_path.read_bytes()


def text_to_page_image(text: str, width: int = 1000, margin: int = 70) -> Image.Image:
    """
    TXT files do not have a real visual layout.
    This creates a paper-like preview image from plain text.
    """
    font = ImageFont.load_default()

    wrapped_lines = []
    for paragraph in text.splitlines():
        if not paragraph.strip():
            wrapped_lines.append("")
            continue
        wrapped_lines.extend(textwrap.wrap(paragraph, width=95))

    line_height = 22
    height = max(1200, margin * 2 + line_height * (len(wrapped_lines) + 1))

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    y = margin
    for line in wrapped_lines:
        draw.text((margin, y), line, fill=(30, 30, 30), font=font)
        y += line_height

    return img

def build_simple_markdown_report():
    match = st.session_state.match_result or {}
    llm = st.session_state.llm_result or {}

    lines = [
        "# AI Resume–JD Matching Report",
        "",
        f"**Job Title:** {st.session_state.job_title or 'N/A'}",
        f"**Company:** {st.session_state.company_name or 'N/A'}",
        f"**Resume File:** {st.session_state.resume_filename or 'N/A'}",
        "",
        "## Traditional Matching",
        f"- Semantic Match Score: {match.get('match_score', 'N/A')}",
        f"- Resume Skill Count: {match.get('resume_skill_count', 'N/A')}",
        f"- JD Skill Count: {match.get('jd_skill_count', 'N/A')}",
        f"- Matched Skill Count: {match.get('overlap_count', 'N/A')}",
        "",
        "## LLM Matching",
        f"- LLM Matched Skill Count: {llm.get('overlap_count', 'N/A')}",
    ]

    return "\n".join(lines)


@st.dialog("Resume Preview")
def show_resume_preview_dialog():
    if not st.session_state.resume_bytes:
        st.warning("No resume file uploaded.")
        return

    file_name = st.session_state.resume_filename.lower()

    try:
        if file_name.endswith(".pdf"):
            img = pdf_to_long_image(st.session_state.resume_bytes)
            st.image(img, use_container_width=True)

        elif file_name.endswith(".docx") or file_name.endswith(".doc"):
            with st.spinner("Converting Word document to visual preview..."):
                pdf_bytes = office_to_pdf_bytes(
                    st.session_state.resume_bytes,
                    st.session_state.resume_filename,
                )
                img = pdf_to_long_image(pdf_bytes)
                st.image(img, use_container_width=True)

        elif file_name.endswith(".txt"):
            raw_text = st.session_state.resume_bytes.decode("utf-8", errors="ignore")
            img = text_to_page_image(raw_text)
            st.image(img, use_container_width=True)
            st.caption("TXT files do not contain real page layout. This is a paper-style text preview.")

        else:
            st.warning("Unsupported preview format.")

    except Exception as e:
        st.error("Failed to generate resume preview.")
        st.exception(e)


@st.dialog("LLM Skill Details")
def show_skill_details_popup():

    skill_table = []

    for jd_skill in st.session_state.jd_skills.get("technical", []):
        primary_name = normalize_skill_name(jd_skill.get("name", jd_skill))
        importance = jd_skill.get("importance", 3)
        status = "Matched" if primary_name in [normalize_skill_name(s) for s in matched_skills] else "Missing"
        secondary = jd_skill.get("secondary", [])
        evidence = st.session_state.resume_skills.get("evidence", {}).get(primary_name, [])

        skill_table.append({
            "JD Requirement": primary_name,
            "Importance": importance,
            "Status": status,
            "Resume Evidence": ", ".join(evidence) if evidence else "None",
            "Secondary Keywords": ", ".join(secondary) if secondary else "None"
        })

    st.dataframe(pd.DataFrame(skill_table), use_container_width=True, hide_index=True, height=500)

# -------------------------------------------------
# Sidebar
# -------------------------------------------------

st.sidebar.title("AI Resume–JD Assistant")
st.sidebar.markdown("### History")
st.sidebar.caption("History will be added with SQLite later.")
st.sidebar.markdown("---")
st.sidebar.caption("Current mode: English baseline")
st.sidebar.caption("Frontend: Streamlit")
st.sidebar.caption("Backend: FastAPI")
st.sidebar.caption("LLM: OpenRouter")


# -------------------------------------------------
# Main page
# -------------------------------------------------

st.markdown('<div class="app-title">AI Resume–JD Matching Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Upload a resume, paste a target job description, and analyze the match.</div>',
    unsafe_allow_html=True,
)

left_col, right_col = st.columns([0.95, 1.05], gap="large")


# -------------------------------------------------
# Left panel: input
# -------------------------------------------------

with left_col:
    st.markdown('<div class="panel-title">📤 Upload Resume</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Resume file",
        type=["pdf", "docx", "doc", "txt"],
        label_visibility="collapsed",
        help="PDF supports direct visual preview. DOC/DOCX require LibreOffice for visual preview. TXT uses paper-style preview.",
    )

    if uploaded_file is not None:
        st.session_state.resume_filename = uploaded_file.name
        st.session_state.resume_bytes = uploaded_file.getvalue()
        st.session_state.resume_type = uploaded_file.type or ""

        st.success(f"Selected: {uploaded_file.name}")

        if st.button("Preview Resume", use_container_width=True):
            show_resume_preview_dialog()

    st.markdown("---")

    st.markdown('<div class="panel-title">🎯 Target Job</div>', unsafe_allow_html=True)

    st.session_state.job_title = st.text_input(
        "Target Job Title",
        value=st.session_state.job_title,
        placeholder="e.g., Junior AI Application Engineer",
    )

    st.session_state.company_name = st.text_input(
        "Company Name",
        value=st.session_state.company_name,
        placeholder="Optional",
    )

    jd_input = st.text_area(
        "Job Description",
        value=st.session_state.jd_text,
        height=260,
        placeholder="Paste the target job description here...",
    )

    if jd_input != st.session_state.jd_text:
        st.session_state.jd_text = jd_input
        st.session_state.jd_clean = ""
        st.session_state.jd_skills = DEFAULT_SKILLS.copy()
        st.session_state.match_result = None
        st.session_state.llm_result = None

    if st.button("Start Analysis", use_container_width=True):
        run_full_analysis(uploaded_file)


# -------------------------------------------------
# Right panel: result
# -------------------------------------------------

with right_col:
    st.markdown('<div class="panel-title">📊 Analysis Result</div>', unsafe_allow_html=True)

    match_result = st.session_state.match_result or {}
    llm_result = st.session_state.llm_result or {}

    if not match_result and not llm_result:
        st.info("Upload a resume, paste a JD, and click Start Analysis to view results.")
    else:
        semantic_score = match_result.get("match_score", 0)

        st.markdown(f'<div class="score-circle">{semantic_score:.0f}%</div>', unsafe_allow_html=True)
        st.markdown('<div class="score-label">Semantic Match Score</div>', unsafe_allow_html=True)

        resume_count = match_result.get("resume_skill_count", 0)
        jd_count = match_result.get("jd_skill_count", 0)
        matched_count = match_result.get("overlap_count", 0)

        st.markdown(
            f"""
            <div class="metric-row">
                <div class="mini-metric">
                    <div class="mini-metric-value">{resume_count}</div>
                    <div class="mini-metric-label">Resume Skills</div>
                </div>
                <div class="mini-metric">
                    <div class="mini-metric-value">{jd_count}</div>
                    <div class="mini-metric-label">JD Skills</div>
                </div>
                <div class="mini-metric">
                    <div class="mini-metric-value">{matched_count}</div>
                    <div class="mini-metric-label">Matched Skills</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Skill Match Analysis")

        skill_left, skill_right = st.columns(2)

        with skill_left:
            resume_nlp_tech = st.session_state.resume_skills.get("technical", [])
            resume_llm_primary = st.session_state.llm_result.get("resume_skills", {}).get("primary", [])

            resume_primary_sorted = merge_and_rank_skills(resume_nlp_tech, resume_llm_primary)

            resume_nlp_tools = st.session_state.resume_skills.get("tools", [])
            resume_llm_tools = st.session_state.llm_result.get("resume_skills", {}).get("tools", [])
            resume_tools_sorted = merge_and_rank_skills(resume_nlp_tools, resume_llm_tools)

            st.markdown("**Resume Technical Skills**")
            render_tags(resume_primary_sorted, "tag-blue")
            st.markdown("**Resume Tools**")
            render_tags(resume_tools_sorted, "tag-green")
            

        with skill_right:
            jd_nlp_tech = st.session_state.jd_skills.get("technical", [])
            jd_llm_primary = st.session_state.llm_result.get("jd_skills", {}).get("primary", [])

            jd_primary_sorted = merge_and_rank_skills(jd_nlp_tech, jd_llm_primary)

            jd_nlp_tools = st.session_state.jd_skills.get("tools", [])
            jd_llm_tools = st.session_state.llm_result.get("jd_skills", {}).get("tools", [])

            jd_tools_sorted = merge_and_rank_skills(jd_nlp_tools, jd_llm_tools)

            st.markdown("**JD Technical Skills**")
            render_tags(jd_primary_sorted, "tag-orange")
            st.markdown("**JD Tools**")
            render_tags(jd_tools_sorted, "tag-red")
            

        ranked_missing = match_result.get("ranked_missing_skills", [])

        matched_skills = merge_skill_lists(
            match_result.get("matched_skills", []),
            st.session_state.llm_result.get("matched_skills", [])
        )

        missing_skills = merge_skill_lists(
            match_result.get("missing_skills", []),
            st.session_state.llm_result.get("missing_skills", [])
        )

        # 左右列展示
        matched_col, missing_col = st.columns(2)

        with matched_col:
            st.markdown("**Matched Requirements**")
            render_tags(matched_skills, "tag-blue")

        with missing_col:
            st.markdown("**Missing / Weak Requirements**")
            render_tags(missing_skills, "tag-red")

        st.markdown("### Missing Skills")

        if ranked_missing:
            render_missing_skill_rows(ranked_missing)
        else:
            st.success("No missing skills detected by the traditional matcher.")

        if llm_result:
            st.markdown("### LLM-based Result")

            llm_col1, llm_col2, llm_col3 = st.columns(3)

            with llm_col1:
                st.metric("LLM Matched", llm_result.get("overlap_count", 0))
            with llm_col2:
                st.metric("Resume LLM Skills", llm_result.get("resume_skill_count", 0))
            with llm_col3:
                st.metric("JD LLM Skills", llm_result.get("jd_skill_count", 0))

            st.markdown("**LLM Matched Skills**")
            render_tags(llm_result.get("matched_skills", []), "tag-blue")

            st.markdown("**LLM Missing Skills**")
            render_tags(llm_result.get("missing_skills", []), "tag-red")

            if st.button("View LLM Skill Details", use_container_width=True):
                show_llm_skill_dialog()

        st.markdown("---")

        report_text = build_simple_markdown_report()
        st.download_button(
            label="Download Markdown Report",
            data=report_text,
            file_name="resume_jd_matching_report.md",
            mime="text/markdown",
            use_container_width=True,
        )