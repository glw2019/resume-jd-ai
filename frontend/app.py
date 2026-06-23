import os
import re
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

EMPTY_EXTRACTION = {
    "skill_groups": [],
    "primary": [],
    "secondary": [],
    "nlp_tags": {
        "technical": [],
        "tools": [],
        "soft_skills": [],
        "credentials": [],
    },
    "status": "empty",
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

    .skill-group-row {
        margin-bottom: 0.85rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid #f3f4f6;
    }

    .skill-group-header {
        display: flex;
        align-items: center;
        gap: 0.35rem;
        flex-wrap: nowrap;
    }

    .skill-meta-stack {
        display: flex;
        flex-direction: column;
        align-items: flex-start;
        justify-content: center;
        gap: 0.12rem;
        min-width: 4.5rem;
        padding-top: 0.12rem;
        line-height: 1.25;
    }

    .skill-secondary-panel {
        margin-top: 0.45rem;
        padding-left: 1.6rem;
        line-height: 1.6;
    }

    .skill-chevron {
        color: #9ca3af;
        font-size: 0.82rem;
        font-weight: 600;
        line-height: 1;
        user-select: none;
        display: inline-block;
        min-width: 0.75rem;
        padding-top: 0.42rem;
    }

    /* Primary pill = real toggle; styled like .tag.tag-blue */
    div[class*="st-key-prim_"] button {
        background: #eff6ff !important;
        border: 1px solid #bfdbfe !important;
        color: #1d4ed8 !important;
        border-radius: 999px !important;
        box-shadow: none !important;
        min-height: unset !important;
        height: auto !important;
        padding: 0.28rem 0.58rem !important;
        font-size: 0.84rem !important;
        font-weight: 400 !important;
        width: auto !important;
    }

    div[class*="st-key-prim_"] button:hover {
        background: #dbeafe !important;
        border-color: #93c5fd !important;
        color: #1e40af !important;
    }

    div[class*="st-key-prim_"] button p {
        font-size: 0.84rem !important;
        line-height: 1.35 !important;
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
        "resume_extraction": None,
        "jd_extraction": None,
        "primary_match_pairs": [],
        "admin_log_detail": None,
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

def stars_display(count: int) -> str:
    try:
        count = int(count)
    except Exception:
        count = 0
    count = max(0, min(5, count))
    return "★" * count if count > 0 else ""


def _groups_from_ext(ext: dict) -> list:
    return ext.get("skill_groups") or ext.get("primary") or []


_REQ_TYPE_META = {
    "core": ("Core", "#dc2626"),          # 鲜红，强调必备
    "supporting": ("Supporting", "#ea580c"),  # 明橙，与 Core 拉开
    "nice_to_have": ("Nice-to-have", "#eab308"),  # 亮黄，与 Core / Supporting 亮度接近
}


def _skill_group_state_key(panel_key: str, index: int, name: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_]", "_", name)[:40]
    return f"skill_exp_{panel_key}_{index}_{safe}"


def _build_meta_stack_html(g: dict, show_req_type: bool) -> str:
    parts = []
    if show_req_type:
        rt = g.get("requirement_type")
        if rt in _REQ_TYPE_META:
            label, color = _REQ_TYPE_META[rt]
            parts.append(
                f'<span style="color:{color};font-size:0.75rem;font-weight:600;">{html.escape(label)}</span>'
            )
    if g.get("nlp_verified"):
        reasons = g.get("nlp_verify_reasons") or []
        tip = "NLP checkmark: " + ", ".join(reasons) if reasons else "NLP vocabulary verified"
        parts.append(
            f'<span style="color:#047857;font-size:0.75rem;font-weight:600;" '
            f'title="{html.escape(tip)}">Keyword✓</span>'
        )
    if not parts:
        return ""
    return (
        '<div class="skill-meta-stack">'
        + "".join(parts)
        + "</div>"
    )


def render_skill_groups(
    groups,
    empty_text="No skills extracted yet.",
    show_req_type=False,
    panel_key="skills",
):
    """Primary rows with collapsible secondary; meta labels (Core / Keyword✓) in a side column."""
    if not groups:
        st.caption(empty_text)
        return

    vis_idx = 0
    for g in groups:
        if not isinstance(g, dict):
            continue
        prim = g.get("primary") or {}
        name = prim.get("name") if isinstance(prim, dict) else g.get("name", "")
        if not name:
            continue

        secondary = g.get("secondary") or []
        state_key = _skill_group_state_key(panel_key, vis_idx, name)
        vis_idx += 1
        if state_key not in st.session_state:
            st.session_state[state_key] = False

        expanded = st.session_state[state_key]
        chevron = "▼" if expanded else ">"
        has_secondary = bool(secondary)

        col_chevron, col_main, col_meta = st.columns([0.05, 0.70, 0.22], gap="small")

        with col_chevron:
            hint = chevron if has_secondary else "·"
            st.markdown(
                f'<span class="skill-chevron" aria-hidden="true">{hint}</span>',
                unsafe_allow_html=True,
            )

        with col_main:
            if has_secondary:
                if st.button(
                    str(name),
                    key=f"prim_{state_key}",
                    help="Click to expand or collapse secondary skills",
                    type="secondary",
                ):
                    st.session_state[state_key] = not expanded
                    st.rerun()
            else:
                st.markdown(
                    f'<span class="tag tag-blue">{html.escape(str(name))}</span>',
                    unsafe_allow_html=True,
                )

        with col_meta:
            meta_html = _build_meta_stack_html(g, show_req_type)
            if meta_html:
                st.markdown(meta_html, unsafe_allow_html=True)

        if expanded:
            if has_secondary:
                sec_html = ""
                for s in secondary:
                    sec_html += (
                        f'<span class="tag tag-green" style="font-size:0.8rem;'
                        f'margin:0.12rem 0.2rem 0.12rem 0;">{html.escape(str(s))}</span>'
                    )
            else:
                sec_html = '<span style="color:#9ca3af;font-size:0.8rem;">—</span>'
            st.markdown(
                f'<div class="skill-secondary-panel">{sec_html}</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            '<hr style="margin:0.75rem 0 0.5rem;border:none;border-top:1px solid #f3f4f6;">',
            unsafe_allow_html=True,
        )


render_primary_skills = render_skill_groups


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

def extract_skills_enhanced(text: str, source_type: str = "unknown"):
    if not text or not text.strip():
        return EMPTY_EXTRACTION.copy()

    resp = session.post(
        f"{API_URL}/extract_skills_enhanced",
        json={"text": text, "source_type": source_type},
        timeout=180,
    )

    if resp.status_code == 200:
        return resp.json()

    show_backend_error(resp, "Failed to extract skills.")
    return EMPTY_EXTRACTION.copy()


def call_verify_extractions():
    return session.post(
        f"{API_URL}/verify_extractions",
        json={
            "resume_extraction": st.session_state.resume_extraction,
            "jd_extraction": st.session_state.jd_extraction,
        },
        timeout=60,
    )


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


def run_full_analysis(uploaded_file):
    """
    Extraction pipeline (matching deferred):
    1. Parse resume  2. Submit JD  3–4. LLM+NLP extract each side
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

        status.info("Extracting resume skills (LLM + NLP)...")
        st.session_state.resume_extraction = extract_skills_enhanced(
            st.session_state.resume_text, source_type="resume"
        )
        progress.progress(65)

        if st.session_state.resume_extraction.get("status") == "timeout":
            st.warning(st.session_state.resume_extraction.get("error_msg", "Resume LLM timeout."))
            return

        status.info("Extracting JD skills (LLM + NLP)...")
        st.session_state.jd_extraction = extract_skills_enhanced(
            st.session_state.jd_clean, source_type="jd"
        )
        progress.progress(100)

        if st.session_state.jd_extraction.get("status") == "timeout":
            st.warning(st.session_state.jd_extraction.get("error_msg", "JD LLM timeout."))
            return

        status.info("Cross-verifying resume vs JD (secondary skills)...")
        verify_resp = call_verify_extractions()
        if verify_resp.status_code == 200:
            verified = verify_resp.json()
            st.session_state.resume_extraction = verified.get(
                "resume_extraction", st.session_state.resume_extraction
            )
            st.session_state.jd_extraction = verified.get(
                "jd_extraction", st.session_state.jd_extraction
            )
            st.session_state.primary_match_pairs = verified.get("primary_match_pairs", [])
        else:
            show_backend_error(verify_resp, "Cross-verification failed.")
            st.session_state.primary_match_pairs = []

        status.success("Skill extraction completed.")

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
    def _lines(label, ext):
        out = [f"## {label} Skill Groups"]
        for g in _groups_from_ext(ext or {}):
            if not isinstance(g, dict):
                continue
            prim = g.get("primary") or {}
            pname = prim.get("name") if isinstance(prim, dict) else g.get("name", "")
            out.append(f"- **{pname}**")
            for s in g.get("secondary") or []:
                out.append(f"  - {s}")
        return out or [f"## {label} Skill Groups", "- (none)"]

    resume_ext = st.session_state.resume_extraction or {}
    jd_ext = st.session_state.jd_extraction or {}

    lines = [
        "# AI Resume–JD Skill Extraction Report",
        "",
        f"**Job Title:** {st.session_state.job_title or 'N/A'}",
        f"**Company:** {st.session_state.company_name or 'N/A'}",
        f"**Resume File:** {st.session_state.resume_filename or 'N/A'}",
        "",
        *_lines("Resume", resume_ext),
        "",
        *_lines("JD", jd_ext),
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

# @st.dialog("LLM Skill Details")
# def show_llm_skill_dialog():
#     llm_result = st.session_state.llm_result or {}

#     resume_skills = safe_list(llm_result.get("resume_skills", []))
#     jd_skills = safe_list(llm_result.get("jd_skills", []))

#     max_len = max(len(resume_skills), len(jd_skills), 1)

#     resume_col = resume_skills + [""] * (max_len - len(resume_skills))
#     jd_col = jd_skills + [""] * (max_len - len(jd_skills))

#     df = pd.DataFrame(
#         {
#             "Resume LLM Skills": resume_col,
#             "JD LLM Skills": jd_col,
#         }
#     )

#     st.dataframe(
#         df,
#         use_container_width=True,
#         hide_index=True,
#         height=520,
#     )

@st.dialog("Extraction Details")
def show_extraction_details_dialog():
    rows = []
    for label, ext in (
        ("Resume", st.session_state.resume_extraction or {}),
        ("JD", st.session_state.jd_extraction or {}),
    ):
        for g in _groups_from_ext(ext):
            if not isinstance(g, dict):
                continue
            prim = g.get("primary") or {}
            pname = prim.get("name") if isinstance(prim, dict) else g.get("name")
            rows.append({
                "source": label,
                "name": pname,
                "importance": prim.get("importance") if isinstance(prim, dict) else g.get("importance"),
                "secondary": ", ".join(g.get("secondary") or []),
                "requirement_type": g.get("requirement_type"),
                "nlp_verify_reasons": ", ".join(g.get("nlp_verify_reasons") or []),
                "primary_vocab": ", ".join(g.get("matched_vocab_tags") or []),
                "nlp_attached": ", ".join(g.get("nlp_attached_tags") or []),
                "reliability": g.get("reliability"),
            })
    if not rows:
        st.info("No extraction details available.")
        return
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, height=520)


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

with st.sidebar.expander("后台提取日志", expanded=False):
    try:
        logs_resp = session.get(f"{API_URL}/admin/extraction_logs", params={"limit": 20}, timeout=15)
        if logs_resp.status_code != 200:
            st.caption("无法加载日志。")
        else:
            logs = logs_resp.json().get("logs", [])
            if not logs:
                st.caption("暂无提取记录。")
            else:
                options = {
                    f"{x.get('created_at', '')[:19]} | {x.get('source_type')} | {x.get('id', '')[:8]}": x.get("id")
                    for x in logs
                }
                pick = st.selectbox("选择记录", list(options.keys()))
                if st.button("查看详情", use_container_width=True):
                    lid = options[pick]
                    detail = session.get(f"{API_URL}/admin/extraction_logs/{lid}", timeout=15)
                    if detail.status_code == 200:
                        st.session_state.admin_log_detail = detail.json()
                    else:
                        st.error("加载失败")
            if st.session_state.get("admin_log_detail"):
                d = st.session_state.admin_log_detail
                st.markdown(f"**ID** `{d.get('id')}`")
                st.markdown(f"**来源** {d.get('source_type')} · **状态** {d.get('status')}")
                nlp_tags = d.get("nlp_tags") or {}
                if nlp_tags:
                    st.markdown("**NLP 词表命中**")
                    nlp_cols = st.columns(4)
                    for col, (label, key) in zip(
                        nlp_cols,
                        (
                            ("Technical", "technical"),
                            ("Tools", "tools"),
                            ("Soft", "soft_skills"),
                            ("Credentials", "credentials"),
                        ),
                    ):
                        with col:
                            hits = nlp_tags.get(key) or []
                            st.caption(f"{label} ({len(hits)})")
                            if hits:
                                st.write(", ".join(hits[:12]) + ("…" if len(hits) > 12 else ""))
                            else:
                                st.caption("—")
                if d.get("primary_details"):
                    st.dataframe(pd.DataFrame(d["primary_details"]), hide_index=True, use_container_width=True)
                st.caption("完整 JSON 见 `data/extraction_logs/`")
    except Exception as ex:
        st.caption(f"日志不可用: {ex}")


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
        st.session_state.resume_extraction = None
        st.session_state.jd_extraction = None
        st.session_state.primary_match_pairs = []

    if st.button("Start Analysis", use_container_width=True):
        run_full_analysis(uploaded_file)


# -------------------------------------------------
# Right panel: result
# -------------------------------------------------

with right_col:
    st.markdown('<div class="panel-title">Skill Extraction</div>', unsafe_allow_html=True)

    resume_ext = st.session_state.resume_extraction or {}
    jd_ext = st.session_state.jd_extraction or {}

    if resume_ext.get("status") == "timeout":
        st.warning(resume_ext.get("error_msg", "Resume LLM timeout."))
    if jd_ext.get("status") == "timeout":
        st.warning(jd_ext.get("error_msg", "JD LLM timeout."))



    if not resume_ext and not jd_ext:
        st.info("Upload a resume, paste a JD, and click Start Analysis to extract skills.")
    else:
        st.caption(
            "点击蓝色 **Primary** 标签展开/收起 Secondary（左侧 **>** / **▼** 仅作提示）。"
            " Resume 为求职优势；JD 按 core → supporting → nice_to_have 排序。"
            " 右侧小字为要求类型（Core / Supporting / Nice-to-have）与 **Keyword✓**（同文档）：Primary 命中词表，"
            "或该 Primary 下 ≥2 个 Secondary 命中词表。词表未覆盖项会并入最相近 Primary 的 Secondary。"
        )
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("**Resume — Primary & Secondary**")
            render_skill_groups(
                _groups_from_ext(resume_ext),
                show_req_type=False,
                panel_key="resume",
            )
        with col_r:
            st.markdown("**JD — Main Requirements & Secondary**")
            render_skill_groups(
                _groups_from_ext(jd_ext),
                show_req_type=True,
                panel_key="jd",
            )

        pairs = st.session_state.get("primary_match_pairs") or resume_ext.get("primary_match_pairs") or []
        if pairs:
            with st.expander("Resume↔JD 主技能配对（跨文档参考）", expanded=False):
                st.dataframe(pd.DataFrame(pairs), use_container_width=True, hide_index=True)
        if resume_ext.get("primary") or jd_ext.get("primary"):
            if st.button("View extraction details table", use_container_width=True):
                show_extraction_details_dialog()
        st.markdown("---")
        st.download_button(
            label="Download Markdown Report",
            data=build_simple_markdown_report(),
            file_name="resume_jd_skill_extraction_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
