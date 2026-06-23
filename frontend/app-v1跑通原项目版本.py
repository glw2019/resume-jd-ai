import streamlit as st
import requests
import pandas as pd
from textwrap import shorten
import os

os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

session = requests.Session()
session.trust_env = False


API_URL = "http://127.0.0.1:8000"

DEFAULT_SKILLS = {
    "technical": [],
    "tools": [],
    "soft_skills": [],
    "other_phrases": []
}

st.set_page_config(page_title="AI Resume–JD Matcher", layout="wide")


def init_state():
    if "resume_text" not in st.session_state:
        st.session_state.resume_text = ""
    if "jd_text" not in st.session_state:
        st.session_state.jd_text = ""
    if "jd_clean" not in st.session_state:
        st.session_state.jd_clean = ""
    if "resume_skills" not in st.session_state:
        st.session_state.resume_skills = DEFAULT_SKILLS.copy()
    if "jd_skills" not in st.session_state:
        st.session_state.jd_skills = DEFAULT_SKILLS.copy()
    if "match_result" not in st.session_state:
        st.session_state.match_result = None
    if "llm_result" not in st.session_state:
        st.session_state.llm_result = None


def show_backend_error(resp, fallback_message):
    try:
        detail = resp.json()
    except Exception:
        detail = resp.text
    st.error(f"{fallback_message} Status code: {resp.status_code}")
    st.code(str(detail))


def extract_skills(text):
    if not text or not text.strip():
        return DEFAULT_SKILLS.copy()

    resp = session.post(
        f"{API_URL}/extract_skills",
        json={"text": text},
        timeout=60
    )

    if resp.status_code == 200:
        return resp.json()

    show_backend_error(resp, "Failed to extract skills.")
    return DEFAULT_SKILLS.copy()


init_state()

# ---------------- Sidebar ----------------

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to:", ["🏠 Home", "📄 Resume Parser"])

# ---------------- Home ----------------

if page == "🏠 Home":
    st.title("Welcome to AI Resume–JD Matcher")

    st.markdown(
        """
        ### What this app does

        - Upload your **resume**
        - Paste a **job description (JD)**
        - See **skill categorization**: Technical / Tools / Soft skills
        - Get **semantic matching scores** and missing skills
        - Compare traditional NLP and LLM-based analysis

        ---

        ### Why use this tool?

        - Quickly tailor your resume for a job
        - Identify missing skills
        - Benchmark your resume against a target JD
        """
    )

# ---------------- Resume Parser ----------------

elif page == "📄 Resume Parser":
    st.title("AI Resume–JD Matcher")
    st.write("Upload resume, paste JD, and analyze matching skills and missing requirements.")

    # ---------------- Upload Resume ----------------

    st.header("1) Upload Resume")

    uploaded_file = st.file_uploader(
        "Upload resume (PDF/DOCX/TXT)",
        type=["pdf", "docx", "txt"]
    )

    if uploaded_file is not None:
        if st.button("Parse Resume"):
            try:
                file_bytes = uploaded_file.getvalue()
                files = {
                    "file": (
                        uploaded_file.name,
                        file_bytes,
                        uploaded_file.type or "application/octet-stream"
                    )
                }

                resp = session.post(
                    f"{API_URL}/upload_resume",
                    files=files,
                    timeout=120
                )

                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state.resume_text = data.get("full_text", "")
                    st.session_state.resume_skills = extract_skills(st.session_state.resume_text)
                    st.success("Resume parsed successfully.")

                    with st.expander("Preview extracted resume text", expanded=False):
                        st.write(shorten(st.session_state.resume_text, width=1500, placeholder="..."))
                else:
                    show_backend_error(resp, "Failed to upload/parse resume.")
            except Exception as e:
                st.error("Failed to upload/parse resume.")
                st.exception(e)

    if st.session_state.resume_text:
        st.info("Resume text is available in session.")

    # ---------------- Paste JD ----------------

    st.header("2) Paste Job Description")

    jd_input = st.text_area(
        "Paste JD here",
        value=st.session_state.jd_text,
        height=260
    )

    st.session_state.jd_text = jd_input

    if st.button("Extract JD & Skills"):
        if not st.session_state.jd_text.strip():
            st.error("Paste a job description first.")
        else:
            try:
                jd_resp = session.post(
                    f"{API_URL}/submit_jd",
                    data={"jd_text": st.session_state.jd_text},
                    timeout=60
                )

                if jd_resp.status_code == 200:
                    st.session_state.jd_clean = jd_resp.json().get("full_text", "")
                    st.session_state.jd_skills = extract_skills(st.session_state.jd_clean)
                    st.success("JD accepted and skills extracted.")

                    with st.expander("Preview cleaned JD text", expanded=False):
                        st.write(shorten(st.session_state.jd_clean, width=1500, placeholder="..."))
                else:
                    show_backend_error(jd_resp, "Failed to submit JD.")
            except Exception as e:
                st.error("Failed to submit JD.")
                st.exception(e)

    # ---------------- Show categorized skills ----------------

    st.header("Detected Skills")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Resume: Detected skills")

        with st.expander("Technical", expanded=False):
            st.write(st.session_state.resume_skills.get("technical", []))

        with st.expander("Tools", expanded=False):
            st.write(st.session_state.resume_skills.get("tools", []))

        with st.expander("Soft skills", expanded=False):
            st.write(st.session_state.resume_skills.get("soft_skills", []))

        with st.expander("Other phrases", expanded=False):
            st.write(st.session_state.resume_skills.get("other_phrases", []))

    with col2:
        st.subheader("JD: Detected skills")

        with st.expander("Technical", expanded=False):
            st.write(st.session_state.jd_skills.get("technical", []))

        with st.expander("Tools", expanded=False):
            st.write(st.session_state.jd_skills.get("tools", []))

        with st.expander("Soft skills", expanded=False):
            st.write(st.session_state.jd_skills.get("soft_skills", []))

        with st.expander("Other phrases", expanded=False):
            st.write(st.session_state.jd_skills.get("other_phrases", []))

    # ---------------- Match ----------------

    st.header("3) Match & Analyze")

    if st.button("Match Now"):
        if not st.session_state.resume_text.strip():
            st.error("Please parse a resume first.")
        elif not st.session_state.jd_text.strip():
            st.error("Please paste a job description first.")
        else:
            try:
                match_resp = session.post(
                    f"{API_URL}/match",
                    data={
                        "resume_text": st.session_state.resume_text,
                        "jd_text": st.session_state.jd_text
                    },
                    timeout=120
                )

                if match_resp.status_code == 200:
                    st.session_state.match_result = match_resp.json()
                    st.success("Matching completed.")
                else:
                    show_backend_error(match_resp, "Matching failed.")
            except Exception as e:
                st.error("Matching failed.")
                st.exception(e)

    # Always display the latest saved match result
    if st.session_state.match_result:
        result = st.session_state.match_result

        score = result.get("match_score", 0)
        st.metric("Semantic match score", f"{score:.2f}")

        resume_count = result.get("resume_skill_count", 0)
        jd_count = result.get("jd_skill_count", 0)
        overlap = result.get("overlap_count", 0)

        st.subheader("Skill overlap")

        df = pd.DataFrame(
            {
                "Metric": ["Resume skills", "JD skills", "Matched skills"],
                "Count": [resume_count, jd_count, overlap]
            }
        ).set_index("Metric")

        st.table(df)
        st.bar_chart(df)

        st.subheader("Top missing skills")

        ranked = result.get("ranked_missing_skills", [])
        if ranked:
            st.table(pd.DataFrame(ranked).head(10))
        else:
            st.write("No missing skills detected.")

        st.subheader("Raw missing skills")
        st.write(result.get("missing_skills", []))

    # ---------------- LLM Match ----------------

    st.header("4) LLM-based Match & Analysis")

    st.warning("Only use this if your OpenRouter key is correctly configured.")

    if st.button("Run LLM-based Match"):
        if not st.session_state.resume_text.strip():
            st.error("Please parse a resume first.")
        elif not st.session_state.jd_text.strip():
            st.error("Please paste a job description first.")
        else:
            try:
                llm_resp = session.post(
                    f"{API_URL}/llm_extract_and_match",
                    data={
                        "resume_text": st.session_state.resume_text,
                        "jd_text": st.session_state.jd_text
                    },
                    timeout=180
                )

                if llm_resp.status_code == 200:
                    st.session_state.llm_result = llm_resp.json()
                    st.success("LLM-based matching completed.")
                else:
                    show_backend_error(llm_resp, "LLM-based matching failed.")
            except Exception as e:
                st.error("LLM-based matching failed.")
                st.exception(e)

    # Always display the latest saved LLM result
    if st.session_state.llm_result:
        llm_result = st.session_state.llm_result

        st.metric("LLM Overlap Count", llm_result.get("overlap_count", 0))

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Resume LLM Skills")
            st.write(llm_result.get("resume_skills", []))

        with col2:
            st.subheader("JD LLM Skills")
            st.write(llm_result.get("jd_skills", []))

        st.subheader("Matched Skills")
        st.write(llm_result.get("matched_skills", []))

        st.subheader("Missing Skills")
        st.write(llm_result.get("missing_skills", []))