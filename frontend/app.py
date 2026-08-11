"""
app.py (Streamlit frontend)
----------------------------
This is the UI layer. It does NOT contain any matching/AI logic itself --
it just collects input from the user, POSTs it to our FastAPI backend
(main.py), and renders whatever comes back.

Why keep the UI this "dumb"? Because the backend already works as a
standalone API (we tested it via Swagger). If we ever build a different
frontend later -- a browser extension, a mobile app -- none of the actual
matching logic needs to change. The UI is just a client.
"""

import streamlit as st
import requests

BACKEND_URL = "http://127.0.0.1:8000/match"

st.set_page_config(page_title="Resume-JD Matcher", page_icon="\U0001F4C4", layout="wide")

st.title("\U0001F4C4 Resume \u2194 Job Description Matcher")
st.caption(
    "Paste a job description and your resume to see how well they match, "
    "and get AI-generated suggestions to close the gaps."
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Job Description")
    jd_text = st.text_area(
        "Paste the job description here",
        height=300,
        placeholder="e.g. Looking for a backend developer with experience in...",
    )

with col2:
    st.subheader("Your Resume")
    resume_text = st.text_area(
        "Paste your resume text here",
        height=300,
        placeholder="e.g. Built a REST API backend using Node.js...",
    )

analyze_clicked = st.button("Analyze Match", type="primary", use_container_width=True)

if analyze_clicked:
    if not jd_text.strip() or not resume_text.strip():
        st.error("Please fill in both the job description and resume before analyzing.")
    else:
        # This spinner matters for UX: the request can take a few seconds
        # (embedding computation + an LLM call), so the user needs feedback
        # that something is actually happening rather than the page looking frozen.
        with st.spinner("Computing match score and generating suggestions..."):
            try:
                response = requests.post(
                    BACKEND_URL,
                    data={"jd_text": jd_text, "resume_text": resume_text},
                    timeout=60,
                )
                response.raise_for_status()
                result = response.json()
            except requests.exceptions.ConnectionError:
                st.error(
                    "Could not connect to the backend. Make sure it's running "
                    "with `uvicorn main:app` in a separate terminal."
                )
                st.stop()
            except requests.exceptions.HTTPError as e:
                st.error(f"Backend returned an error: {e}")
                st.stop()

        # ---- Overall score ----
        score = result["overall_score"]
        st.divider()
        st.subheader("Overall Match Score")
        st.progress(min(score / 100, 1.0))
        st.metric(label="Match", value=f"{score}%")

        # ---- Suggestions (the LLM-generated, actionable part) ----
        st.subheader("\U0001F4A1 Suggestions to Improve Your Match")
        for suggestion in result["suggestions"]:
            gap_label = "\U0001F3F7\uFE0F Phrasing gap" if suggestion["gap_type"] == "phrasing" else "\u26A0\uFE0F Genuine gap"
            with st.expander(f"{gap_label} \u2014 {suggestion['jd_requirement']}"):
                st.write(suggestion["suggestion"])

        # ---- Full breakdown (the raw embedding scores, for transparency) ----
        with st.expander("See full requirement-by-requirement breakdown"):
            for item in result["jd_chunk_scores"]:
                st.write(f"**{item['similarity']:.2f}** \u2014 {item['jd_requirement']}")
                st.caption(f"Best match in resume: \"{item['best_matching_resume_line']}\"")
