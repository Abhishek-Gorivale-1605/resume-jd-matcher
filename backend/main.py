"""
main.py
-------
The FastAPI app. This is the single entry point that ties together:
  parsers.py     -> get clean text from uploads
  embeddings.py  -> compute similarity scores
  llm_analysis.py -> explain the weak spots

Why put this behind an API instead of just calling the functions directly
from Streamlit? Two reasons:
1. Separation of concerns -- the frontend shouldn't need to know HOW matching
   works, just that it can POST a resume+JD and get a result back.
2. If we ever want a different frontend (mobile app, browser extension,
   whatever) later, the backend already works as a standalone service.
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Union

from parsers import extract_text_from_pdf, prepare_text
from embeddings import compute_match_score
from llm_analysis import get_gap_analysis

app = FastAPI(title="Resume-JD Matcher API")

# CORS: allows the Streamlit frontend (running on a different port/origin)
# to actually call this API from the browser. Without this, browsers block
# the request by default for security reasons.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # fine for a personal project; lock this down if you ever deploy publicly
    allow_methods=["*"],
    allow_headers=["*"],
)


class MatchResponse(BaseModel):
    """
    Defines the exact shape of what this endpoint returns.
    FastAPI uses this to auto-validate and auto-document the response --
    you get a working API doc page for free at /docs.
    """
    overall_score: float
    jd_chunk_scores: list[dict]
    suggestions: list[dict]


def _extract_resume_text(resume_file: UploadFile | None, resume_text: str | None) -> str:
    """
    Resume can arrive as either an uploaded PDF file OR pasted text.
    This function figures out which one we got and returns clean text
    either way -- keeps the main endpoint function simple.
    """
    if resume_file is not None:
        file_bytes = resume_file.file.read()
        return extract_text_from_pdf(file_bytes)
    if resume_text:
        return prepare_text(resume_text)
    raise HTTPException(status_code=400, detail="Provide either a resume file or resume text.")


@app.post("/match", response_model=MatchResponse)
async def match_resume_to_jd(
    jd_text: str = Form(...),
    resume_text: str | None = Form(None),
    resume_file: Union[UploadFile, str, None] = File(None),
):
    """
    Main endpoint. Accepts:
      - jd_text: pasted job description (required)
      - resume_text: pasted resume text (optional if resume_file given)
      - resume_file: uploaded PDF resume (optional if resume_text given)

    Returns the overall match score, per-requirement scores, and
    LLM-generated suggestions for the weakest matches.

    Note: resume_file is typed as Union[UploadFile, str, None] instead of
    just UploadFile | None because Swagger's UI sends an empty string ""
    when a file field is left untouched, rather than omitting it entirely.
    We normalize that below.
    """
    if isinstance(resume_file, str):
        resume_file = None  # Swagger sent "" for an untouched file field
    resume_clean = _extract_resume_text(resume_file, resume_text)
    jd_clean = prepare_text(jd_text)

    if not resume_clean.strip() or not jd_clean.strip():
        raise HTTPException(status_code=400, detail="Resume or JD text was empty after processing.")

    match_result = compute_match_score(resume_clean, jd_clean)
    analysis = get_gap_analysis(resume_clean, match_result["jd_chunk_scores"])

    return MatchResponse(
        overall_score=match_result["overall_score"],
        jd_chunk_scores=match_result["jd_chunk_scores"],
        suggestions=analysis["suggestions"],
    )


@app.get("/")
async def health_check():
    """Simple endpoint to confirm the server is running."""
    return {"status": "ok", "message": "Resume-JD Matcher API is running"}
