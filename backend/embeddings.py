"""
embeddings.py
-------------
This is where the "semantic matching" actually happens.

Core idea: instead of checking if the exact word "Python" appears in both
the resume and the JD (keyword matching -- what old ATS systems did),
we convert both texts into vectors (embeddings) that capture MEANING.

Two phrases with similar meaning end up close together in vector space,
even if they don't share exact words. Example:
  "built REST APIs"  and  "developed backend web services"
share almost no words, but a good embedding model places them close together
because they mean roughly the same thing. That's the whole value-add over
keyword matching.

We use `all-MiniLM-L6-v2`: small, fast, runs on CPU, free, and good enough
for this use case. Bigger embedding models exist but are overkill here.
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Loaded once at startup, not per-request -- loading the model is slow,
# running inference on an already-loaded model is fast.
_model = SentenceTransformer("all-MiniLM-L6-v2")


def chunk_text(text: str, min_line_length: int = 15) -> list[str]:
    """
    Splits text into meaningful chunks (roughly: bullet points / lines).

    Why chunk instead of embedding the whole resume as one block?
    A resume has many distinct ideas (different jobs, different skills).
    Embedding the whole thing as one vector blurs all of that together.
    Chunking lets us compare JD requirements against the MOST RELEVANT
    part of the resume, not an average of everything.
    """
    lines = [line.strip() for line in text.split("\n")]
    chunks = [line for line in lines if len(line) >= min_line_length]
    return chunks


def embed_chunks(chunks: list[str]) -> np.ndarray:
    """Converts a list of text chunks into a matrix of embedding vectors."""
    return _model.encode(chunks, convert_to_numpy=True)


def compute_match_score(resume_text: str, jd_text: str) -> dict:
    """
    Main scoring function. Returns:
      - overall_score: 0-100, how well the resume matches the JD overall
      - jd_chunk_scores: for each JD requirement/line, the best-matching
        resume chunk and how well it matches

    Approach:
    1. Chunk both texts into lines/bullets
    2. Embed every chunk
    3. For each JD chunk, find its cosine similarity to EVERY resume chunk
    4. Take the max similarity per JD chunk (i.e. "was there anything in
       the resume that covers this JD requirement?")
    5. Average across all JD chunks for an overall score
    """
    resume_chunks = chunk_text(resume_text)
    jd_chunks = chunk_text(jd_text)

    if not resume_chunks or not jd_chunks:
        raise ValueError("Resume or JD text was too short/empty after chunking.")

    resume_embeddings = embed_chunks(resume_chunks)
    jd_embeddings = embed_chunks(jd_chunks)

    # similarity_matrix[i][j] = how similar JD chunk i is to resume chunk j
    similarity_matrix = cosine_similarity(jd_embeddings, resume_embeddings)

    jd_chunk_scores = []
    for i, jd_line in enumerate(jd_chunks):
        best_match_idx = int(np.argmax(similarity_matrix[i]))
        best_score = float(similarity_matrix[i][best_match_idx])
        jd_chunk_scores.append({
            "jd_requirement": jd_line,
            "best_matching_resume_line": resume_chunks[best_match_idx],
            "similarity": round(best_score, 3),
        })

    overall_score = float(np.mean([s["similarity"] for s in jd_chunk_scores]))

    return {
        "overall_score": round(overall_score * 100, 1),  # as a percentage
        "jd_chunk_scores": sorted(
            jd_chunk_scores, key=lambda x: x["similarity"]
        ),  # weakest matches first -- these are the gaps worth looking at
    }
