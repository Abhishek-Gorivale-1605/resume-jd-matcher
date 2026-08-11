"""
llm_analysis.py
----------------
This is the "reasoning" layer on top of the embedding scores.

embeddings.py tells us WHICH JD lines are weakly matched (the numbers).
This file asks an LLM to explain WHY they're weak and WHAT to do about it
(the words a human can actually act on).

Why split these into two separate steps instead of just asking the LLM to
"compare this resume to this JD" in one shot?
1. Embeddings give us a fast, cheap, deterministic numeric score.
2. The LLM call is more expensive/slower, so we only ask it to reason about
   the specific weak spots we already found -- not to re-derive everything
   from scratch. This is a common real-world pattern: use cheap methods to
   narrow down what's worth an expensive method's attention.
"""

import os
import json
from google import genai
from dotenv import load_dotenv

load_dotenv()  # reads the .env file and loads GEMINI_API_KEY into the environment

_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

# We only ask the LLM about the weakest-matching JD lines (e.g. bottom 5),
# not every single one. Keeps the prompt small, fast, and cheap.
NUM_WEAK_POINTS_TO_ANALYZE = 5


def build_prompt(resume_text: str, weak_matches: list[dict]) -> str:
    """
    Constructs the prompt sent to the LLM.

    We explicitly ask for JSON output -- this is important. If we just asked
    for "suggestions" in free text, we'd have to parse unpredictable prose
    on the frontend. Asking for a strict JSON shape means the frontend can
    reliably render it as a table/list without fragile string parsing.
    """
    weak_points_text = "\n".join(
        f"- JD requires: \"{item['jd_requirement']}\" "
        f"(closest resume match: \"{item['best_matching_resume_line']}\", "
        f"similarity: {item['similarity']})"
        for item in weak_matches
    )

    return f"""You are helping a fresher (recent graduate) improve their resume for a specific job application.

RESUME:
{resume_text}

WEAKEST-MATCHING JOB REQUIREMENTS (lowest similarity to anything in the resume):
{weak_points_text}

For each weak requirement, decide:
1. Is this a genuine skill gap, or just a PHRASING gap (the candidate likely has relevant experience but didn't describe it in a way that matches the JD's language)?
2. Give ONE concrete, specific suggestion. If it's a phrasing gap, suggest an actual rewritten bullet point. If it's a genuine gap, suggest a realistic, honest way to address it (e.g. a small project, a course, or an honest omission).

Respond ONLY with valid JSON, no markdown formatting, no backticks, no preamble. Use exactly this shape:
{{
  "suggestions": [
    {{
      "jd_requirement": "...",
      "gap_type": "phrasing" or "genuine_gap",
      "suggestion": "..."
    }}
  ]
}}
"""


def get_gap_analysis(resume_text: str, jd_chunk_scores: list[dict]) -> dict:
    """
    Takes the weakest-matching JD requirements (from embeddings.py) and
    asks the LLM to explain the gap and suggest a fix.

    jd_chunk_scores is already sorted weakest-first by compute_match_score(),
    so we just take the first N.
    """
    weak_matches = jd_chunk_scores[:NUM_WEAK_POINTS_TO_ANALYZE]
    prompt = build_prompt(resume_text, weak_matches)

    response = _client.models.generate_content(
        model="gemini-flash-lite-latest",  # fast + cheap, plenty capable for this task
        contents=prompt,
    )

    raw_text = (response.text or "").strip()

    # Defensive parsing: even when we ask for pure JSON, models occasionally
    # wrap it in ```json fences. Strip those before parsing.
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        raw_text = raw_text.replace("json\n", "", 1)

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as e:
        # If parsing fails, surface the raw text so we can debug the prompt
        # rather than failing silently.
        raise ValueError(f"Could not parse LLM response as JSON: {e}\nRaw response: {raw_text}")

    return parsed
