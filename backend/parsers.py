"""
parsers.py
----------
Responsible for turning raw uploaded files (PDF) or pasted text into
clean plain text we can feed to the embedding model and the LLM.

Keeping this in its own file matters: parsing logic is messy and file-format
specific. If we ever add .docx support later, we only touch this file.
"""

import pdfplumber
import io


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Takes raw PDF bytes (e.g. from an uploaded file) and returns
    the extracted plain text.

    We use pdfplumber instead of PyPDF2 because it handles multi-column
    resumes and weird spacing more reliably -- resumes are notoriously
    inconsistent in layout.
    """
    text_chunks = []

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_chunks.append(page_text)

    full_text = "\n".join(text_chunks)
    return clean_text(full_text)


def clean_text(text: str) -> str:
    """
    Basic cleanup: collapse excessive whitespace/newlines.
    PDFs often extract with weird spacing -- this keeps things readable
    for both the embedding model and the LLM prompt.
    """
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]  # drop empty lines
    return "\n".join(lines)


def prepare_text(raw_text: str) -> str:
    """
    Entry point for plain-text input (e.g. a pasted job description).
    Kept separate from PDF extraction so main.py doesn't need to know
    which path text came from -- it just calls the right function.
    """
    return clean_text(raw_text)
