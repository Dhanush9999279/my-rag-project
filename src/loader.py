# src/loader.py
# WHAT THIS DOES: Opens your PDF and cuts it into small pieces called "chunks"
# Think of it like cutting a big textbook into small index cards

import fitz  # PyMuPDF — the tool that reads PDF files
from typing import List


def load_pdf_as_chunks(pdf_path: str, chunk_size: int = 500, chunk_overlap: int = 100) -> List[str]:
    """
    Reads a PDF and splits it into overlapping text chunks.
    
    chunk_size   = how many characters per chunk (default 500)
    chunk_overlap = how many characters to REPEAT between chunks (default 100)
    
    WHY overlap? So we never cut a sentence in half accidentally.
    """
    # Step 1: Open the PDF
    doc = fitz.open(pdf_path)

    # Step 2: Read ALL pages and join into one big string
    full_text = ""
    for page_num in range(len(doc)):
        page = doc[page_num]
        full_text += page.get_text()
    doc.close()

    # Step 3: Clean the text (remove tab characters)
    full_text = full_text.replace('\t', ' ').strip()

    # Step 4: Cut into chunks with overlap
    chunks = []
    start = 0
    while start < len(full_text):
        end = start + chunk_size
        chunk = full_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - chunk_overlap  # go back by overlap before next chunk

    print(f"[Loader] ✅ PDF loaded: {pdf_path}")
    print(f"[Loader] Total characters: {len(full_text):,}")
    print(f"[Loader] Total chunks created: {len(chunks)}")
    print(f"[Loader] Chunk size: {chunk_size} | Overlap: {chunk_overlap}")

    return chunks


def load_text_as_chunks(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> List[str]:
    """
    Same as above but works on plain text (not a PDF).
    Useful for testing without a PDF file.
    """
    text = text.replace('\t', ' ').strip()
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - chunk_overlap

    print(f"[Loader] ✅ Text loaded. Total chunks: {len(chunks)}")
    return chunks