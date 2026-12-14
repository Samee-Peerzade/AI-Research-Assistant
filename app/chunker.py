

import re
from pathlib import Path
from app.document_reader import read_pdf


def split_into_chunks(
    text: str,
    chunk_size: int = 180,
    overlap: int = 30
) -> list[dict]:
    """
    Split PDF text into chunks while preserving page numbers.

    Each chunk contains:
    - text: chunk content
    - page: original PDF page number
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be >= 0 and smaller than chunk_size."
        )

    chunks = []

    # Identify individual PDF pages
    page_pattern = r"--- Page (\d+) ---"
    matches = list(re.finditer(page_pattern, text))

    if not matches:
        pages = [(1, text)]
    else:
        pages = []

        for index, match in enumerate(matches):
            page_number = int(match.group(1))
            start = match.end()

            end = (
                matches[index + 1].start()
                if index + 1 < len(matches)
                else len(text)
            )

            page_text = text[start:end]
            pages.append((page_number, page_text))

    # Split each page into smaller chunks
    for page_number, page_text in pages:

        words = page_text.split()
        start = 0

        while start < len(words):

            end = start + chunk_size
            chunk_text = " ".join(words[start:end])

            chunks.append({
                "text": chunk_text,
                "page": page_number
            })

            if end >= len(words):
                break

            start = end - overlap

    return chunks


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[1]

    pdf_path = (
        project_root
        / "documents"
        / "AI_Research_Assistant_Sample_Guide.pdf"
    )

    document_text = read_pdf(str(pdf_path))
    chunks = split_into_chunks(document_text)

    print("=" * 50)
    print("PAGE-AWARE DOCUMENT CHUNKING TEST")
    print("=" * 50)

    print("\nTotal chunks:", len(chunks))

    for index, chunk in enumerate(chunks, start=1):

        print(f"\nCHUNK {index}")
        print("Page:", chunk["page"])
        print("-" * 40)
        print(chunk["text"][:400])
