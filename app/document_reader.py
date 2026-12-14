
from pathlib import Path
from pypdf import PdfReader


def read_pdf(file_path: str) -> str:
    """
    Read a PDF file and extract its text.
    """

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))

    extracted_text = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        extracted_text.append(
            f"\n--- Page {page_number} ---\n{page_text}"
        )

    return "\n".join(extracted_text)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]

    pdf_file = (
        project_root
        / "documents"
        / "AI_Research_Assistant_Sample_Guide.pdf"
    )

    text = read_pdf(str(pdf_file))

    print("PDF successfully read!")
    print("=" * 50)
    print(text[:3000])
    print("\nTotal extracted characters:", len(text))
