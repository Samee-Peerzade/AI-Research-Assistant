

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS_FOLDER = PROJECT_ROOT / "documents"

load_dotenv(PROJECT_ROOT / ".env")
API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    raise RuntimeError("API key not found. Check your .env file.")

client = OpenAI(api_key=API_KEY)

from document_reader import read_pdf
from chunker import split_into_chunks
from retriever import create_embeddings, retrieve_relevant_chunks


def ask_ai(question: str, relevant_chunks: list) -> str:
    context = "\n\n".join(
        [
            f"Source: {result['chunk']['source']}, "
            f"PDF Page {result['chunk']['page']}\n"
            f"{result['chunk']['text']}"
            for result in relevant_chunks
        ]
    )

    prompt = f"""
You are an AI Research Assistant.

Answer the user's question using ONLY the retrieved context below.

Rules:
1. Use simple and clear language.
2. Do not invent information.
3. If the answer is not available in the context, say:
   "I could not find this information in the documents."
4. Keep answers concise.
5. Mention the source filename and page number when possible.

RETRIEVED CONTEXT:
{context}

USER QUESTION:
{question}
"""

    response = client.responses.create(
        model="gpt-6-luna",
        input=prompt,
        reasoning={"effort": "none"},
        max_output_tokens=700
    )

    if response.status != "completed":
        return f"Response incomplete: {response.incomplete_details}"

    return response.output_text


def load_all_documents():
    pdf_files = sorted(DOCUMENTS_FOLDER.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {DOCUMENTS_FOLDER}"
        )

    all_chunks = []

    for pdf_path in pdf_files:
        print(f"\nReading: {pdf_path.name}")

        document_text = read_pdf(str(pdf_path))
        document_chunks = split_into_chunks(document_text)

        for chunk in document_chunks:
            chunk["source"] = pdf_path.name

        all_chunks.extend(document_chunks)

        print(f"  Extracted characters: {len(document_text)}")
        print(f"  Chunks created: {len(document_chunks)}")

    return all_chunks, len(pdf_files)


def main():
    print("=" * 55)
    print("             AI RESEARCH ASSISTANT")
    print("=" * 55)

    try:
        print("\nLoading all PDF documents...")

        chunks, document_count = load_all_documents()

        print("\nDocuments loaded successfully!")
        print("Total PDFs:", document_count)
        print("Total chunks:", len(chunks))

        print("\nPreparing document embeddings...")
        embeddings = create_embeddings(chunks)

        print("Document embeddings ready!")

    except Exception as error:
        print("\nCould not prepare documents:", error)
        return

    print("\nYour multi-document RAG assistant is ready!")
    print("Ask questions about any of your PDFs.")
    print("Type 'exit' to close the assistant.")

    while True:
        try:
            question = input("\nEnter your question: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\n\nClosing AI Research Assistant. Goodbye!")
            break

        if question.lower() in ["exit", "quit"]:
            print("\nThank you for using AI Research Assistant!")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            print("\nSearching across all documents...")

            relevant_chunks = retrieve_relevant_chunks(
                question, chunks, embeddings, top_k=3
            )

            if not relevant_chunks or relevant_chunks[0]["score"] < 0.30:
                print("\nAI Answer:")
                print("I could not find this information in the documents.")
                continue

            print("\nRetrieved relevant passages:")

            for index, result in enumerate(relevant_chunks, start=1):
                chunk = result["chunk"]

                print(
                    f"Passage {index} | "
                    f"Document: {chunk['source']} | "
                    f"Page: {chunk['page']} | "
                    f"Similarity: {result['score']:.4f}"
                )

            print("\nGenerating answer...\n")

            answer = ask_ai(question, relevant_chunks)

            print("AI Answer:")
            print(answer)

            sources = sorted({
                (
                    result["chunk"]["source"],
                    result["chunk"]["page"]
                )
                for result in relevant_chunks
            })

            print("\nSources:")

            for filename, page in sources:
                print(f"- {filename}, Page {page}")

        except Exception as error:
            print("\nError:", type(error).__name__, error)


if __name__ == "__main__":
    main()
