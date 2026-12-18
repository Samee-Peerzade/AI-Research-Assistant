
import os
import json
import hashlib
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from app.chunker import split_into_chunks
from app.document_reader import read_pdf


load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_ROOT / "documents" / "AI_Research_Assistant_Sample_Guide.pdf"
CACHE_PATH = PROJECT_ROOT / "documents" / "chunk_embeddings.json"



def create_embeddings(chunks, use_cache=True):
    """Create embeddings for document chunks and optionally cache them."""

    chunks_hash = hashlib.sha256(
        json.dumps(chunks, sort_keys=True).encode("utf-8")
    ).hexdigest()

    # Check existing cache only when enabled
    if use_cache and CACHE_PATH.exists():
        with open(CACHE_PATH, "r", encoding="utf-8") as file:
            cached_data = json.load(file)

        if cached_data["chunks_hash"] == chunks_hash:
            print("Using cached embeddings.")
            return np.array(cached_data["embeddings"])

    print("Creating embeddings for document chunks...")

    chunk_texts = [chunk["text"] for chunk in chunks]

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=chunk_texts
    )

    embeddings = [item.embedding for item in response.data]

    # Save cache only when enabled
    if use_cache:
        with open(CACHE_PATH, "w", encoding="utf-8") as file:
            json.dump(
                {
                    "chunks_hash": chunks_hash,
                    "embeddings": embeddings
                },
                file
            )

        print("Embeddings created and saved.")
    else:
        print("New embeddings created without changing the existing cache.")

    return np.array(embeddings)



def retrieve_relevant_chunks(question, chunks, embeddings, top_k=3):
    """Retrieve relevant chunks while preserving page metadata."""

    question_response = client.embeddings.create(
        model="text-embedding-3-small",
        input=[question]
    )

    question_embedding = np.array(
        question_response.data[0].embedding
    )

    similarities = (
        embeddings @ question_embedding
    ) / (
        np.linalg.norm(embeddings, axis=1)
        * np.linalg.norm(question_embedding)
    )

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "chunk": chunks[index],
            "score": float(similarities[index])
        })

    return results


if __name__ == "__main__":

    document_text = read_pdf(str(PDF_PATH))
    chunks = split_into_chunks(document_text)

    embeddings = create_embeddings(chunks)

    question = input("\nAsk a question about your PDF: ")

    results = retrieve_relevant_chunks(
        question,
        chunks,
        embeddings,
        top_k=3
    )

    print("\nMost relevant chunks:")
    print("=" * 50)

    for number, result in enumerate(results, start=1):
        print(f"\nResult {number}")
        print(f"Page: {result['chunk']['page']}")
        print(f"Similarity: {result['score']:.4f}")
        print(result["chunk"]["text"][:500])
