

import os
from contextlib import asynccontextmanager
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path


from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI

from app.document_reader import read_pdf
from app.chunker import split_into_chunks
from app.retriever import create_embeddings, retrieve_relevant_chunks


# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS_FOLDER = PROJECT_ROOT / "documents"

load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    raise RuntimeError("OpenAI API key not found. Check your .env file.")

client = OpenAI(api_key=API_KEY)


# Application startup and shutdown management
@asynccontextmanager
async def lifespan(app: FastAPI):

    print("\nStarting AI Research Assistant...")
    load_documents()

    yield

    print("\nShutting down AI Research Assistant...")


# Create FastAPI application
app = FastAPI(
    title="AI Research Assistant API",
    description="Ask questions about your PDF documents.",
    version="1.0.0",
    lifespan=lifespan
)

# Frontend configuration
BASE_DIR = Path(__file__).resolve().parent.parent

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)


# Home page
@app.get("/")
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")


# Store document data
all_chunks = []
embeddings = []


# Request format
class QuestionRequest(BaseModel):
    question: str


# Load all PDFs
def load_documents():

    global all_chunks, embeddings

    pdf_files = sorted(DOCUMENTS_FOLDER.glob("*.pdf"))

    if not pdf_files:
        raise RuntimeError("No PDF documents found.")

    print("\nLoading PDF documents...")

    for pdf_path in pdf_files:

        print(f"Reading: {pdf_path.name}")

        document_text = read_pdf(str(pdf_path))
        document_chunks = split_into_chunks(document_text)

        for chunk in document_chunks:
            chunk["source"] = pdf_path.name

        all_chunks.extend(document_chunks)

        print(f"Chunks created: {len(document_chunks)}")

    print(f"\nTotal documents: {len(pdf_files)}")
    print(f"Total chunks: {len(all_chunks)}")

    print("\nPreparing embeddings...")
    embeddings = create_embeddings(all_chunks)

    print("Documents ready!")





# Health endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "AI Research Assistant API is running!"
    }


# Generate AI answer
def generate_answer(question, relevant_chunks):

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

Answer the user's question using ONLY the retrieved context.

Rules:
1. Use simple and clear language.
2. Do not invent information.
3. If the answer is unavailable, say:
   "I could not find this information in the document."
4. Keep answers concise.
5. Mention the PDF filename and page number.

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
        raise RuntimeError("AI response was incomplete.")

    return response.output_text


# Ask endpoint
@app.post("/ask")
def ask_question(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    if len(all_chunks) == 0 or len(embeddings) == 0:
        raise HTTPException(
            status_code=503,
            detail="Documents are not ready yet."
        )

    try:
        print(f"\nQuestion received: {question}")

        relevant_chunks = retrieve_relevant_chunks(
            question,
            all_chunks,
            embeddings,
            top_k=3
        )

        if not relevant_chunks or relevant_chunks[0]["score"] < 0.30:
            return {
                "question": question,
                "answer": "I could not find this information in the document.",
                "sources": []
            }

        answer = generate_answer(question, relevant_chunks)

        sources = []

        for result in relevant_chunks:
            source = {
                "document": result["chunk"]["source"],
                "page": result["chunk"]["page"]
            }

            if source not in sources:
                sources.append(source)

        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }

    except Exception as error:
        print("Error:", error)
        raise HTTPException(
            status_code=500,
            detail="Something went wrong while processing your question."
        )
