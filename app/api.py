
import os
import uuid
import numpy as np

from pathlib import Path
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from openai import OpenAI

from app.document_reader import read_pdf
from app.chunker import split_into_chunks
from app.retriever import create_embeddings, retrieve_relevant_chunks


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DOCUMENTS_FOLDER = PROJECT_ROOT / "documents"
UPLOAD_FOLDER = DOCUMENTS_FOLDER / "uploads"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

BASE_DIR = PROJECT_ROOT

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    raise RuntimeError("OpenAI API key not found. Check your .env file.")

client = OpenAI(api_key=API_KEY)


# --------------------------------------------------
# 2. STORE DOCUMENT DATA
# --------------------------------------------------

all_chunks = []
embeddings = np.empty((0, 0))


# --------------------------------------------------
# 3. REQUEST FORMAT
# --------------------------------------------------

class QuestionRequest(BaseModel):
    question: str


# --------------------------------------------------
# 4. LOAD DOCUMENTS AT STARTUP
# --------------------------------------------------

def load_documents():

    global all_chunks, embeddings

    all_chunks = []
    embeddings = np.empty((0, 0))

    # Load original PDFs and previously uploaded PDFs
    pdf_files = sorted(DOCUMENTS_FOLDER.glob("*.pdf"))
    uploaded_files = sorted(UPLOAD_FOLDER.glob("*.pdf"))

    all_pdf_files = pdf_files + uploaded_files

    if not all_pdf_files:
        print("No PDF documents found.")
        return

    print("\nLoading PDF documents...")

    for pdf_path in all_pdf_files:

        print(f"Reading: {pdf_path.name}")

        document_text = read_pdf(str(pdf_path))

        if not document_text.strip():
            print(f"Skipping empty PDF: {pdf_path.name}")
            continue

        document_chunks = split_into_chunks(document_text)

        for chunk in document_chunks:
            chunk["source"] = pdf_path.name

        all_chunks.extend(document_chunks)

        print(f"Chunks created: {len(document_chunks)}")

    if not all_chunks:
        print("No readable PDF content found.")
        return

    print(f"\nTotal documents: {len(all_pdf_files)}")
    print(f"Total chunks: {len(all_chunks)}")

    print("\nPreparing embeddings...")

    embeddings = create_embeddings(all_chunks)

    print("Documents ready!")


# --------------------------------------------------
# 5. PROCESS AND INDEX NEW UPLOADS
# --------------------------------------------------

def index_uploaded_pdf(pdf_path):

    global all_chunks, embeddings

    print(f"\nProcessing uploaded PDF: {pdf_path.name}")

    # Extract text
    document_text = read_pdf(str(pdf_path))

    if not document_text.strip():
        raise ValueError("The uploaded PDF contains no readable text.")

    # Create chunks
    new_chunks = split_into_chunks(document_text)

    if not new_chunks:
        raise ValueError("No text chunks could be created.")

    # Add source filename
    for chunk in new_chunks:
        chunk["source"] = pdf_path.name

    # Generate embeddings for new chunks only
    new_embeddings = create_embeddings(
        new_chunks,
        use_cache=False
    )

    if len(new_embeddings) != len(new_chunks):
        raise ValueError("Embedding count does not match chunk count.")

    # Add new chunks and embeddings
    if len(embeddings) == 0:
        embeddings = new_embeddings
    else:
        embeddings = np.vstack((embeddings, new_embeddings))

    all_chunks.extend(new_chunks)

    print(f"New chunks indexed: {len(new_chunks)}")
    print("Uploaded PDF is now searchable!")

    return len(new_chunks)


# --------------------------------------------------
# 6. APPLICATION LIFESPAN
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("\nStarting AI Research Assistant...")

    load_documents()

    yield

    print("\nShutting down AI Research Assistant...")


# --------------------------------------------------
# 7. CREATE FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="AI Research Assistant API",
    description="Ask questions about your PDF documents and upload new PDFs.",
    version="2.0.0",
    lifespan=lifespan
)


# --------------------------------------------------
# 8. FRONTEND CONFIGURATION
# --------------------------------------------------

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)


@app.get("/")
def home():

    return FileResponse(BASE_DIR / "static" / "index.html")


# --------------------------------------------------
# 9. PDF UPLOAD ENDPOINT
# --------------------------------------------------

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    # Validate filename
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    unique_filename = f"{uuid.uuid4().hex}.pdf"

    file_path = UPLOAD_FOLDER / unique_filename

    try:

        total_size = 0

        # Save file and enforce size limit
        with open(file_path, "wb") as buffer:

            while True:

                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="PDF file must be 10 MB or smaller."
                    )

                buffer.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        # Process and index the PDF
        chunk_count = index_uploaded_pdf(file_path)

        return {
            "message": "PDF uploaded and indexed successfully!",
            "filename": unique_filename,
            "size": total_size,
            "chunks_created": chunk_count
        }

    except HTTPException:

        if file_path.exists():
            file_path.unlink()

        raise

    except Exception as error:

        print("Upload/indexing error:", error)

        if file_path.exists():
            file_path.unlink()

        raise HTTPException(
            status_code=500,
            detail="PDF upload or indexing failed."
        )

    finally:

        await file.close()


# --------------------------------------------------
# 10. HEALTH ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "message": "AI Research Assistant API is running!"
    }


# --------------------------------------------------
# 11. GENERATE AI ANSWER
# --------------------------------------------------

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


# --------------------------------------------------
# 12. ASK QUESTION ENDPOINT
# --------------------------------------------------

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
