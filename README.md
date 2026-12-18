# AI Research Assistant

An AI-powered research assistant that lets users upload PDF documents and ask questions in natural language. Built using **Python, OpenAI, Retrieval-Augmented Generation (RAG), semantic search, and FastAPI**.

## Project Overview

The AI Research Assistant helps users find information from PDF documents without manually searching through pages.

Users can upload PDF files through a simple web interface. The application extracts the text, divides it into smaller chunks, generates vector embeddings, and indexes the content for semantic search.

When a user asks a question, the application retrieves relevant document sections and uses an OpenAI model to generate a context-aware answer with PDF filenames and page references.

## Features

- **PDF Upload:** Upload PDF documents directly through the web interface.
- **PDF Text Extraction:** Extract text from PDF documents using PyPDF.
- **Page-Aware Chunking:** Divide document text into smaller chunks while preserving page information.
- **Automatic Document Indexing:** Process and index uploaded PDFs immediately.
- **Semantic Search:** Find relevant document content using vector embeddings.
- **Embedding Caching:** Reuse existing embeddings to reduce unnecessary processing.
- **Retrieval-Augmented Generation (RAG):** Generate answers using retrieved document context.
- **Multiple PDF Support:** Search across multiple PDF documents.
- **Source References:** Display PDF filenames and page numbers with answers.
- **REST API:** Backend endpoints developed using FastAPI.
- **Web Interface:** Simple frontend built with HTML, CSS, and JavaScript.
- **Automated Testing:** API and PDF upload functionality tested using pytest.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| OpenAI API | AI answer generation |
| text-embedding-3-small | Text embeddings |
| NumPy | Vector similarity calculations |
| FastAPI | Backend REST API |
| PyPDF | PDF text extraction |
| HTML, CSS, JavaScript | Frontend development |
| pytest | Automated testing |
| Git and GitHub | Version control |

## Architecture

The application has two main workflows.

### 1. Document Ingestion Workflow

```text
       User Uploads PDF
              |
              v
       FastAPI Upload API
              |
              v
        Save PDF File
              |
              v
       Extract PDF Text
              |
              v
        Text Chunking
              |
              v
      Generate Embeddings
              |
              v
       Index Document
              |
              v
      Document Ready
       for Searching
```

### 2. Question Answering Workflow

```text
        User Question
              |
              v
       FastAPI Ask API
              |
              v
      Generate Query Embedding
              |
              v
        Semantic Search
              |
              v
     Retrieve Relevant Chunks
              |
              v
        OpenAI Model
              |
              v
      Context-Aware Answer
              |
              v
     Answer + PDF References
```

## Project Structure

```text
AI-Research-Assistant/
|
|-- app/
|   |-- __init__.py
|   |-- api.py
|   |-- main.py
|   |-- agents.py
|   |-- tools.py
|   |-- chunker.py
|   |-- document_reader.py
|   |-- retriever.py
|
|-- documents/
|   |-- AI_Research_Assistant_Sample_Guide.pdf
|   |-- Python_API_Development_Sample_Guide.pdf
|   |-- uploads/
|
|-- static/
|   |-- index.html
|
|-- tests/
|   |-- test_api.py
|
|-- evaluations/
|-- requirements.txt
|-- .gitignore
|-- README.md
```

**Note:** Uploaded PDFs and the local embedding cache are kept out of GitHub.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Samee-Peerzade/AI-Research-Assistant.git
```

### 2. Navigate to the project

```bash
cd AI-Research-Assistant
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure your OpenAI API key

Create a `.env` file in the project root:

```text
OPENAI_API_KEY=your_api_key_here
```

Never commit your API key or `.env` file to GitHub.

### 7. Start the application

```bash
uvicorn app.api:app --reload
```

### 8. Open the application

Visit:

http://127.0.0.1:8000

You can now upload PDF documents and ask questions about their content.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API health |
| POST | `/ask` | Ask questions about indexed documents |
| POST | `/upload` | Upload and index a PDF document |

### Example API Request

**POST `/ask`**

```json
{
  "question": "What is an AI agent?"
}
```

**POST `/upload`**

Upload a PDF using `multipart/form-data` with the file field named `file`.

The API validates the upload, saves the document, extracts its content, generates embeddings, and makes it available for searching.

## Running Tests

Run the automated test suite:

```bash
python -m pytest -v
```

### Test Coverage

The project currently includes 8 automated tests covering:

1. API health endpoint.
2. Empty question validation.
3. Valid question submission.
4. Successful PDF upload.
5. Rejection of non-PDF files.
6. Empty PDF upload validation.
7. PDF upload size limit.
8. Cleanup when document indexing fails.

**Latest test result: 8 passed.**

## What I Learned

Through this project, I gained practical experience with:

- Building an end-to-end AI application.
- Understanding Retrieval-Augmented Generation (RAG).
- Working with Large Language Models and embeddings.
- Implementing semantic search and vector similarity.
- Extracting and processing PDF documents.
- Building document ingestion pipelines.
- Developing REST APIs using FastAPI.
- Implementing file uploads and validation.
- Writing automated tests using pytest.
- Managing source code using Git and GitHub.

## Future Improvements

- Improve retrieval accuracy through evaluation and experimentation.
- Add persistent conversation history.
- Support additional document formats.
- Improve the user interface.
- Add more advanced document retrieval capabilities.

## Author

**Samee Peerzade**

GitHub: https://github.com/Samee-Peerzade

Project Repository: https://github.com/Samee-Peerzade/AI-Research-Assistant

*Built as a hands-on project to explore AI application development, RAG, semantic search, and backend engineering.*
