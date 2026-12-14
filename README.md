# AI Research Assistant

An AI-powered research assistant that answers questions from PDF documents using Retrieval-Augmented Generation (RAG), semantic search, OpenAI, and FastAPI.

## Project Overview

The AI Research Assistant allows users to upload or work with PDF knowledge sources and ask questions in natural language.

Instead of generating answers from general knowledge alone, the application retrieves relevant information from its available PDF documents and uses that context to generate answers with source references.

## Features

- PDF text extraction using PyPDF.
- Page-aware text chunking.
- Semantic search using vector embeddings.
- Embedding caching for faster document processing.
- Retrieval-Augmented Generation (RAG).
- Multiple PDF document support.
- AI-powered question answering.
- Source references with PDF filenames and page numbers.
- REST API built with FastAPI.
- Simple web interface using HTML, CSS, and JavaScript.
- Automated API tests using pytest.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| OpenAI API | AI answer generation |
| Text Embeddings | Semantic search |
| NumPy | Similarity calculations |
| FastAPI | Backend API |
| PyPDF | PDF extraction |
| HTML, CSS, JavaScript | Frontend |
| Pytest | Automated testing |
| Git and GitHub | Version control |

## Architecture

```text
          User
           |
           v
      Web Interface
       HTML / CSS
           |
           v
       FastAPI
           |
           v
    User Question
           |
           v
    Query Embedding
           |
           v
    Semantic Search
           |
           v
   Relevant PDF Chunks
           |
           v
      OpenAI Model
           |
           v
    Generated Answer
           |
           v
   Answer + PDF Sources
```

## Project Structure

```text
AI-Research-Assistant/
|
|-- app/
|   |-- api.py
|   |-- main.py
|   |-- agents.py
|   |-- tools.py
|   |-- chunker.py
|   |-- document_reader.py
|   |-- retriever.py
|   |-- __init__.py
|
|-- documents/
|   |-- AI_Research_Assistant_Sample_Guide.pdf
|   |-- Python_API_Development_Sample_Guide.pdf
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

Never upload your API key to GitHub.

### 7. Start the application

```bash
uvicorn app.api:app --reload
```

### 8. Open the application

Visit:

http://127.0.0.1:8000

You can now ask questions about the available PDF documents.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API health |
| POST | `/ask` | Ask a question about the documents |

### Example API Request

```json
{
  "question": "What is an AI agent?"
}
```

## Running Tests

Run the automated tests using:

```bash
python -m pytest -v
```

The project currently includes tests for:

- API health check.
- Empty question validation.
- Valid question submission.

## What I Learned

Through this project, I gained practical experience with:

- Building an end-to-end AI application.
- Understanding Retrieval-Augmented Generation.
- Working with LLMs and embeddings.
- Implementing semantic search.
- Developing REST APIs using FastAPI.
- Extracting and processing PDF documents.
- Writing automated tests.
- Managing source code using Git and GitHub.

## Future Improvements

- Add PDF upload functionality.
- Improve retrieval accuracy and evaluation.
- Add conversation history.
- Support additional document formats.
- Improve the user interface.

## Author

**Samee Peerzade**

GitHub: https://github.com/Samee-Peerzade

---

*Built as a hands-on project to explore AI application development, RAG, semantic search, and backend engineering.*
