# Academic Advisor RAG 🎓

An AI-powered academic assistant that helps university students find accurate academic information through natural language conversations.

Built using **Retrieval-Augmented Generation (RAG)**, FastAPI, Supabase PostgreSQL, pgvector, and Large Language Models (LLMs).

Students can ask questions in Arabic or English and receive context-aware answers grounded in university academic documents, with relevant source references.

---

## 🚀 Key Features

- **RAG-based Question Answering:** Retrieves relevant academic information before generating answers.
- **Arabic & English Support:** Supports academic questions in both languages.
- **Hybrid Arabic/English Search:** Search pipeline designed for Arabic and English academic content.
- **Semantic Retrieval:** Uses vector embeddings to find relevant document chunks.
- **Source References:** Returns document names, page numbers, snippets, and similarity scores.
- **Department Filtering:** Supports AI and CS departments.
- **Session Context:** Maintains the last conversation exchange in memory for 30 minutes.
- **Authentication:** Student and admin authentication functionality.
- **Document Processing:** PDF extraction, text cleaning, chunking, and embedding generation.

## 🏗️ Architecture

### System Overview

```mermaid
flowchart TD
    A["Student"] --> B["Frontend<br/>HTML, CSS, JavaScript"]
    B --> C["FastAPI Backend"]
    C --> D["POST /api/chat"]
    D --> E["RAG Pipeline"]
    E --> F["Query Processing"]
    F --> G["Semantic Retrieval"]
    G --> H["Supabase PostgreSQL<br/>pgvector"]
    H --> I["Relevant Document Chunks"]
    I --> J["Context Builder"]
    J --> K["LLM"]
    K --> L["Answer + Source References"]
    L --> B

    M["Academic PDF Documents"] --> N["PDF Extraction / OCR"]
    N --> O["Text Cleaning & Chunking"]
    O --> P["Embedding Model"]
    P --> H
```

### RAG Workflow

**Document Ingestion:**

1. Load academic PDF documents.
2. Extract text and perform OCR when required.
3. Clean and normalize extracted text.
4. Split text into manageable chunks.
5. Generate vector embeddings.
6. Store document chunks and embeddings in Supabase.

**Question Answering:**

1. Student submits a question.
2. FastAPI receives the request.
3. The RAG pipeline processes the query.
4. Relevant document chunks are retrieved from Supabase.
5. Retrieved content is passed to the LLM as context.
6. The LLM generates an answer grounded in the retrieved information.
7. The response includes source references.

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | Python, FastAPI |
| Database | PostgreSQL, Supabase |
| Vector Database | pgvector |
| Embeddings | FastEmbed |
| Embedding Model | paraphrase-multilingual-MiniLM-L12-v2 |
| LLM | Gemini API |
| PDF Processing | PDF Extraction, OCR |
| Testing | Pytest |
| Containerization | Docker |

---

## 📁 Project Structure

```text
academic-advisor-rag/
│
├── backend/
│   ├── app/
│   │   ├── rag/
│   │   ├── routers/
│   │   ├── main.py
│   │   ├── config.py
│   │   └── database.py
│   │
│   ├── rag/
│   ├── rag_tests/
│   ├── tests/
│   ├── db/
│   ├── migrations/
│   ├── scripts/
│   ├── docs/
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example
│
├── frontend/
│   ├── assets/
│   ├── index.html
│   ├── styles.css
│   └── app.js
│
├── .gitignore
└── README.md
```

---

## ⚙️ Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/khaledassem22/academic-advisor-rag.git
cd academic-advisor-rag
```

### 2. Backend Setup

```bash
cd backend

python -m venv .venv
```

Activate the virtual environment.

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Environment Configuration

Create your local `.env` file:

**Windows:**

```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**

```bash
cp .env.example .env
```

Configure the following variables:

| Variable | Description |
|---|---|
| `DATABASE_URL` | Supabase PostgreSQL connection string |
| `LLM_API_KEY` | API key for your selected LLM provider |
| `LLM_PROVIDER` | LLM provider, such as Gemini or OpenAI-compatible |
| `LLM_MODEL` | Selected language model |
| `JWT_SECRET` | Secret used for authentication tokens |
| `CORS_ORIGINS` | Allowed frontend origins |

**Security:** Never commit your `.env` file or expose database credentials and API keys.

### 4. Database Setup

The application uses existing Supabase tables:

- `documents`
- `document_chunks`

Make sure PostgreSQL and pgvector are configured.

Apply the required SQL schema and migrations from:

```text
backend/db/
backend/migrations/
```

The web application does not automatically modify the database schema.

If academic documents have not been indexed, ingest them using the project's RAG ingestion utilities.

Avoid re-ingesting unchanged documents.

### 5. Run the Backend

From the `backend` directory:

```bash
uvicorn app.main:app --port 8000
```

Backend:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### 6. Run the Frontend

Open a second terminal:

```bash
cd frontend
python -m http.server 5500
```

Open:

`http://localhost:5500`

Make sure the frontend origin is included in `CORS_ORIGINS`.

---

## 🔌 API Reference

### Health Check

`GET /health`

Checks the backend health status.

### Chat Endpoint

`POST /api/chat`

Example request:

```json
{
  "question": "What are the credit hours?",
  "department": "AI"
}
```

Example response structure:

```json
{
  "answer": "Generated academic answer...",
  "sources": [
    {
      "document": "Student Guide.pdf",
      "page": 12,
      "snippet": "Relevant document content...",
      "score": 0.85
    }
  ]
}
```

The endpoint supports department selection:

- `AI`
- `CS`

The actual response content depends on the indexed documents and retrieval results.

---

## 🧠 LLM Configuration

The project supports configurable LLM providers.

**Gemini:**

Configure:

```env
LLM_PROVIDER=gemini
LLM_API_KEY=your_api_key
LLM_MODEL=your_model_name
```

Get an API key from [Google AI Studio](https://aistudio.google.com/).

**Groq / OpenAI-Compatible APIs:**

Configure:

```env
LLM_PROVIDER=openai
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=your_model_name
LLM_API_KEY=your_api_key
```

Use the appropriate model name and API endpoint for your provider.

---

## 💬 Sessions and Request Limits

The chat endpoint supports session-based context.

- Context is maintained in memory.
- The last exchange is retained for up to 30 minutes.
- Session context is not permanent.
- The application is designed to run as a single server process for in-memory session handling.

Configured limits:

| Limit | Value |
|---|---:|
| Requests per session | 8/minute |
| Requests per IP | 30/minute |
| Concurrent requests | 4 |
| Maximum request body | 8 KB |

---

## 🧪 Testing & Verification

Run tests from the backend directory.

**Important:** The test suites may write to the database configured in `DATABASE_URL`. Never point tests at your production database.

Run the tests:

```bash
python -m pytest tests
python -m pytest rag_tests
```

Some tests may download the embedding model.

### Verify Real Services

After configuring `.env`:

```bash
python scripts/verify_live.py
```

This checks database connectivity, model compatibility, and retrieval.

To include real LLM calls:

```bash
python scripts/verify_live.py --llm
```

The second command makes actual API calls.

---

## 🔐 Security & Data Management

- Environment files are excluded from Git.
- API keys and database credentials must remain private.
- Local databases, PDFs, and uploaded files are excluded from the repository.
- Database migrations must be applied explicitly.
- Integration tests should use a dedicated test database, never production.

---

## 🎯 Project Scope

Academic Advisor focuses on retrieving and explaining academic information from university documents.

It does not replace official university registration, grading, or administrative systems.

---

## 👨‍💻 Author

**Khaled Assem**

Computers and Artificial Intelligence Student

Interested in Artificial Intelligence, Large Language Models (LLMs), and Retrieval-Augmented Generation (RAG).

GitHub: [@khaledassem22](https://github.com/khaledassem22)

---

⭐ If you find this project interesting, feel free to explore the repository.



## 📸 Screenshots

### Chat Interface
![Chat Interface](screenshots/chat-interface.PNG)

### RAG Response with PDF Sources
![RAG Response](screenshots/rag-response.PNG)
