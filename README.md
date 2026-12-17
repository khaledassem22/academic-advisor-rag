# Academic Advisor RAG 🎓

An AI-powered Academic Advisor that helps university students access academic information through natural language conversations using **Retrieval-Augmented Generation (RAG)**.

The system retrieves relevant information from university academic documents and generates context-aware answers using Large Language Models (LLMs), with document and page references.

## 🚀 Overview

Academic Advisor is designed to make academic information more accessible to university students.

Instead of manually searching through lengthy PDF documents, students can ask questions in Arabic or English and receive relevant answers based on the university's official academic documents.

## ✨ Key Features

- **AI-Powered Q&A:** Ask academic questions using natural language.
- **Bilingual Support:** Supports Arabic and English queries.
- **RAG Pipeline:** Retrieves relevant document chunks before generating answers.
- **Source References:** Provides document and page references with answers.
- **Semantic Search:** Uses vector embeddings to retrieve relevant content.
- **Authentication:** Student registration and login, with admin authentication.
- **Document Management:** Admins can upload, view, replace, and delete PDF documents.
- **Department-Aware Retrieval:** Supports department-specific and shared academic documents.
- **Session Context:** Maintains temporary conversation context during an active session.
- **No Permanent Chat History:** Conversations are not stored as permanent chat history.

## 🏗️ System Architecture

The project consists of three main layers:

1. **Frontend:** User interface built with HTML, CSS, and JavaScript.
2. **Backend:** FastAPI application responsible for authentication, document processing, retrieval, and LLM integration.
3. **Data Layer:** Supabase PostgreSQL with pgvector for storing and retrieving document embeddings.

### RAG Pipeline

```text
Academic PDF Documents
         |
         v
   PDF Extraction
         |
         v
     Text Cleaning
         |
         v
   Text Chunking
         |
         v
   Embedding Model
         |
         v
 Supabase + pgvector
```

When a student asks a question:

```text
Student Question
       |
       v
   Embedding
       |
       v
 Semantic Retrieval
       |
       v
 Top-K Relevant Chunks
       |
       v
 Context + User Question
       |
       v
       LLM
       |
       v
 Answer + Source References
```

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | Python, FastAPI |
| Database | PostgreSQL / Supabase |
| Vector Search | pgvector |
| Embeddings | FastEmbed |
| Embedding Model | paraphrase-multilingual-MiniLM-L12-v2 |
| LLM Integration | Gemini API |
| Document Processing | PDF Extraction, OCR |
| Testing | Pytest |
| Containerization | Docker |

## 📁 Project Structure

```text
academic-advisor-rag/
│
├── backend/
│   ├── app/
│   │   ├── rag/
│   │   ├── routers/
│   │   ├── main.py
│   │   ├── models.py
│   │   └── config.py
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

## ⚙️ Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/khaledassem22/academic-advisor-rag.git
cd academic-advisor-rag
```

### 2. Set Up the Backend

```bash
cd backend

python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create your local environment file:

```powershell
Copy-Item .env.example .env
```

Configure the required values in `backend/.env`:

- `DATABASE_URL`: Supabase PostgreSQL connection string.
- `LLM_API_KEY`: Your LLM provider API key.
- `JWT_SECRET`: A secure random secret.
- `LLM_MODEL`: The selected language model.
- `CORS_ORIGINS`: Allowed frontend origins.

**Important:** Never commit your `.env` file or expose API keys and database credentials.

### 4. Database Setup

Configure your Supabase PostgreSQL database and pgvector extension.

Apply the SQL schema and migrations provided in:

- `backend/db/`
- `backend/migrations/`

Make sure the database is configured before starting the application.

### 5. Run the Backend

From the `backend` directory:

```bash
uvicorn app.main:app --reload
```

Backend API:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### 6. Run the Frontend

Open another terminal:

```bash
cd frontend
python -m http.server 5500
```

Open the frontend:

```text
http://localhost:5500
```

Ensure the backend CORS configuration allows the frontend origin.

## 🧪 Testing

The project includes unit and integration tests for different RAG components.

Run the tests from the backend directory:

```bash
python -m pytest
```

Some integration tests require a properly configured live Supabase database.

## 🔐 Security

- Environment variables are excluded from Git.
- API keys and database credentials must remain private.
- JWT authentication is used for protected application functionality.
- Uploaded documents are managed through the backend.

## 🎯 Project Scope

This project focuses on academic information retrieval and question answering.

It is not intended to replace official university registration systems, grade management systems, or other administrative platforms.

## 👨‍💻 Author

**Khaled Assem**

Computers and Artificial Intelligence Student

Interested in Artificial Intelligence, Large Language Models (LLMs), and Retrieval-Augmented Generation (RAG).

GitHub: [@khaledassem22](https://github.com/khaledassem22)

---

⭐ If you find this project interesting, feel free to explore the repository.