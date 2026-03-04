# College Buddy

A role-based campus policy Q&A chatbot powered by RAG (Retrieval-Augmented Generation), FastAPI, ChromaDB, and Ollama.

## What it does

- Answers questions about campus policies using PDF documents as the knowledge base
- Enforces **role-based access control** — users only see policies relevant to their role
- Uses local (Ollama) and/or cloud (OpenRouter) LLMs to generate answers
- Logs blocked/unauthorized access attempts to `blocked.log`

## Roles & Access

| Role            | Accessible Topics                                          |
|-----------------|------------------------------------------------------------|
| `student`       | Student policies only                                      |
| `professor`     | Student + professor policies                               |
| `administrator` | All policies (student, professor, admin)                   |

## Stack

- **FastAPI** — REST API
- **ChromaDB** — persistent vector store
- **Ollama** (`phi3:mini`, `nomic-embed-text`) — local LLM + embeddings
- **OpenRouter** (`mistral-7b-instruct`, `deepseek-chat`) — cloud LLM fallback
- **JWT** — stateless auth carrying role
- **LangChain** — PDF loading & text splitting

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set environment variables (optional)
```bash
export OPENROUTER_API_KEY=your_key   # enables cloud LLM fallback
export JWT_SECRET=your-secret
```

### 3. Add policy PDFs
Drop PDF files into the `./data/` directory. Filenames guide topic classification (e.g. `student_attendance.pdf`, `faculty_promotion.pdf`).

### 4. Start the server
```bash
bash scripts/run.sh
# Pulls Ollama models on first run, then starts on http://localhost:8000
```

## API Endpoints

| Method | Endpoint   | Description                        |
|--------|------------|------------------------------------|
| `POST` | `/login`   | Get JWT for a username + role      |
| `POST` | `/ask`     | Ask a policy question (auth required) |
| `GET`  | `/topics`  | List allowed topics for your role  |
| `GET`  | `/health`  | Health check                       |

### Example
```bash
# Login
TOKEN=$(curl -sX POST http://localhost:8000/login \
  -H "Content-Type: application/json" \
  -d '{"username":"alice","role":"student"}' | jq -r .access_token)

# Ask
curl -sX POST http://localhost:8000/ask \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the attendance policy?"}'
```

## Smoke Tests
```bash
bash scripts/smoke-tests.sh   # requires jq
```

## Project Structure

```
fastapi_role_backend.py   # Main application
requirements.txt
data/                     # Drop policy PDFs here
chroma_db/                # Persistent vector store (auto-created)
scripts/
  run.sh                  # Start server + pull Ollama models
  smoke-tests.sh          # Curl-based integration tests
```
