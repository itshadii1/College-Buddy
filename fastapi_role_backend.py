"""
FastAPI backend: Role-based campus Q&A chatbot with RAG over ./data PDFs

Features
- JWT auth carrying role (student, professor, administrator)
- Simple intent → topic classifier via keyword rules
- Policy matrix guard (role → allowed topics)
- /login, /ask, /topics, /health
- ChromaDB persistent RAG built from PDFs in ./data using Ollama embeddings
- Answers generated with free models used in user's reference:
  - student_policies → OpenRouter Mistral 7B Instruct (if OPENROUTER_API_KEY set) else local Ollama phi3:mini
  - professor_policies → local Ollama phi3:mini
  - admin_policies → OpenRouter DeepSeek Chat (if key set) else local Ollama phi3:mini
- Blocked attempts are logged to blocked.log

Run (see README in chat for details):
  uvicorn fastapi_role_backend:app --reload
"""
from __future__ import annotations

import os
import json
import glob
import logging
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Tuple

import chromadb
from chromadb.config import Settings
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_community.embeddings import OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
from openai import OpenAI
import jwt

# -----------------------------
# Config & Globals
# -----------------------------
load_dotenv()

SECRET_KEY = os.getenv("JWT_SECRET", "dev-secret-change-me")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_HOURS = int(os.getenv("JWT_TTL_HOURS", "8"))

DATA_DIR = os.getenv("DATA_DIR", "./data")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "campus-kb")

# LLM clients (same as user's reference)
ollama_client = OpenAI(base_url="http://localhost:11434/v1", api_key="")
openrouter_api_key = os.getenv("OPENROUTER_API_KEY", "")
openrouter_client = (
    OpenAI(base_url="https://openrouter.ai/api/v1", api_key=openrouter_api_key)
    if openrouter_api_key
    else None
)

# Embeddings (Ollama nomic-embed-text)
embedder = OllamaEmbeddings(model="nomic-embed-text", base_url="http://localhost:11434")

# Chroma persistent client
chroma_client = chromadb.PersistentClient(path=CHROMA_DIR, settings=Settings(anonymized_telemetry=False))
collection = chroma_client.get_or_create_collection(COLLECTION_NAME)

# Logging for blocked attempts
logging.basicConfig(level=logging.INFO)
block_logger = logging.getLogger("blocked")
fh = logging.FileHandler("blocked.log")
fh.setFormatter(logging.Formatter("%(message)s"))
block_logger.addHandler(fh)

# -----------------------------
# Policy matrix & intent rules (EDIT THESE EASILY)
# -----------------------------
ROLES = ("student", "professor", "administrator")
TOPICS = ("student_policies", "professor_policies", "admin_policies")

ALLOWED_TOPICS: Dict[str, set] = {
    # student can ONLY ask student topics
    "student": {"student_policies"},
    # professor can ask professor & student topics
    "professor": {"student_policies", "professor_policies"},
    # admin can ask anything
    "administrator": {"student_policies", "professor_policies", "admin_policies"},
}

# Keyword rules for topic classification
# Keep short & transparent. You can add/modify as your PDFs evolve.
KEYWORDS: Dict[str, List[str]] = {
    "student_policies": [
        "student", "attendance", "on-duty", "onduty", "od", "malpractice", "exam",
        "discipline", "code of conduct", "internship", "placement", "hostel", "scholarship",
        "leave", "fine", "fee", "dress code", "id card", "late", "library"
    ],
    "professor_policies": [
        "professor", "faculty", "promotion", "sabbatical", "workload", "research grant",
        "seed grant", "conference", "publication", "mentoring", "appraisal", "phd supervision"
    ],
    "admin_policies": [
        "recruitment", "sponsored research", "industrial consultancy", "financial assistance",
        "grants", "procurement", "governance", "deferred placement", "brochure", "policy",
        "committee", "approval", "management"
    ],
}

# -----------------------------
# Utilities
# -----------------------------

def _infer_topic_from_filename(name: str) -> str:
    low = name.lower()
    # crude mapping by filename tokens
    if any(k in low for k in ["student", "attendance", "on-duty", "onduty", "malpractice", "internship"]):
        return "student_policies"
    if any(k in low for k in ["professor", "faculty"]):
        return "professor_policies"
    return "admin_policies"


def _detect_topic(question: str) -> Tuple[str, List[str]]:
    text = question.lower()
    best_topic = "student_policies"
    best_hits = 0
    matched: List[str] = []
    for topic, keys in KEYWORDS.items():
        hits = [kw for kw in keys if kw in text]
        if len(hits) > best_hits:
            best_hits = len(hits)
            best_topic = topic
            matched = hits
    return best_topic, matched


def _choose_model(topic: str) -> Tuple[OpenAI, str]:
    # Prefer OpenRouter when available; otherwise fall back to local phi3:mini
    if topic == "professor_policies":
        return ollama_client, "phi3:mini"
    if topic == "admin_policies":
        if openrouter_client is not None:
            return openrouter_client, "deepseek/deepseek-chat-v3-0324:free"
        return ollama_client, "phi3:mini"
    # student_policies
    if openrouter_client is not None:
        return openrouter_client, "mistralai/mistral-7b-instruct:free"
    return ollama_client, "phi3:mini"


def _build_context(question: str, topic: str, n_results: int = 3) -> Tuple[str, List[str]]:
    """Query Chroma with a topic filter; return concatenated text and source list."""
    qvec = embedder.embed_query(question)
    res = collection.query(
        query_embeddings=[qvec],
        n_results=n_results,
        include=["documents", "metadatas"],
        where={"topic": topic},
    )
    docs = res.get("documents", [[]])[0] if res else []
    metas = res.get("metadatas", [[]])[0] if res else []
    sources = []
    for m in metas:
        if isinstance(m, dict) and "source" in m:
            sources.append(os.path.basename(str(m.get("source"))))
    context = "\n\n".join(docs)
    return context, sources


def _answer(question: str, topic: str, context: str) -> str:
    client, model = _choose_model(topic)
    sys_prompt = (
        "You are a campus policy assistant. Answer ONLY using the provided CONTEXT. "
        "If the answer is not in the context, say you couldn't find it in the official policy documents. "
        "Be concise and cite policy names inline when obvious from context."
    )
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"CONTEXT:\n{context}\n\nQuestion: {question}\nAnswer:"},
    ]
    try:
        resp = client.chat.completions.create(model=model, messages=messages)
        return resp.choices[0].message.content
    except Exception as e:
        # graceful fallback
        if not context:
            return (
                "I couldn't reach the language model and no matching policy excerpts were found. "
                "Please try again or refine your question."
            )
        return (
            "(LLM unavailable) Here's the most relevant policy excerpt I found:\n\n" + context[:1500]
        )


# -----------------------------
# Auth helpers (JWT)
# -----------------------------
security = HTTPBearer(auto_error=True)


def create_access_token(*, username: str, role: str) -> str:
    if role not in ROLES:
        raise ValueError("invalid role")
    expire = datetime.now(timezone.utc) + timedelta(hours=ACCESS_TOKEN_EXPIRE_HOURS)
    payload = {"sub": username, "role": role, "exp": expire}
    token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
    return token


def get_current_role(credentials: HTTPAuthorizationCredentials = Depends(security)) -> str:
    token = credentials.credentials
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        role = payload.get("role")
        if role not in ROLES:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token role")
        return role
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired")
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")


# -----------------------------
# Ingestion: build/update the KB from ./data PDFs
# -----------------------------

def ingest_pdfs() -> int:
    """(Re)ingest PDFs from DATA_DIR into Chroma with topic metadata."""
    pdf_paths = sorted(glob.glob(os.path.join(DATA_DIR, "*.pdf")))
    if not pdf_paths:
        return 0

    # Start clean to avoid duplicates across restarts (simple demo choice)
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    global collection
    collection = chroma_client.get_or_create_collection(COLLECTION_NAME)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    added = 0
    for p in pdf_paths:
        try:
            loader = PyPDFLoader(p)
            pages = loader.load()
            docs = splitter.split_documents(pages)
            topic = _infer_topic_from_filename(os.path.basename(p))
            for i, d in enumerate(docs):
                d.metadata.setdefault("source", p)
                d.metadata["topic"] = topic
                vec = embedder.embed_query(d.page_content)
                collection.add(
                    ids=[f"{os.path.basename(p)}::{i}"],
                    documents=[d.page_content],
                    metadatas=[d.metadata],
                    embeddings=[vec],
                )
                added += 1
        except Exception as e:
            logging.exception(f"Failed to ingest {p}: {e}")
    return added


# -----------------------------
# FastAPI app
# -----------------------------
app = FastAPI(title="Campus Q&A (Role-based)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class LoginReq(BaseModel):
    username: str
    role: str


class LoginRes(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str


class AskReq(BaseModel):
    question: str


class AskRes(BaseModel):
    role: str
    topic: str
    matched_keywords: List[str]
    answer: str
    sources: List[str]


@app.on_event("startup")
async def _startup():
    # Build the KB on boot; skip if already non-empty
    if collection.count() == 0:
        n = ingest_pdfs()
        logging.info(f"Ingested {n} chunks into Chroma from {DATA_DIR}")
    else:
        logging.info("Chroma collection already populated")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/login", response_model=LoginRes)
def login(req: LoginReq):
    role = req.role.strip().lower()
    if role not in ROLES:
        raise HTTPException(status_code=400, detail=f"Unknown role '{role}'. Allowed: {ROLES}")
    token = create_access_token(username=req.username, role=role)
    return LoginRes(access_token=token, role=role)


@app.get("/topics")
def topics():
    # for demo/debugging
    return {
        "roles": ROLES,
        "topics": TOPICS,
        "allowed_matrix": {r: sorted(list(t)) for r, t in ALLOWED_TOPICS.items()},
        "intent_keywords": KEYWORDS,
    }


@app.post("/ask", response_model=AskRes)
def ask(req: AskReq, request: Request, role: str = Depends(get_current_role)):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question cannot be empty")

    topic, hits = _detect_topic(question)

    # Guard: enforce role → topic policy
    if topic not in ALLOWED_TOPICS[role]:
        # Log the blocked attempt
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "role": role,
            "topic": topic,
            "question": question,
            "client": request.client.host if request.client else "?",
        }
        block_logger.info(json.dumps(rec))
        allowed = ", ".join(sorted(list(ALLOWED_TOPICS[role])))
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Access denied: role '{role}' cannot ask '{topic}'. Allowed topics: {allowed}.",
        )

    # Retrieve and answer
    context, sources = _build_context(question, topic)
    answer = _answer(question, topic, context)

    return AskRes(role=role, topic=topic, matched_keywords=hits, answer=answer, sources=sources)


# --------------
# Main (for local debugging: `python fastapi_role_backend.py`)
# --------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("fastapi_role_backend:app", host="0.0.0.0", port=8000, reload=True)
