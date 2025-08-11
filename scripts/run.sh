#!/usr/bin/env bash
set -e
# pull local models for Ollama (one-time)
ollama pull phi3:mini
ollama pull nomic-embed-text
# start API
uvicorn fastapi_role_backend:app --host 0.0.0.0 --port 8000 --reload
