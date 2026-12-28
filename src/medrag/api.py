"""FastAPI service: POST /ask {"question": "..."} -> answer, citations, confidence, abstained."""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel

from .generate import make_backend
from .pipeline import RAGPipeline

app = FastAPI(title="medrag", version="0.1.0")


class Query(BaseModel):
    question: str


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    backend = make_backend(os.environ.get("MEDRAG_BACKEND", "extractive"),
                           ollama_model=os.environ.get("MEDRAG_OLLAMA_MODEL", "mistral"))
    return RAGPipeline.load(os.environ.get("MEDRAG_INDEX_DIR", "artifacts"), backend=backend)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(q: Query):
    return get_pipeline().ask(q.question).to_dict()
