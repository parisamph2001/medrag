"""Answer generation over retrieved passages, with citation and grounding checks."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass

from .data import Document
from .retrievers import tokenize

PROMPT = """You are a careful medical information assistant. Answer the question using ONLY the
numbered passages below. Cite the passages you use as [1], [2], ... after each sentence.
If the passages do not contain the answer, reply exactly: "I don't know based on the sources."
Do not give personal medical advice; suggest consulting a clinician when appropriate.

Question: {question}

Passages:
{passages}

Answer:"""


def format_passages(docs: list[Document]) -> str:
    return "\n".join(f"[{i}] ({d.url}) {d.indexed_text}" for i, d in enumerate(docs, 1))


def build_prompt(question: str, docs: list[Document]) -> str:
    return PROMPT.format(question=question, passages=format_passages(docs))


_SENT = re.compile(r"(?<=[.!?])\s+")


class ExtractiveBackend:
    """No LLM: returns the passage sentences that best overlap the question, with citations.

    Useful as a baseline and for tests; it can never hallucinate beyond the sources.
    """

    name = "extractive"

    def __init__(self, max_sentences: int = 3):
        self.max_sentences = max_sentences

    def generate(self, question: str, docs: list[Document]) -> str:
        q = set(tokenize(question))
        cands = []
        for i, d in enumerate(docs, 1):
            for pos, s in enumerate(_SENT.split(d.text)):
                toks = set(tokenize(s))
                if toks:
                    overlap = len(q & toks) / len(q) if q else 0.0
                    cands.append((overlap, -i, -pos, s.strip(), i))
        if not cands:
            return "I don't know based on the sources."
        cands.sort(reverse=True)
        picked = cands[: self.max_sentences]
        picked.sort(key=lambda c: (-c[1], -c[2]))
        return " ".join(f"{s} [{i}]" for _, _, _, s, i in picked)


class OllamaBackend:
    name = "ollama"

    def __init__(self, model: str = "mistral", host: str = "http://localhost:11434"):
        self.model, self.host = model, host

    def generate(self, question: str, docs: list[Document]) -> str:
        body = json.dumps(
            {"model": self.model, "prompt": build_prompt(question, docs), "stream": False,
             "options": {"temperature": 0}}
        ).encode()
        req = urllib.request.Request(f"{self.host}/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())["response"].strip()


class OpenAIBackend:
    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self.key = os.environ.get("OPENAI_API_KEY", "")

    def generate(self, question: str, docs: list[Document]) -> str:
        if not self.key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        body = json.dumps(
            {"model": self.model, "temperature": 0,
             "messages": [{"role": "user", "content": build_prompt(question, docs)}]}
        ).encode()
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"].strip()


def make_backend(name: str, **kw):
    if name == "extractive":
        return ExtractiveBackend()
    if name == "ollama":
        return OllamaBackend(kw.get("ollama_model", "mistral"))
    if name == "openai":
        return OpenAIBackend(kw.get("openai_model", "gpt-4o-mini"))
    raise ValueError(f"unknown backend {name!r}")


_CITE = re.compile(r"\[(\d+)\]")


@dataclass
class GroundingReport:
    grounded_fraction: float   # share of answer sentences supported by the passages
    invalid_citations: int     # citations that point to passages that do not exist
    uncited_sentences: int


def grounding(answer: str, docs: list[Document], min_overlap: float = 0.5) -> GroundingReport:
    """Cheap faithfulness check: does each sentence's content appear in the sources?"""
    source = set(tokenize(" ".join(d.indexed_text for d in docs)))
    sents = [s for s in _SENT.split(answer) if tokenize(_CITE.sub("", s))]
    grounded = invalid = uncited = 0
    for s in sents:
        cites = [int(c) for c in _CITE.findall(s)]
        invalid += sum(1 for c in cites if c < 1 or c > len(docs))
        uncited += int(not cites)
        toks = set(tokenize(_CITE.sub("", s)))
        if toks and len(toks & source) / len(toks) >= min_overlap:
            grounded += 1
    frac = grounded / len(sents) if sents else 1.0
    return GroundingReport(frac, invalid, uncited)
