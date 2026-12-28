"""End-to-end RAG: retrieve -> decide (answer or abstain) -> generate -> check grounding."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass

import joblib

from .abstain import Abstainer
from .data import Document
from .generate import ExtractiveBackend, grounding
from .retrievers import Retriever

ABSTAIN_MSG = (
    "I'm not confident the sources answer this question, so I won't guess. "
    "Please ask a clinician or check an official source such as MedlinePlus."
)


@dataclass
class Answer:
    question: str
    answer: str
    abstained: bool
    confidence: float
    threshold: float
    citations: list[dict]
    grounded_fraction: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class RAGPipeline:
    def __init__(self, retriever: Retriever, docs: list[Document],
                 abstainer: Abstainer | None = None, backend=None, top_k: int = 10,
                 max_passages: int = 4):
        self.retriever, self.docs = retriever, docs
        self.abstainer = abstainer or Abstainer(threshold=0.0)
        self.backend = backend or ExtractiveBackend()
        self.top_k, self.max_passages = top_k, max_passages

    def retrieve(self, question: str) -> list[tuple[Document, float]]:
        return [(self.docs[i], s) for i, s in self.retriever.search(question, self.top_k)]

    def ask(self, question: str) -> Answer:
        hits = self.retrieve(question)
        conf = self.retriever.confidence(question, [s for _, s in hits])
        passages = [d for d, _ in hits[: self.max_passages]]
        citations = [
            {"n": i, "doc_id": d.doc_id, "title": d.title, "url": d.url}
            for i, d in enumerate(passages, 1)
        ]
        if conf < self.abstainer.threshold:
            return Answer(question, ABSTAIN_MSG, True, conf, self.abstainer.threshold, citations)
        text = self.backend.generate(question, passages)
        report = grounding(text, passages)
        return Answer(question, text, False, conf, self.abstainer.threshold, citations,
                      report.grounded_fraction)

    def save(self, index_dir: str) -> None:
        os.makedirs(index_dir, exist_ok=True)
        joblib.dump({"retriever": self.retriever, "docs": self.docs,
                     "abstainer": self.abstainer}, os.path.join(index_dir, "index.joblib"))

    @classmethod
    def load(cls, index_dir: str, backend=None, **kw) -> RAGPipeline:
        obj = joblib.load(os.path.join(index_dir, "index.joblib"))
        return cls(obj["retriever"], obj["docs"], obj["abstainer"], backend=backend, **kw)
