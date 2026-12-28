"""Split long answers into overlapping word windows."""

from __future__ import annotations

from .data import Document, QAPair


def chunk_words(text: str, max_words: int = 160, overlap: int = 40) -> list[str]:
    if max_words <= overlap:
        raise ValueError("max_words must be larger than overlap")
    words = text.split()
    if len(words) <= max_words:
        return [" ".join(words)] if words else []
    step = max_words - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return chunks


def build_corpus(
    pairs: list[QAPair], max_words: int = 160, overlap: int = 40, with_title: bool = False
) -> list[Document]:
    """One document per answer chunk.

    ``with_title`` controls whether the original MedQuAD question is indexed as a title.
    It is off for the known-item benchmark, otherwise retrieval would be trivial.
    """
    docs = []
    for p in pairs:
        for i, chunk in enumerate(chunk_words(p.answer, max_words, overlap)):
            docs.append(
                Document(
                    doc_id=f"{p.qa_id}#{i}",
                    parent_id=p.qa_id,
                    title=p.focus if with_title else "",
                    text=chunk,
                    url=p.url,
                    meta={"source": p.source, "qtype": p.qtype, "focus": p.focus},
                )
            )
    return docs
