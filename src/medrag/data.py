"""Loaders for MedQuAD and the TREC 2017 LiveQA medical test set."""

from __future__ import annotations

import csv
import glob
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

_WS = re.compile(r"\s+")


def clean(text: str | None) -> str:
    return _WS.sub(" ", (text or "")).strip()


@dataclass
class QAPair:
    qa_id: str
    source: str
    focus: str
    qtype: str
    question: str
    answer: str
    url: str


@dataclass
class Document:
    """A unit of the retrieval corpus (a chunk of an answer)."""

    doc_id: str
    parent_id: str
    title: str
    text: str
    url: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def indexed_text(self) -> str:
        return f"{self.title}. {self.text}" if self.title else self.text


def load_medquad(root: str) -> list[QAPair]:
    """Parse all MedQuAD XML files, keeping QA pairs that still have an answer.

    Three MedlinePlus subsets ship without answers for copyright reasons; they are skipped.
    """
    pairs: list[QAPair] = []
    for path in sorted(glob.glob(os.path.join(root, "*_*", "*.xml"))):
        doc = ET.parse(path).getroot()
        source = doc.get("source", "")
        url = doc.get("url", "")
        focus = clean(doc.findtext("Focus"))
        for qa in doc.iter("QAPair"):
            q = qa.find("Question")
            answer = clean(qa.findtext("Answer"))
            if q is None or not answer:
                continue
            pairs.append(
                QAPair(
                    qa_id=q.get("qid", ""),
                    source=source,
                    focus=focus,
                    qtype=q.get("qtype", ""),
                    question=clean(q.text),
                    answer=answer,
                    url=url,
                )
            )
    return pairs


@dataclass
class LiveQAQuestion:
    qid: str          # numeric id as used in the qrels, e.g. "1"
    subject: str
    message: str
    paraphrase: str

    @property
    def original(self) -> str:
        return clean(f"{self.subject}. {self.message}")


def load_liveqa(xml_path: str) -> list[LiveQAQuestion]:
    root = ET.parse(xml_path).getroot()
    out = []
    for q in root.iter("NLM-QUESTION"):
        orig = q.find("Original-Question")
        out.append(
            LiveQAQuestion(
                qid=q.get("qid", "").replace("TQ", ""),
                subject=clean(orig.findtext("SUBJECT")) if orig is not None else "",
                message=clean(orig.findtext("MESSAGE")) if orig is not None else "",
                paraphrase=clean(q.findtext("NIST-PARAPHRASE")),
            )
        )
    return out


_POOL_RE = re.compile(r"Question:\s*(?P<q>.*?)\s*URL:\s*(?P<url>\S*)\s*Answer:\s*(?P<a>.*)", re.DOTALL)


def load_pool(csv_path: str) -> list[Document]:
    """Unique answers that were retrieved and judged for the LiveQA test questions."""
    docs, seen = [], set()
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["AnswerID"] in seen:  # the same answer was judged for several questions
                continue
            seen.add(row["AnswerID"])
            m = _POOL_RE.match(row["Answer"])
            if m:
                title, url, text = clean(m["q"]), m["url"], clean(m["a"])
            else:
                title, url, text = "", "", clean(row["Answer"])
            aid = row["AnswerID"]
            docs.append(Document(doc_id=aid, parent_id=aid, title=title, text=text, url=url))
    return docs


# LiveQA judgment labels -> graded relevance (Incorrect/Related are not relevant)
GRADES = {"1-Incorrect": 0, "2-Related": 0, "3-Incomplete": 1, "4-Excellent": 2}


def load_qrels(path: str) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            qid, label, aid = parts[:3]
            qrels.setdefault(qid, {})[aid] = GRADES.get(label, 0)
    return qrels
