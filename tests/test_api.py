import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from medrag import api
from medrag.abstain import Abstainer
from medrag.pipeline import RAGPipeline
from medrag.retrievers import BM25Retriever
from tests.test_core import DOCS, TEXTS


def test_ask_endpoint(monkeypatch):
    pipe = RAGPipeline(BM25Retriever().fit(TEXTS), DOCS, Abstainer(threshold=0.0))
    monkeypatch.setattr(api, "get_pipeline", lambda: pipe)
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok"}
    body = client.post("/ask", json={"question": "insulin and blood sugar"}).json()
    assert body["abstained"] is False and body["citations"][0]["doc_id"] == "d2"
