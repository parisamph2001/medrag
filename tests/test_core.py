import numpy as np
import pytest

from medrag.abstain import Abstainer, clopper_pearson_lower, risk_coverage
from medrag.chunking import chunk_words
from medrag.data import Document
from medrag.generate import ExtractiveBackend, grounding
from medrag.metrics import dedupe_parents, hit_at_k, ndcg_at_k, recall_at_k, reciprocal_rank
from medrag.pipeline import RAGPipeline
from medrag.retrievers import BM25Retriever, HybridRetriever, LSARetriever, TfidfRetriever, tokenize

DOCS = [
    Document("d1", "d1", "Asthma", "Asthma is a chronic disease of the airways. Inhalers treat asthma."),
    Document("d2", "d2", "Diabetes", "Diabetes means high blood sugar. Insulin lowers blood glucose."),
    Document("d3", "d3", "Migraine", "Migraine causes severe headaches. Triptans relieve migraine attacks."),
    Document("d4", "d4", "Anemia", "Anemia is a low red blood cell count. Iron supplements can help."),
]
TEXTS = [d.indexed_text for d in DOCS]


def test_tokenize_drops_stopwords_and_plurals():
    assert tokenize("The tumors and the TUMOR") == ["tumor", "tumor"]


def test_chunking_overlap_and_coverage():
    words = " ".join(str(i) for i in range(25))
    chunks = chunk_words(words, max_words=10, overlap=3)
    assert chunks[0].split()[-3:] == chunks[1].split()[:3]
    assert chunks[-1].split()[-1] == "24"
    with pytest.raises(ValueError):
        chunk_words("a b", max_words=3, overlap=3)


@pytest.mark.parametrize("cls", [BM25Retriever, TfidfRetriever])
def test_sparse_retrievers_find_the_right_doc(cls):
    r = cls().fit(TEXTS)
    assert r.search("how is asthma treated with inhalers", 2)[0][0] == 0
    assert r.search("insulin for high blood sugar", 1)[0][0] == 1


def test_hybrid_and_lsa_run():
    r = HybridRetriever([BM25Retriever(), LSARetriever(n_components=2)]).fit(TEXTS)
    hits = r.search("migraine headache", 3)
    assert hits[0][0] == 2 and len(hits) == 3


def test_metrics():
    rels = {"a": 2, "b": 1, "c": 0}
    ranked = ["c", "a", "x", "b"]
    assert hit_at_k(ranked, rels, 1) == 0 and hit_at_k(ranked, rels, 2) == 1
    assert reciprocal_rank(ranked, rels) == 0.5
    assert recall_at_k(ranked, rels, 2) == 0.5
    assert 0 < ndcg_at_k(ranked, rels, 4) < 1
    assert ndcg_at_k(["a", "b"], rels, 2) == pytest.approx(1.0)
    assert dedupe_parents(["a#0", "a#1", "b#0"], {"a#0": "a", "a#1": "a", "b#0": "b"}) == ["a", "b"]


def test_clopper_pearson_and_abstainer():
    assert clopper_pearson_lower(0, 10) == 0.0
    assert 0.5 < clopper_pearson_lower(18, 20, 0.9) < 0.9
    rng = np.random.default_rng(0)
    conf = rng.uniform(size=400)
    correct = rng.uniform(size=400) < conf  # higher confidence -> more often right
    ab = Abstainer(target=0.8, confidence=0.9).fit(conf, correct)
    mask = ab.answer_mask(conf)
    assert 0 < mask.mean() < 1
    assert correct[mask].mean() >= 0.8
    cov, _risk, aurc = risk_coverage(conf, correct)
    assert cov[-1] == 1 and 0 < aurc < 0.5


def test_abstainer_refuses_when_target_unreachable():
    ab = Abstainer(target=0.99).fit(np.array([0.1, 0.9]), np.array([False, True]))
    assert ab.threshold == float("inf")


def test_extractive_answer_is_grounded_and_cited():
    ans = ExtractiveBackend().generate("what relieves migraine attacks", DOCS[2:3])
    assert "[1]" in ans
    rep = grounding(ans, DOCS[2:3])
    assert rep.grounded_fraction == 1.0 and rep.invalid_citations == 0


def test_grounding_flags_unsupported_and_bad_citations():
    rep = grounding("Penguins cure asthma quickly [7].", DOCS[:1])
    assert rep.grounded_fraction < 1.0 and rep.invalid_citations == 1


def test_pipeline_answers_or_abstains(tmp_path):
    r = BM25Retriever().fit(TEXTS)
    pipe = RAGPipeline(r, DOCS, Abstainer(threshold=0.0), top_k=3, max_passages=2)
    out = pipe.ask("iron for anemia")
    assert not out.abstained and out.citations[0]["doc_id"] == "d4"
    pipe.abstainer.threshold = float("inf")
    assert pipe.ask("iron for anemia").abstained
    pipe.save(tmp_path)
    again = RAGPipeline.load(tmp_path)
    assert again.ask("iron for anemia").abstained
