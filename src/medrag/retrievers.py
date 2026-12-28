"""Sparse, latent-semantic, dense (optional) and hybrid retrievers with one interface."""

from __future__ import annotations

import re

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    toks = []
    for t in _TOKEN.findall(text.lower()):
        if t in ENGLISH_STOP_WORDS or len(t) < 2:
            continue
        # light plural stripping keeps "tumors" and "tumor" together
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        toks.append(t)
    return toks


class Retriever:
    name = "base"

    def fit(self, texts: list[str]) -> Retriever:
        raise NotImplementedError

    def score_all(self, query: str) -> np.ndarray:
        raise NotImplementedError

    def confidence(self, query: str, scores: list[float]) -> float:
        """How sure is the retriever about its first hit? Default: relative top-1/top-2 margin."""
        if len(scores) < 2 or scores[0] <= 0:
            return 0.0
        return float((scores[0] - scores[1]) / scores[0])

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        scores = self.score_all(query)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, texts):
        self.vec = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
        tf = self.vec.fit_transform(texts).tocsc().astype(np.float64)
        n_docs = tf.shape[0]
        df = np.diff(tf.indptr)
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        dl = np.asarray(tf.sum(axis=1)).ravel()
        norm = self.k1 * (1 - self.b + self.b * dl / dl.mean())
        tf = tf.tocoo()
        w = tf.data * (self.k1 + 1) / (tf.data + norm[tf.row])
        self.weights = sparse.csc_matrix((w, (tf.row, tf.col)), shape=tf.shape)
        return self

    def confidence(self, query, scores):
        # top-1 BM25 score per distinct query term: long, specific matches score high
        n_terms = len(set(tokenize(query))) or 1
        return float(scores[0] / n_terms) if scores else 0.0

    def score_all(self, query):
        q = self.vec.transform([query])
        q.data = np.ones_like(q.data)
        q = sparse.csr_matrix(q.multiply(self.idf))
        return (self.weights @ q.T).toarray().ravel()


class TfidfRetriever(Retriever):
    name = "tfidf"

    def fit(self, texts):
        self.vec = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None,
            ngram_range=(1, 2), sublinear_tf=True, min_df=1,
        )
        self.mat = self.vec.fit_transform(texts)
        return self

    def score_all(self, query):
        return np.asarray((self.mat @ self.vec.transform([query]).T).todense()).ravel()


class LSARetriever(Retriever):
    """Latent semantic analysis: a dense, fully local semantic baseline (no model download)."""

    name = "lsa"

    def __init__(self, n_components: int = 256, seed: int = 0):
        self.n_components, self.seed = n_components, seed

    def fit(self, texts):
        self.vec = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True,
            min_df=2 if len(texts) > 50 else 1,
        )
        x = self.vec.fit_transform(texts)
        k = max(2, min(self.n_components, x.shape[1] - 1, x.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=self.seed)
        self.emb = normalize(self.svd.fit_transform(x))
        return self

    def score_all(self, query):
        q = normalize(self.svd.transform(self.vec.transform([query])))
        return self.emb @ q.ravel()


class DenseRetriever(Retriever):
    """Sentence-transformers embeddings. Optional: pip install medrag[dense]."""

    name = "dense"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name

    def fit(self, texts):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(self.model_name)
        self.emb = self.model.encode(texts, normalize_embeddings=True, batch_size=64)
        return self

    def score_all(self, query):
        q = self.model.encode([query], normalize_embeddings=True)[0]
        return self.emb @ q


class HybridRetriever(Retriever):
    """Reciprocal rank fusion of several retrievers."""

    name = "hybrid"

    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60, depth: int = 100):
        self.retrievers, self.rrf_k, self.depth = retrievers, rrf_k, depth
        self.name = "hybrid(" + "+".join(r.name for r in retrievers) + ")"

    def fit(self, texts):
        for r in self.retrievers:
            r.fit(texts)
        self.n = len(texts)
        return self

    def score_all(self, query):
        fused = np.zeros(self.n)
        for r in self.retrievers:
            for rank, (idx, _) in enumerate(r.search(query, self.depth)):
                fused[idx] += 1.0 / (self.rrf_k + rank + 1)
        return fused


def make_retriever(name: str, lsa_components: int = 256, rrf_k: int = 60) -> Retriever:
    if name == "bm25":
        return BM25Retriever()
    if name == "tfidf":
        return TfidfRetriever()
    if name == "lsa":
        return LSARetriever(lsa_components)
    if name == "dense":
        return DenseRetriever()
    if name == "hybrid":
        return HybridRetriever([BM25Retriever(), LSARetriever(lsa_components)], rrf_k=rrf_k)
    raise ValueError(f"unknown retriever {name!r}")
