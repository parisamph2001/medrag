"""Benchmarks.

1. LiveQA (main): 103 real consumer health questions from TREC 2017 LiveQA-Med, ranked
   against the 2,479 MedQuAD answers that were manually judged for them. Relevant means
   judged "Incomplete" or "Excellent". Also used to calibrate and test abstention.
2. MedQuAD known-item (sanity check): a MedQuAD question must retrieve its own answer
   among all ~16k answers, with the questions *not* indexed.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import roc_auc_score

from .abstain import Abstainer, risk_coverage
from .chunking import build_corpus
from .data import load_liveqa, load_medquad, load_pool, load_qrels
from .metrics import dedupe_parents, hit_at_k, ndcg_at_k, recall_at_k, reciprocal_rank
from .retrievers import make_retriever


def _rank(retriever, docs, query, depth=50):
    hits = retriever.search(query, depth)
    return [docs[i].parent_id for i, _ in hits], [s for _, s in hits]


def eval_liveqa(cfg: dict, retriever_name: str, query_field: str = "original") -> dict:
    p = cfg["paths"]
    docs = load_pool(p["pool_csv"])
    qrels = load_qrels(p["qrels"])
    questions = {q.qid: q for q in load_liveqa(p["liveqa_xml"])}
    r = make_retriever(retriever_name, cfg["retrieval"]["lsa_components"], cfg["retrieval"]["rrf_k"])
    t0 = time.time()
    r.fit([d.indexed_text for d in docs])
    fit_s = time.time() - t0

    rows = []
    for qid, rels in sorted(qrels.items(), key=lambda kv: int(kv[0])):
        q = questions.get(qid)
        if q is None:
            continue
        text = q.original if query_field == "original" else (q.paraphrase or q.original)
        ranked, scores = _rank(r, docs, text)
        ranked = dedupe_parents(ranked, {})
        has_rel = any(g > 0 for g in rels.values())
        rows.append({
            "qid": qid, "has_relevant": has_rel,
            "hit@1": hit_at_k(ranked, rels, 1), "hit@5": hit_at_k(ranked, rels, 5),
            "hit@10": hit_at_k(ranked, rels, 10), "mrr": reciprocal_rank(ranked, rels),
            "ndcg@10": ndcg_at_k(ranked, rels, 10), "recall@10": recall_at_k(ranked, rels, 10),
            "confidence": r.confidence(text, scores),
            "top1_correct": bool(rels.get(ranked[0], 0) > 0) if ranked else False,
        })

    answerable = [x for x in rows if x["has_relevant"]]
    summary = {
        "benchmark": "liveqa", "retriever": r.name, "query_field": query_field,
        "n_questions": len(rows), "n_answerable": len(answerable), "corpus_size": len(docs),
        "fit_seconds": round(fit_s, 2),
    }
    for m in ["hit@1", "hit@5", "hit@10", "mrr", "ndcg@10", "recall@10"]:
        summary[m] = float(np.nanmean([x[m] for x in answerable]))
    summary["abstention"] = eval_abstention(rows, cfg["abstention"])
    return {"summary": summary, "rows": rows}


def eval_abstention(rows: list[dict], acfg: dict) -> dict:
    """Repeated 50/50 calibration/test splits over all questions (answerable or not)."""
    conf = np.array([x["confidence"] for x in rows])
    correct = np.array([x["top1_correct"] for x in rows])
    rng = np.random.default_rng(acfg["seed"])
    cov, prec, n_ans = [], [], []
    for _ in range(acfg["n_splits"]):
        idx = rng.permutation(len(rows))
        cal, test = idx[: len(idx) // 2], idx[len(idx) // 2 :]
        ab = Abstainer(acfg["target_precision"], acfg["confidence_level"]).fit(conf[cal], correct[cal])
        mask = ab.answer_mask(conf[test])
        cov.append(mask.mean())
        n_ans.append(int(mask.sum()))
        if mask.any():
            prec.append(correct[test][mask].mean())
    _, _, aurc = risk_coverage(conf, correct)
    order = np.argsort(-conf)
    at_cov = {f"precision_at_{int(c * 100)}pct_coverage": float(correct[order][: max(1, round(c * len(rows)))].mean())
              for c in (0.25, 0.5, 0.75)}
    auroc = float(roc_auc_score(correct, conf)) if 0 < correct.sum() < len(correct) else float("nan")
    return {
        "confidence_auroc": auroc, **at_cov,
        "target_precision": acfg["target_precision"],
        "precision_at_full_coverage": float(correct.mean()),
        "coverage_mean": float(np.mean(cov)), "coverage_sd": float(np.std(cov)),
        "selective_precision_mean": float(np.mean(prec)) if prec else float("nan"),
        "selective_precision_sd": float(np.std(prec)) if prec else float("nan"),
        "splits_with_no_answers": int(sum(1 for n in n_ans if n == 0)),
        "aurc": aurc,
    }


def eval_medquad(cfg: dict, retriever_name: str, n_queries: int = 2000, seed: int = 0) -> dict:
    p, c = cfg["paths"], cfg["chunking"]
    pairs = load_medquad(p["medquad_dir"])
    docs = build_corpus(pairs, c["max_words"], c["overlap_words"], with_title=False)
    r = make_retriever(retriever_name, cfg["retrieval"]["lsa_components"], cfg["retrieval"]["rrf_k"])
    t0 = time.time()
    r.fit([d.indexed_text for d in docs])
    fit_s = time.time() - t0
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(pairs), size=min(n_queries, len(pairs)), replace=False)
    hits1, hits5, hits10, mrr = [], [], [], []
    t0 = time.time()
    for i in sample:
        qa = pairs[i]
        ranked = dedupe_parents([docs[j].parent_id for j, _ in r.search(qa.question, 50)], {})
        rels = {qa.qa_id: 1}
        hits1.append(hit_at_k(ranked, rels, 1))
        hits5.append(hit_at_k(ranked, rels, 5))
        hits10.append(hit_at_k(ranked, rels, 10))
        mrr.append(reciprocal_rank(ranked, rels))
    return {"summary": {
        "benchmark": "medquad_known_item", "retriever": r.name, "n_queries": len(sample),
        "n_qa_pairs": len(pairs), "corpus_chunks": len(docs), "fit_seconds": round(fit_s, 2),
        "ms_per_query": round(1000 * (time.time() - t0) / len(sample), 2),
        "hit@1": float(np.mean(hits1)), "hit@5": float(np.mean(hits5)),
        "hit@10": float(np.mean(hits10)), "mrr": float(np.mean(mrr)),
    }}
