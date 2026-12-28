"""Command line: medrag {eval-liveqa,eval-medquad,build,ask}."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from .abstain import Abstainer
from .chunking import build_corpus
from .data import load_medquad, load_pool
from .evaluate import eval_liveqa, eval_medquad
from .generate import make_backend
from .pipeline import RAGPipeline
from .retrievers import make_retriever


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _write(cfg, name, obj):
    os.makedirs(cfg["paths"]["reports_dir"], exist_ok=True)
    path = os.path.join(cfg["paths"]["reports_dir"], name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    return path


def cmd_eval_liveqa(cfg, args):
    results = []
    for name in args.retrievers:
        for field in ["original", "paraphrase"]:
            res = eval_liveqa(cfg, name, field)
            results.append(res["summary"])
            pd.DataFrame(res["rows"]).to_csv(
                os.path.join(cfg["paths"]["reports_dir"], f"liveqa_{name}_{field}.csv"), index=False)
            s = res["summary"]
            print(f"{s['retriever']:<18} {field:<10} hit@1={s['hit@1']:.3f} hit@10={s['hit@10']:.3f} "
                  f"MRR={s['mrr']:.3f} nDCG@10={s['ndcg@10']:.3f}")
    print("->", _write(cfg, "liveqa_summary.json", results))


def cmd_eval_medquad(cfg, args):
    results = []
    for name in args.retrievers:
        s = eval_medquad(cfg, name, args.n)["summary"]
        results.append(s)
        print(f"{s['retriever']:<18} hit@1={s['hit@1']:.3f} hit@10={s['hit@10']:.3f} MRR={s['mrr']:.3f}")
    print("->", _write(cfg, "medquad_summary.json", results))


def cmd_build(cfg, args):
    """Build the served index and calibrate its abstention threshold.

    ``--corpus pool`` (default) indexes the 2,479 judged NIH answers, which is the corpus the
    LiveQA labels refer to, so the calibrated threshold is valid for it. ``--corpus medquad``
    indexes all ~16k MedQuAD answers; the threshold is then only indicative.
    """
    c = cfg["chunking"]
    if args.corpus == "pool":
        docs = load_pool(cfg["paths"]["pool_csv"])
    else:
        docs = build_corpus(load_medquad(cfg["paths"]["medquad_dir"]), c["max_words"],
                            c["overlap_words"], with_title=True)
    r = make_retriever(args.retriever, cfg["retrieval"]["lsa_components"], cfg["retrieval"]["rrf_k"])
    r.fit([d.indexed_text for d in docs])
    rows = eval_liveqa(cfg, args.retriever, "original")["rows"]
    a = cfg["abstention"]
    ab = Abstainer(a["target_precision"], a["confidence_level"]).fit(
        np.array([x["confidence"] for x in rows]), np.array([x["top1_correct"] for x in rows]))
    RAGPipeline(r, docs, ab).save(cfg["paths"]["index_dir"])
    print(f"indexed {len(docs)} chunks with {r.name}; abstention threshold = {ab.threshold:.3f}")


def cmd_ask(cfg, args):
    g = cfg["generation"]
    backend = make_backend(args.backend or g["backend"], **g)
    pipe = RAGPipeline.load(cfg["paths"]["index_dir"], backend=backend,
                            max_passages=g["max_passages"])
    print(json.dumps(pipe.ask(args.question).to_dict(), indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="medrag")
    ap.add_argument("--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval-liveqa")
    e.add_argument("--retrievers", nargs="+", default=["bm25", "tfidf", "lsa", "hybrid"])
    m = sub.add_parser("eval-medquad")
    m.add_argument("--retrievers", nargs="+", default=["bm25", "tfidf", "lsa", "hybrid"])
    m.add_argument("-n", type=int, default=2000)
    b = sub.add_parser("build")
    b.add_argument("--retriever", default="bm25")
    b.add_argument("--corpus", choices=["pool", "medquad"], default="pool")
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--backend", choices=["extractive", "ollama", "openai"])
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    {"eval-liveqa": cmd_eval_liveqa, "eval-medquad": cmd_eval_medquad,
     "build": cmd_build, "ask": cmd_ask}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
