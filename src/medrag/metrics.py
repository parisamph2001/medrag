"""Ranking metrics. ``ranked`` is a list of ids, ``rels`` maps id -> graded relevance (0 = not)."""

from __future__ import annotations

import math


def recall_at_k(ranked: list[str], rels: dict[str, int], k: int) -> float:
    relevant = {d for d, g in rels.items() if g > 0}
    if not relevant:
        return float("nan")
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def hit_at_k(ranked: list[str], rels: dict[str, int], k: int) -> float:
    return float(any(rels.get(d, 0) > 0 for d in ranked[:k]))


def reciprocal_rank(ranked: list[str], rels: dict[str, int]) -> float:
    for i, d in enumerate(ranked, 1):
        if rels.get(d, 0) > 0:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], rels: dict[str, int], k: int) -> float:
    gains = sorted((g for g in rels.values() if g > 0), reverse=True)
    if not gains:
        return float("nan")
    dcg = sum((2 ** rels.get(d, 0) - 1) / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1))
    idcg = sum((2**g - 1) / math.log2(i + 1) for i, g in enumerate(gains[:k], 1))
    return dcg / idcg


def dedupe_parents(ranked_docs: list[str], parent_of: dict[str, str]) -> list[str]:
    """Collapse chunk ids to their parent answer, keeping first-seen order."""
    seen, out = set(), []
    for d in ranked_docs:
        p = parent_of.get(d, d)
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out
