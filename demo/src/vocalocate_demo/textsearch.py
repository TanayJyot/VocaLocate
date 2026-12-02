"""Text-only search: find a sound by typing, with no imitation. Two stages, multi-query fusion.

Stage 1 ("instant", what the user sees first): the raw query goes to two cheap retrievers and their
rankings are merged with Reciprocal Rank Fusion:
* lexical: BM25 over the tokens of each file's name and its two parent folders. SFX libraries are
  usually named descriptively ("Sword_Swing_Whoosh_03.wav"), and BM25 over a few thousand short
  documents costs well under a millisecond.
* CLAP: the query's CLAP text embedding against the library's cached CLAP audio embeddings
  (one text-encoder pass, about 10-20 ms on a CPU, plus a matrix-vector product).

Stage 2 ("refined"): the LLM query-rewriting workflow's plan (query_agent.py) adds 2-4 CLAP-style captions, each its
own CLAP ranking, and file-name keywords with synonyms for the lexical ranking; the raw query's
lists stay in. Every list is fused with RRF (k = 60, Cormack et al. 2009): RRF needs no score
calibration between CLAP cosines and BM25, which live on unrelated scales. Negative terms ("no
music") enter as negatively weighted lists, so clips that rank high for them are pushed down, and
negated words never count as positive file-name terms (in stage 1 the rules rewrite finds them).
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np

from .query_agent import NEGATORS, QueryPlan, rules_plan, stem, tokens

RRF_K = 60
NEGATIVE_WEIGHT = 0.5
_NEGATOR_TOKENS = frozenset(stem(w) for w in NEGATORS)


def doc_tokens(path: str) -> list[str]:
    """Tokens of a file's name and of its two parent folders (folder names are often the category)."""
    p = Path(str(path).replace("\\", "/"))
    return tokens(" ".join([p.stem, *[q.name for q in list(p.parents)[:2]]]))


class LexicalIndex:
    """Okapi BM25 over file-name tokens. Postings are numpy arrays, so a query is a few vector adds."""

    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.n = len(docs)
        lengths = np.array([len(d) for d in docs], dtype=np.float32)
        avg = float(lengths.mean()) if self.n and lengths.sum() else 1.0
        norm = k1 * (1 - b + b * lengths / avg)
        postings: dict[str, list[tuple[int, int]]] = {}
        for i, d in enumerate(docs):
            for term, tf in Counter(d).items():
                postings.setdefault(term, []).append((i, tf))
        self.postings = {}
        for term, rows in postings.items():
            ids = np.array([r[0] for r in rows], dtype=np.int64)
            tf = np.array([r[1] for r in rows], dtype=np.float32)
            idf = math.log(1 + (self.n - len(rows) + 0.5) / (len(rows) + 0.5))
            self.postings[term] = (ids, (idf * tf * (k1 + 1) / (tf + norm[ids])).astype(np.float32))

    @classmethod
    def from_paths(cls, paths: list[str]) -> "LexicalIndex":
        return cls([doc_tokens(p) for p in paths])

    def scores(self, terms: list[str]) -> np.ndarray:
        """BM25 of every document for the query terms (each distinct term counted once)."""
        out = np.zeros(self.n, dtype=np.float32)
        for term in dict.fromkeys(terms):
            hit = self.postings.get(term)
            if hit is not None:
                out[hit[0]] += hit[1]
        return out


def rrf(lists: list[tuple[np.ndarray, float]], n: int, k: int = RRF_K) -> np.ndarray:
    """Weighted Reciprocal Rank Fusion: sum of w / (k + rank) over the lists.

    Each list is (scores, weight) over the same n documents, higher is better. Documents with a
    non-finite score (e.g. no lexical match) are not in that list and get nothing from it.
    """
    fused = np.zeros(n, dtype=np.float64)
    for scores, weight in lists:
        ranked = np.flatnonzero(np.isfinite(scores))
        order = ranked[np.argsort(-scores[ranked], kind="stable")]
        fused[order] += weight / (k + 1 + np.arange(len(order)))
    return fused


def lexical_list(lex: LexicalIndex, terms: list[str]) -> np.ndarray:
    """BM25 scores with non-matching files marked -inf (absent from the ranking, not ranked last)."""
    s = lex.scores(terms)
    return np.where(s > 0, s, -np.inf)


def rank_lists(lex: LexicalIndex | None, clap_scores, query: str, plan: QueryPlan | None = None) -> list[dict]:
    """The ranked lists to fuse for a query, optionally expanded by a plan.

    `clap_scores(text)` returns CLAP text-to-audio scores for every library clip, or None when no
    CLAP is loaded (then the search is lexical only). Each list is {"name", "scores", "weight"}.
    """
    lists = []
    negatives = plan.negative if plan else rules_plan(query).negative
    unwanted = _NEGATOR_TOKENS | {t for n in negatives for t in tokens(n)}
    q_terms = [t for t in tokens(query) if t not in unwanted]
    texts = [query] + ([c for c in plan.captions if c.lower() != query.lower()] if plan else [])
    for i, text in enumerate(texts):
        s = clap_scores(text)
        if s is None:
            break
        lists.append({"name": "clap:query" if i == 0 else f"clap:{text}", "scores": s, "weight": 1.0})
    if lex is not None:
        terms = [t for t in dict.fromkeys(q_terms + (plan.keywords if plan else [])) if t not in unwanted]
        if terms:
            lists.append({"name": "lexical", "scores": lexical_list(lex, terms), "weight": 1.0})
    if plan:
        for neg in plan.negative:
            s = clap_scores(f"the sound of {neg}")
            if s is not None:
                lists.append({"name": f"not:{neg}", "scores": s, "weight": -NEGATIVE_WEIGHT})
            if lex is not None:
                lists.append({"name": f"not-lexical:{neg}", "scores": lexical_list(lex, tokens(neg)),
                              "weight": -NEGATIVE_WEIGHT})
    return lists


def fuse_lists(lists: list[dict], n: int) -> np.ndarray:
    return rrf([(x["scores"], x["weight"]) for x in lists], n)


def library_clap_audio(cfg, library: str, index, clap, lock=None) -> tuple[np.ndarray, np.ndarray] | None:
    """(vectors, present) CLAP audio embeddings in the index's clip order, or None if no clip has one.

    Built from the same in-memory matrix the voice search's hints use (search.clap_matrix, which the
    app fills at index time in AppState.warm_text), so text search never embeds or reads the library a
    second time. `present` masks clips the warehouse no longer has: during a re-index the old index may
    hold deleted files, which are then left out of the CLAP ranking. The result is kept on the index
    object, so it is computed once per index.
    """
    from .search import clap_matrix

    hit = getattr(index, "_clap_audio", None)
    if hit is not None and hit[0] == clap.version:
        return hit[1]
    mat = clap_matrix(cfg, library, index, clap, lock=lock)
    out = None
    if len(mat.present):
        vectors = np.zeros((len(index.clip_ids), mat.audio.shape[1]), dtype=np.float32)
        vectors[mat.present] = mat.audio
        present = np.zeros(len(index.clip_ids), dtype=bool)
        present[mat.present] = True
        out = (vectors, present)
    index._clap_audio = (clap.version, out)
    return out
