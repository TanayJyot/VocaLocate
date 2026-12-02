"""Deployment: index a user's own SFX folders and search them with a vocal imitation.

This is the product flow from the "High-Level Product Flow" table, steps 1-6:

1. The user picks folders. The A2 library pipeline indexes them incrementally
   (unchanged files are skipped, moved files are recognised by hash).
2. Each clean library clip is embedded with the SFX encoder of the chosen model.
   Embeddings are cached in the lake's gold `embeddings` table, one part per
   library and model, so a second search embeds only new or changed files.
3. The query imitation goes through the same cleaning and log-mel steps as the
   SFX, then through the imitation encoder. It is not stored.
4. An optional text hint is scored against every clip with CLAP (audio
   embeddings cached the same way, and kept in memory per index from index
   time on) and fused with the voice score using the α tuned on validation.
5-6. The fused score ranks the library and the top K are returned with their
   path and project folder.

The library files need no categories or tags: metadata was only used to choose
negatives at training time.
"""

from __future__ import annotations

import io
import logging
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from vocalocate_pipeline import warehouse
from vocalocate_pipeline.flow_functions.audio import clean_array, clean_file
from vocalocate_pipeline.config import PipelineConfig
from vocalocate_pipeline.flow_functions.features import log_mel
from vocalocate_pipeline.flows import run_library_flow
from vocalocate_pipeline.lake import Lake
from vocalocate_pipeline.schemas import to_table

from .data import fit_frames
from .model import DualEncoder
from .train import TrainConfig, embed

log = logging.getLogger(__name__)


class _Features:
    """Feature lookup by clip_id for `train.embed`."""

    def __init__(self, paths: dict[str, str]):
        self.paths = paths

    def mel(self, clip_id: str) -> np.ndarray:
        return np.load(self.paths[clip_id]).astype(np.float32)


TEXT_CACHE_SIZE = 1024  # hint strings whose CLAP text embedding is kept per scorer


@dataclass
class ClapAudio:
    """A library's CLAP audio vectors: row j belongs to clip position present[j] of its index."""

    audio: np.ndarray
    present: np.ndarray
    version: str | None


@dataclass
class LibraryIndex:
    clip_ids: list[str]
    paths: list[str]
    projects: list[str | None]
    vectors: np.ndarray
    n_embedded: int  # how many clips were embedded now (the rest came from the cache)
    # Each score vector follows this index's clip order, including during re-indexing.
    text_score_cache: dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False, compare=False)
    # CLAP audio matrix for text hints, built at index time (AppState.warm_text) or by the first hint.
    clap: ClapAudio | None = field(default=None, init=False, repr=False, compare=False)


def _sql_str(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def index_library(
    cfg: PipelineConfig,
    roots: list[Path],
    library: str,
    model: DualEncoder,
    tcfg: TrainConfig,
    model_version: str,
    scan: bool = True,
    lock=None,
    progress=None,
) -> LibraryIndex:
    """Scan (optional), then embed every library clip, reusing cached embeddings.

    `lock` (a context manager) guards every warehouse access: the library flow then runs with
    load=False and the warehouse is rebuilt under the lock, so concurrent readers never race the
    rebuild. `progress(done, total)` is called while new clips are embedded.
    """
    guard = lock if lock is not None else nullcontext()
    if scan:
        summary = run_library_flow(roots, cfg, library=library, load=lock is None)
        if lock is not None:
            with guard:
                warehouse.load(cfg)
        log.info("library flow: %s", summary.as_dict())
    with guard:
        rows = _library_rows(cfg, library)
    lake = Lake(cfg.lake_root)
    part = f"library_{library}__{model_version}"
    cached = lake.read("embeddings", part)
    known = {r["clip_id"]: r["vector"] for r in cached.to_pylist()} if cached is not None else {}

    clip_ids = list(dict.fromkeys(r[0] for r in rows))
    missing = [cid for cid in clip_ids if cid not in known]
    if missing:
        feats = _Features({r[0]: r[3] for r in rows})
        step = 256
        for start in range(0, len(missing), step):
            chunk = missing[start : start + step]
            for cid, vec in zip(chunk, embed(model, feats, chunk, "sfx", tcfg)):
                known[cid] = vec.tolist()
            if progress is not None:
                progress(min(start + step, len(missing)), len(missing))
    # Rewrite the part with only the clips that are still in the library.
    table = to_table(
        "embeddings",
        [
            {"clip_id": cid, "source": f"library_{library}", "model_version": model_version, "tower": "sfx",
             "vector": known[cid]}
            for cid in clip_ids
        ],
    )
    lake.write("embeddings", part, table)
    vectors = np.array([known[cid] for cid in clip_ids], dtype=np.float32).reshape(len(clip_ids), -1)
    first_path = {}
    for cid, path, project, _ in rows:
        first_path.setdefault(cid, (path, project))
    return LibraryIndex(
        clip_ids=clip_ids,
        paths=[first_path[c][0] for c in clip_ids],
        projects=[first_path[c][1] for c in clip_ids],
        vectors=vectors,
        n_embedded=len(missing),
    )


def _library_rows(cfg: PipelineConfig, library: str) -> list[tuple]:
    if not cfg.warehouse_path.exists():
        return []
    return warehouse.query(
        cfg,
        "SELECT DISTINCT clip_id, path, project_id, feature_path FROM v_library_index "
        f"WHERE library = {_sql_str(library)} ORDER BY path",
    )


def cached_index(cfg: PipelineConfig, library: str, model_version: str, lock=None) -> LibraryIndex | None:
    """The library's index from cached embeddings alone (no scan, no embedding), or None.

    Only returned when the cache covers every clip of the last completed scan, so ids (positions in
    the path-ordered list) agree with every other model's index of the library.
    """
    with lock if lock is not None else nullcontext():
        rows = _library_rows(cfg, library)
    if not rows:
        return None
    cached = Lake(cfg.lake_root).read("embeddings", f"library_{library}__{model_version}")
    if cached is None:
        return None
    known = {r["clip_id"]: r["vector"] for r in cached.to_pylist()}
    clip_ids = list(dict.fromkeys(r[0] for r in rows))
    if any(cid not in known for cid in clip_ids):
        return None
    first_path = {}
    for cid, path, project, _ in rows:
        first_path.setdefault(cid, (path, project))
    return LibraryIndex(
        clip_ids=clip_ids,
        paths=[first_path[c][0] for c in clip_ids],
        projects=[first_path[c][1] for c in clip_ids],
        vectors=np.array([known[c] for c in clip_ids], dtype=np.float32).reshape(len(clip_ids), -1),
        n_embedded=0,
    )


def lap(timings: dict | None, stage: str, t0: float) -> float:
    """Add the milliseconds since `t0` to `timings[stage]` (if timings are being collected); return the new t0.

    Search-path functions take an optional `timings` dict so the app can report where a query's time
    went (the `timings` field of /api/search, and `vocalocate-demo latency`) without a profiler.
    """
    now = time.perf_counter()
    if timings is not None:
        timings[stage] = timings.get(stage, 0.0) + 1000 * (now - t0)
    return now


@torch.no_grad()
def embed_query(audio: Path | bytes, model: DualEncoder, tcfg: TrainConfig, cfg: PipelineConfig,
                timings: dict | None = None) -> np.ndarray:
    """Clean and featurise a recorded imitation exactly like the SFX, then embed it.

    `audio` is a file or the recording's bytes. The app passes bytes: decoding from memory skips the
    temp-file write, flush and delete that used to sit on every query. If the model carries an ONNX
    Runtime query encoder (`model.query_encoder`, attached by the app on the CPU, see ort.py), it runs
    the forward; it gives the same embedding as the PyTorch tower.
    """
    t0 = time.perf_counter()
    if isinstance(audio, (bytes, bytearray)):
        try:
            data, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
        except Exception as exc:  # soundfile raises several error types for bad input, as in clean_file
            raise ValueError(f"could not decode the recording ({type(exc).__name__}); send a WAV file") from exc
        t0 = lap(timings, "decode", t0)
        res = clean_array(data, sr, cfg.audio)
    else:
        res = clean_file(Path(audio), cfg.audio)
    if res.status != "ok":
        name = "" if isinstance(audio, (bytes, bytearray)) else f" {audio}"
        raise ValueError(f"query{name} rejected by cleaning: {res.reject_reason}")
    t0 = lap(timings, "clean", t0)
    mel = fit_frames(log_mel(res.audio, cfg.audio.sample_rate, cfg.features), tcfg.frames)
    t0 = lap(timings, "log_mel", t0)
    fast = getattr(model, "query_encoder", None)
    if fast is not None:
        out = fast(mel[None])[0]
    else:
        model.eval()
        device = next(model.parameters()).device
        out = model.embed_imitation(torch.from_numpy(mel[None]).to(device)).cpu().numpy()[0]
    lap(timings, "encode", t0)
    return out


# CLAP matrices are built under one lock: a build may embed a whole library with CLAP and rewrites the
# library's lake part, so two builds (index-time precompute and a query-time fallback) must not overlap.
_clap_build = threading.Lock()


def clap_busy() -> bool:
    """True while some library's CLAP audio matrix is being built (a hint would have to wait for it)."""
    return _clap_build.locked()


def share_clap(src: LibraryIndex | None, dst: LibraryIndex) -> bool:
    """Give `dst` the CLAP audio matrix of `src` when both list the same clips in the same order.

    The matrix belongs to the library, not to a model, so every model's index of a library and the
    fresh index of an unchanged re-scan can share one copy. Never shared by position alone, and only a
    complete matrix: one built while a re-index had dropped some of `src`'s clips from the warehouse
    gives those clips the lowest text score, which must not carry over to an index that has them back.
    """
    if (src is None or src.clap is None or dst.clap is not None or src.clip_ids != dst.clip_ids
            or len(src.clap.present) != len(src.clip_ids)):
        return False
    dst.clap = src.clap
    return True


def clap_matrix(cfg: PipelineConfig, library: str, index: LibraryIndex, clap, lock=None,
                timings: dict | None = None) -> ClapAudio:
    """The library's CLAP audio embeddings in index order, built once per index and kept in memory.

    Before, every new hint re-queried the warehouse and re-read (and rewrote) the library's Parquet
    part, and the first hint CLAP-embedded the whole library on the query path. The app now builds this
    at index time (AppState.warm_text); a query only builds it if that has not happened yet.
    """
    from .text import cached_audio_embeddings

    hit = index.clap
    if hit is not None and hit.version == getattr(clap, "version", None):
        return hit
    with _clap_build:
        hit = index.clap
        if hit is not None and hit.version == getattr(clap, "version", None):
            return hit
        t0 = time.perf_counter()
        with lock if lock is not None else nullcontext():
            rows = warehouse.query(
                cfg,
                f"SELECT clip_id, clean_path FROM clips WHERE source = {_sql_str('library_' + library)} "
                "AND status = 'ok'",
            )
        clean = dict(rows)
        t0 = lap(timings, "warehouse", t0)
        # While a re-index runs, the index may still hold clips the new scan dropped (deleted files): only
        # clips still in the warehouse get a CLAP vector; text_scores gives the rest the lowest score.
        present = np.array([i for i, c in enumerate(index.clip_ids) if c in clean], dtype=np.int64)
        ids = [index.clip_ids[i] for i in present]
        audio = (cached_audio_embeddings(cfg, f"library_{library}__clap", ids, [clean[c] for c in ids], clap)
                 if ids else np.zeros((0, 0), np.float32))
        lap(timings, "clap_audio", t0)
        index.clap = ClapAudio(audio, present, getattr(clap, "version", None))
        return index.clap


def text_embedding(clap, text: str) -> np.ndarray:
    """CLAP's text embedding of a hint, cached per scorer (ClapScorer.text_cache) when it has a cache."""
    cache = getattr(clap, "text_cache", None)
    if cache is None:
        return clap.embed_text([text])[0]
    vec = cache.get(text)
    if vec is None:
        if len(cache) >= TEXT_CACHE_SIZE:
            cache.pop(next(iter(cache), None), None)  # oldest first; another request may have evicted it
        vec = cache[text] = clap.embed_text([text])[0]
    return vec


def text_scores(cfg: PipelineConfig, library: str, index: LibraryIndex, text: str, clap, lock=None,
                timings: dict | None = None) -> np.ndarray:
    """CLAP text-hint scores for every library clip (step 4 of the product flow).

    One (N × 512) @ (512,) product against the in-memory CLAP matrix plus a cached text embedding, so
    a new hint costs well under a millisecond per thousand clips once the library is warm.
    """
    mat = clap_matrix(cfg, library, index, clap, lock=lock, timings=timings)
    t0 = time.perf_counter()
    scores = np.zeros(len(index.clip_ids), dtype=np.float32)
    if len(mat.present):
        query = text_embedding(clap, text)
        t0 = lap(timings, "text_embed", t0)
        got = mat.audio @ query
        scores[:] = got.min()
        scores[mat.present] = got
        lap(timings, "text_score", t0)
    return scores


def search(
    index: LibraryIndex, query_vec: np.ndarray, k: int = 5, text: np.ndarray | None = None, alpha: float = 0.5
) -> list[dict]:
    """Rank the library by voice score, or by α·z(voice) + (1−α)·z(text) when text scores are given.

    One matrix-vector product, then argpartition for the top k (O(N) instead of a full O(N log N)
    sort); only those k are sorted, by score and then by position so ties rank deterministically.
    Each hit carries its position `id` and raw `voice_score`, so callers need no second pass.
    """
    voice = index.vectors @ query_vec
    scores = voice
    if text is not None:
        from .fusion import fuse

        scores = fuse(voice[None], text[None], alpha)[0]
    k = max(0, min(k, len(scores)))
    if 0 < k < len(scores):
        # Every clip scoring at least the k-th best, so a tie across the cut is settled by position below,
        # not by whichever tied clips argpartition happened to put first.
        kth = scores[np.argpartition(-scores, k - 1)[k - 1]]
        top = np.flatnonzero(scores >= kth)
    else:
        top = np.arange(k)
    top = top[np.lexsort((top, -scores[top]))][:k]
    return [
        {"rank": r + 1, "score": float(scores[i]), "path": index.paths[i], "project": index.projects[i],
         "id": int(i), "voice_score": float(voice[i])}
        for r, i in enumerate(top)
    ]
