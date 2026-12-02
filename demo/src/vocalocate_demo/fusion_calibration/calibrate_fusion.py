"""Offline calibration of VocaLocate's frozen voice and CLAP retrieval branches.

The CLI has two deliberately separate phases. ``validate`` selects alpha using
only the named validation split; ``evaluate`` requires that report and the
same alpha, so held-out data cannot influence selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sys
from dataclasses import asdict
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

from vocalocate_pipeline.config import PipelineConfig, load_config
from vocalocate_pipeline.flow_functions.audio import clean_file
from vocalocate_pipeline.flow_functions.features import log_mel

from .. import train as T
from ..data import fit_frames
from ..fusion import fuse, znorm
from ..model import DualEncoder
from ..text import ClapScorer

log = logging.getLogger(__name__)

QUERY_COLUMNS = (
    "query_id", "imitation_path", "target_id", "recording_group", "split",
    "hint_condition", "text_hint", "sound_category", "acoustic_keywords",
    "additional_literal_descriptors",
)
CANDIDATE_COLUMNS = ("clip_id", "audio_path", "split", "sound_category", "recording_group")
ANNOTATION_ALIASES = {
    "category": "sound_category",
    "acoustic_tags": "acoustic_keywords",
    "additional_literal_descriptor": "additional_literal_descriptors",
}
CALIBRATION_VERSION = "fusion-calibration-v2"


class CalibrationError(ValueError):
    """An input or run configuration cannot support the requested phase."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_sha256(path: Path, cache: dict[str, str] | None = None) -> str:
    key = str(path.resolve())
    if cache is not None and key in cache:
        return cache[key]
    value = _sha256(path)
    if cache is not None:
        cache[key] = value
    return value


def _json_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _manifest_audio_path(value: str, root: Path) -> Path:
    """Resolve native absolute paths and relative paths from either separator convention."""
    if not value:
        raise CalibrationError("Audio path cannot be empty")
    native = Path(value).expanduser()
    if native.is_absolute():
        return native.resolve()
    windows = PureWindowsPath(value)
    if windows.anchor:
        raise CalibrationError(f"Audio path {value!r} is not absolute on this host. Use a path relative to --audio-root.")
    return (root / Path(*windows.parts)).resolve()


def _read_manifest(path: Path, required: tuple[str, ...], root: Path,
                   *, check_audio_files: bool = True) -> pd.DataFrame:
    if not path.is_file():
        raise CalibrationError(f"Manifest not found: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype=str)
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    frame = frame.rename(columns={k: v for k, v in ANNOTATION_ALIASES.items() if k in frame.columns})
    if frame.columns.duplicated().any():
        duplicates = frame.columns[frame.columns.duplicated()].tolist()
        raise CalibrationError(f"{path} has duplicate columns after aliases are applied: {duplicates}")
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise CalibrationError(f"{path} is missing required columns: {', '.join(missing)}")
    for col in frame.columns:
        frame[col] = frame[col].map(lambda x: x.strip() if isinstance(x, str) else x)

    path_column = "imitation_path" if "imitation_path" in required else "audio_path"
    resolved: list[str] = []
    for value in frame[path_column]:
        if not check_audio_files:
            # An exclusion may intentionally remove rows whose audio is not staged.
            resolved.append(value)
            continue
        candidate = _manifest_audio_path(value, root)
        if check_audio_files and not candidate.is_file():
            raise CalibrationError(f"Audio file listed in {path} does not exist: {candidate}")
        resolved.append(str(candidate))
    frame[path_column] = resolved
    if frame.empty:
        raise CalibrationError(f"Manifest has no rows: {path}")
    return frame


_EXCLUSION_RECORDING_COLUMNS = {
    "recording_id", "recording_ids", "source_recording_id", "source_recording_ids",
    "recording_group", "recording_groups", "freesound_id", "freesound_ids",
}
_EXCLUSION_REFERENCE_COLUMNS = {
    "clip_id", "candidate_id", "reference_id", "target_id",
}
_FREESOUND_ID = re.compile(r"(?:^|[^a-z0-9])freesound\s*[:/_-]?\s*(\d+)(?:$|[^0-9])", re.IGNORECASE)


def _id_tokens(value: str) -> set[str]:
    """Canonicalize Freesound upload IDs while preserving exact non-Freesound IDs."""
    normalized = str(value).strip().casefold()
    if not normalized:
        return set()
    tokens = {normalized}
    match = _FREESOUND_ID.search(normalized)
    if match:
        number = match.group(1)
        tokens.update({number, f"freesound:{number}"})
    elif normalized.isdecimal():
        # Some overlap exports keep the numeric Freesound ID without its namespace.
        tokens.add(f"freesound:{normalized}")
    return tokens


def _resolve_retained_audio_files(frame: pd.DataFrame, path_column: str, root: Path,
                                  manifest_path: Path) -> None:
    resolved: list[str] = []
    for value in frame[path_column]:
        candidate = _manifest_audio_path(value, root)
        if not candidate.is_file():
            raise CalibrationError(f"Audio file listed in {manifest_path} does not exist: {candidate}")
        resolved.append(str(candidate))
    frame[path_column] = resolved


def _recording_exclusion(args, queries: pd.DataFrame,
                         candidates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Remove references from overlap recordings and all queries targeting those clips."""
    path = getattr(args, "exclude_recordings", None)
    if path is None:
        result = {"enabled": False, "policy": "none", "excluded_candidate_count": 0,
                  "excluded_query_count": 0, "overlap_rows": 0, "unmatched_recording_ids": [],
                  "signature": _json_hash({"policy": "none"})}
        args._recording_exclusion = result
        return queries, candidates, result
    if not path.is_file():
        raise CalibrationError(f"Recording exclusion CSV not found: {path}")
    table = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype=str)
    table.columns = [str(column).strip().casefold() for column in table.columns]
    if table.columns.duplicated().any():
        raise CalibrationError("Recording exclusion CSV has duplicate columns")
    recording_columns = sorted(_EXCLUSION_RECORDING_COLUMNS & set(table.columns))
    reference_columns = sorted(_EXCLUSION_REFERENCE_COLUMNS & set(table.columns))
    if not recording_columns and not reference_columns:
        expected = sorted(_EXCLUSION_RECORDING_COLUMNS | _EXCLUSION_REFERENCE_COLUMNS)
        raise CalibrationError(
            "Recording exclusion CSV needs a Freesound/recording ID or explicit reference ID column "
            f"(recognized columns include: {', '.join(expected)})"
        )

    exclusion_recording_ids: set[str] = set()
    raw_recording_ids: set[str] = set()
    exclusion_reference_ids: set[str] = set()
    raw_reference_ids: set[str] = set()
    for row in table.to_dict(orient="records"):
        for column in recording_columns:
            value = str(row.get(column, "")).strip()
            if value:
                raw_recording_ids.add(value)
                exclusion_recording_ids.update(_id_tokens(value))
        for column in reference_columns:
            value = str(row.get(column, "")).strip()
            if value:
                raw_reference_ids.add(value)
                exclusion_reference_ids.add(value.casefold())

    candidate_recording_columns = [column for column in
        ("recording_group", "source_recording_id", "recording_id", "freesound_id")
        if column in candidates.columns]
    excluded_candidate_mask = []
    matched_recording_raw: set[str] = set()
    matched_reference_raw: set[str] = set()
    for row in candidates.to_dict(orient="records"):
        row_id_tokens: set[str] = set()
        for column in candidate_recording_columns:
            row_id_tokens.update(_id_tokens(row.get(column, "")))
        # Reference clip IDs match exactly; numeric clip IDs must not be treated
        # as Freesound upload IDs.
        clip_id = str(row.get("clip_id", ""))
        matched_recording = bool(row_id_tokens & exclusion_recording_ids)
        matched_reference = clip_id.casefold() in exclusion_reference_ids
        matched = matched_recording or matched_reference
        excluded_candidate_mask.append(matched)
        if matched_recording:
            for raw in raw_recording_ids:
                if _id_tokens(raw) & row_id_tokens:
                    matched_recording_raw.add(raw)
        if matched_reference:
            matched_reference_raw.update(
                raw for raw in raw_reference_ids if raw.casefold() == clip_id.casefold()
            )

    excluded_candidates = candidates.loc[excluded_candidate_mask].copy()
    excluded_clip_ids = set(map(str, excluded_candidates.clip_id))
    # Targets use candidate clip IDs in the manifest, so this removes every
    # query whose labeled reference was removed.
    excluded_query_mask = []
    for row in queries.to_dict(orient="records"):
        explicit = str(row.get("target_id", "")) in excluded_clip_ids
        excluded_query_mask.append(explicit)
    excluded_queries = queries.loc[excluded_query_mask].copy()
    filtered_queries = queries.loc[[not value for value in excluded_query_mask]].copy()
    filtered_candidates = candidates.loc[[not value for value in excluded_candidate_mask]].copy()

    unmatched = sorted((raw_recording_ids - matched_recording_raw) |
                       (raw_reference_ids - matched_reference_raw))
    canonical_recording_ids = sorted(exclusion_recording_ids)
    canonical_reference_ids = sorted(exclusion_reference_ids)
    details = {
        "enabled": True,
        "policy": "remove candidates whose Freesound recording group/ID or explicit reference ID matches the CSV; remove queries whose target_id names one of those candidates",
        "overlap_csv_sha256": _sha256(path),
        "signature": _json_hash({"policy": "freesound-and-explicit-reference-v1",
                                  "recording_ids": canonical_recording_ids,
                                  "reference_ids": canonical_reference_ids}),
        "canonical_recording_ids": canonical_recording_ids,
        "overlap_rows": int(len(table)),
        "recording_id_values": sorted(raw_recording_ids),
        "explicit_reference_ids": sorted(raw_reference_ids),
        "excluded_candidate_count": int(len(excluded_candidates)),
        "excluded_candidate_ids": sorted(excluded_clip_ids),
        "excluded_query_count": int(len(excluded_queries)),
        "excluded_query_ids": sorted(map(str, excluded_queries.query_id)),
        "unmatched_recording_ids": unmatched,
    }
    args._recording_exclusion = details
    return filtered_queries, filtered_candidates, details


def _check_manifest_integrity(queries: pd.DataFrame, candidates: pd.DataFrame) -> None:
    for frame, id_column, name in ((queries, "query_id", "query"), (candidates, "clip_id", "candidate")):
        if (frame[id_column] == "").any():
            raise CalibrationError(f"{name} IDs cannot be empty")
        if frame[id_column].duplicated().any():
            duplicates = frame.loc[frame[id_column].duplicated(), id_column].head(5).tolist()
            if name == "candidate":
                raise CalibrationError(f"Duplicate {name} IDs: {duplicates}")
        for col in ("split", "recording_group"):
            if (frame[col] == "").any():
                raise CalibrationError(f"{name} rows must have a non-empty {col}")
        split_counts = frame.groupby("recording_group").split.nunique()
        crossed = split_counts[split_counts > 1].index.tolist()
        if crossed:
            raise CalibrationError(f"{name} recording groups cross splits: {crossed[:5]}")

    if queries["hint_condition"].eq("").any():
        raise CalibrationError("Every query row must name its hint_condition")
    if queries.duplicated(["query_id", "hint_condition"]).any():
        raise CalibrationError("A query may have at most one row per hint_condition")
    stable_columns = ("target_id", "recording_group", "split", "imitation_path", "sound_category")
    for column in stable_columns:
        if (queries.groupby("query_id")[column].nunique() > 1).any():
            raise CalibrationError(f"A query's {column} must remain the same across hint conditions")

    group_splits: dict[str, set[str]] = {}
    for frame in (queries, candidates):
        for row in frame[["recording_group", "split"]].itertuples(index=False):
            group_splits.setdefault(row.recording_group, set()).add(row.split)
    crossed_groups = sorted(group for group, splits in group_splits.items() if len(splits) > 1)
    if crossed_groups:
        raise CalibrationError(f"Recording groups cross query/reference splits: {crossed_groups[:5]}")

def _row_signature(frame: pd.DataFrame, path_col: str, id_col: str, hash_cache: dict[str, str]) -> list[dict[str, Any]]:
    """Content-based manifest identity, portable across CPU and Modal mount paths."""
    rows: list[dict[str, Any]] = []
    for record in frame.to_dict(orient="records"):
        path = Path(record[path_col])
        item = {key: value for key, value in record.items() if key != path_col}
        item[id_col] = str(record[id_col])
        item["audio_sha256"] = _file_sha256(path, hash_cache)
        rows.append(item)
    return sorted(rows, key=lambda item: (str(item[id_col]), str(item.get("hint_condition", ""))))


def _clap_assets_hash(model_name: str) -> str | None:
    path = Path(model_name).expanduser()
    if not path.is_dir():
        return None
    assets = []
    for file_path in sorted(p for p in path.rglob("*") if p.is_file()):
        assets.append({"relative_path": file_path.relative_to(path).as_posix(), "sha256": _sha256(file_path)})
    return _json_hash(assets)


def _check_clap_reference(args) -> None:
    local_assets = Path(args.clap_model).expanduser()
    if not local_assets.is_dir():
        raise CalibrationError("--clap-model must point to a local CLAP snapshot directory")
    args.clap_model = str(local_assets.resolve())


def _training_inventory(args, hash_cache: dict[str, str]) -> dict[str, Any] | None:
    path = getattr(args, "training_inventory", None)
    if path is None:
        return None
    if not path.is_file():
        raise CalibrationError(f"Training inventory not found: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype=str)
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    group_columns = [name for name in ("recording_group", "source_recording_id", "recording_id")
                     if name in frame.columns]
    hash_columns = [name for name in ("sha256", "audio_sha256") if name in frame.columns]
    if "audio_path" not in frame.columns and not group_columns and not hash_columns:
        raise CalibrationError("Training inventory needs recording_group, sha256, or audio_path")
    groups = set()
    for column in group_columns:
        groups.update(value.strip() for value in frame[column] if value.strip())
    hashes = set()
    if hash_columns:
        for column in hash_columns:
            for value in frame[column]:
                digest = value.strip().lower().removeprefix("sha256:")
                if digest:
                    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                        raise CalibrationError(f"Invalid SHA-256 value in training inventory: {value!r}")
                    hashes.add(digest)
    if "audio_path" in frame.columns:
        for value in frame.audio_path:
            if not value.strip():
                continue
            audio_path = _manifest_audio_path(value.strip(), args.audio_root)
            if not audio_path.is_file():
                raise CalibrationError(f"Training inventory audio file not found: {audio_path}")
            hashes.add(_file_sha256(audio_path, hash_cache))
    result = {"recording_groups": sorted(groups), "audio_sha256": sorted(hashes)}
    if not groups and not hashes:
        raise CalibrationError("Training inventory contains no usable recording IDs, hashes, or audio paths")
    result["signature"] = _json_hash(result)
    return result


def _training_overlap_audit(args, queries: pd.DataFrame, candidates: pd.DataFrame) -> dict[str, Any]:
    inventory = getattr(args, "_training_inventory", None)
    if inventory is None:
        return {"status": "not_checked", "reason": "No --training-inventory supplied; training-data overlap is unknown."}
    training_groups, training_hashes = set(inventory["recording_groups"]), set(inventory["audio_sha256"])
    query_groups = set(map(str, queries.recording_group))
    candidate_groups = set(map(str, candidates.recording_group))
    query_hashes = { _file_sha256(Path(path), args._hash_cache) for path in queries.imitation_path }
    candidate_hashes = { _file_sha256(Path(path), args._hash_cache) for path in candidates.audio_path }
    query_group_overlap = sorted(query_groups & training_groups)
    candidate_group_overlap = sorted(candidate_groups & training_groups)
    query_hash_overlap = sorted(query_hashes & training_hashes)
    candidate_hash_overlap = sorted(candidate_hashes & training_hashes)
    found = any((query_group_overlap, candidate_group_overlap, query_hash_overlap, candidate_hash_overlap))
    return {
        "status": "overlap_detected" if found else "no_overlap_found",
        "inventory_sha256": inventory["signature"],
        "query_recording_group_overlap_count": len(query_group_overlap),
        "candidate_recording_group_overlap_count": len(candidate_group_overlap),
        "query_audio_hash_overlap_count": len(query_hash_overlap),
        "candidate_audio_hash_overlap_count": len(candidate_hash_overlap),
        "examples": {
            "query_recording_groups": query_group_overlap[:10],
            "candidate_recording_groups": candidate_group_overlap[:10],
            "query_audio_sha256": query_hash_overlap[:10],
            "candidate_audio_sha256": candidate_hash_overlap[:10],
        },
    }


def _resolve_audio_cache(path: Path, cache_root: Path, preprocessing_hash: str,
                         cfg: PipelineConfig, hash_cache: dict[str, str]) -> tuple[Path, Path, str]:
    source_hash = _file_sha256(path, hash_cache)
    base = cache_root / "prepared" / preprocessing_hash / source_hash
    mel_path, clean_path = base.with_suffix(".npy"), base.with_suffix(".wav")
    if not mel_path.is_file() or not clean_path.is_file():
        result = clean_file(path, cfg.audio)
        if result.status != "ok" or result.audio is None:
            raise CalibrationError(f"Audio rejected by pipeline cleaning ({result.reject_reason}): {path}")
        mel = log_mel(result.audio, cfg.audio.sample_rate, cfg.features)
        base.parent.mkdir(parents=True, exist_ok=True)
        np.save(mel_path, mel, allow_pickle=False)
        sf.write(clean_path, result.audio, cfg.audio.sample_rate, subtype="PCM_16")
    return mel_path, clean_path, source_hash


class _ManifestDataset:
    """Small adapter for the existing MobileNetV3 evaluation embedder."""

    def __init__(self, paths: dict[str, Path]):
        self.paths = paths

    def mel(self, clip_id: str) -> np.ndarray:
        return np.load(self.paths[clip_id], allow_pickle=False).astype(np.float32)


def _load_voice(checkpoint: Path, device: str) -> tuple[DualEncoder, T.TrainConfig]:
    import torch

    try:
        # Calibration checkpoints are state dictionaries and metadata, so safe loading is sufficient.
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        cfg_fields = set(T.TrainConfig.__dataclass_fields__)
        tcfg = T.TrainConfig(**{**{k: v for k, v in payload["train"].items() if k in cfg_fields}, "device": device})
        model = DualEncoder(**payload["hparams"])
        model.load_state_dict(payload["state"])
    except Exception as exc:
        raise CalibrationError(f"Could not safely load voice checkpoint {checkpoint}: {exc}") from exc
    model = model.to(tcfg.resolved_device()).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, tcfg


def _explicit_device(value: str) -> str:
    if value not in ("cpu", "cuda", "mps"):
        raise CalibrationError("Choose an explicit compute device: cpu, cuda, or mps (for Modal, run this same CLI in its GPU container)")
    import torch

    if value == "cuda" and not torch.cuda.is_available():
        raise CalibrationError("--device cuda was selected, but CUDA is unavailable")
    if value == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        raise CalibrationError("--device mps was selected, but MPS is unavailable")
    return value


def _tie_order(scores: np.ndarray, candidate_ids: list[str]) -> np.ndarray:
    ids = np.asarray(candidate_ids, dtype=str)
    return np.stack([np.lexsort((ids, -row)) for row in scores])


def _target_mrr(scores: np.ndarray, targets: np.ndarray, sorted_candidate_ids: list[str]) -> float:
    """Fast deterministic MRR for the alpha grid; candidate IDs are already ascending."""
    target_scores = scores[np.arange(len(targets)), targets]
    del sorted_candidate_ids
    columns = np.arange(scores.shape[1])
    outranks = (scores > target_scores[:, None]) | (
        (scores == target_scores[:, None]) & (columns[None, :] < targets[:, None])
    )
    return float(np.mean(1.0 / (1 + outranks.sum(axis=1))))


def _per_query_metrics(scores: np.ndarray, targets: np.ndarray, categories: list[str],
                       candidate_ids: list[str], top_k: int = 20) -> dict[str, np.ndarray]:
    n_q, n_c = scores.shape
    order = _tie_order(scores, candidate_ids)
    ranks = np.empty(n_q, dtype=np.float64)
    class_top20 = np.full(n_q, np.nan, dtype=np.float64)
    class_top1 = np.full(n_q, np.nan, dtype=np.float64)
    within = np.full(n_q, np.nan, dtype=np.float64)
    cats = np.asarray(categories, dtype=object)
    for i, target in enumerate(targets):
        ranks[i] = int(np.flatnonzero(order[i] == target)[0]) + 1
        target_category = cats[target]
        if target_category:
            shown = order[i, : min(top_k, n_c)]
            class_top20[i] = float(np.mean(cats[shown] == target_category))
            class_top1[i] = float(cats[order[i, 0]] == target_category)
            same_category = np.flatnonzero(cats == target_category)
            if len(same_category) >= 2:
                filtered = [j for j in order[i] if cats[j] == target_category]
                within[i] = 1.0 / (filtered.index(int(target)) + 1)
    return {
        "mrr": 1.0 / ranks,
        "recall@1": (ranks <= 1).astype(np.float64),
        "recall@5": (ranks <= 5).astype(np.float64),
        "recall@10": (ranks <= 10).astype(np.float64),
        "category_precision@20": class_top20,
        "top1_category_accuracy": class_top1,
        "within_category_mrr": within,
    }


def _aggregate(metrics: dict[str, np.ndarray]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, values in metrics.items():
        valid = np.isfinite(values)
        result[key] = float(values[valid].mean()) if valid.any() else None
        if key.startswith("category_") or key.startswith("top1_") or key.startswith("within_"):
            result[f"{key}_n"] = int(valid.sum())
    result["mrr_loss"] = 1.0 - result["mrr"] if result["mrr"] is not None else None
    return result


def _bootstrap_difference(a: np.ndarray, b: np.ndarray, groups: list[str], seed: int,
                          draws: int = 1000) -> dict[str, float] | None:
    valid = np.isfinite(a) & np.isfinite(b)
    if not valid.any():
        return None
    group_array = np.asarray(groups, dtype=str)
    names = np.unique(group_array[valid])
    if len(names) < 2:
        return None
    delta = a - b
    sums = np.array([delta[(group_array == name) & valid].sum() for name in names], dtype=np.float64)
    counts = np.array([((group_array == name) & valid).sum() for name in names], dtype=np.float64)
    rng = np.random.default_rng(seed)
    selections = rng.integers(0, len(names), size=(draws, len(names)))
    denominators = counts[selections].sum(axis=1)
    samples = sums[selections].sum(axis=1) / denominators
    return {"mean_difference": float(delta[valid].mean()), "ci95_low": float(np.quantile(samples, 0.025)),
            "ci95_high": float(np.quantile(samples, 0.975)), "recording_groups": int(len(names))}


def _metrics_for_alpha(voice: np.ndarray, text: np.ndarray, targets: np.ndarray, alpha: float) -> np.ndarray:
    return fuse(voice, text, alpha)


def _grid(beta: float) -> list[float]:
    if not math.isfinite(beta) or beta <= 0 or beta > 1:
        raise CalibrationError("beta must be in (0, 1]")
    steps = round(1 / beta)
    if not math.isclose(steps * beta, 1.0, rel_tol=0, abs_tol=1e-8):
        raise CalibrationError("beta must divide [0, 1] evenly, such as 0.1 or 0.01")
    digits = max(0, min(10, int(math.ceil(-math.log10(beta))) + 2))
    return [round(i * beta, digits) for i in range(steps + 1)]


def _data_for_split(queries: pd.DataFrame, candidates: pd.DataFrame, split: str,
                    hint_condition: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    qs = queries[(queries.split == split) & (queries.hint_condition == hint_condition)].copy()
    cs = candidates[candidates.split == split].copy().sort_values("clip_id").reset_index(drop=True)
    if qs.empty:
        raise CalibrationError(f"No query rows for split={split!r}, hint_condition={hint_condition!r}")
    if cs.empty:
        raise CalibrationError(f"No candidate references for split={split!r}")
    if qs.query_id.duplicated().any():
        raise CalibrationError("Selected hint condition has more than one row for a query_id")
    qs = qs.sort_values("query_id").reset_index(drop=True)
    if (qs.text_hint == "").any():
        raise CalibrationError("Selected query rows must contain non-empty text_hint values")
    lookup = cs.set_index("clip_id")
    missing = sorted(set(qs.target_id) - set(lookup.index))
    if missing:
        raise CalibrationError(f"Targets are absent from the same-split candidate pool: {missing[:5]}")
    for row in qs.itertuples():
        target_category = str(lookup.loc[row.target_id, "sound_category"])
        target_group = str(lookup.loc[row.target_id, "recording_group"])
        if row.recording_group != target_group:
            raise CalibrationError(
                f"Query {row.query_id} recording_group {row.recording_group!r} disagrees with target "
                f"{row.target_id} group {target_group!r}"
            )
        if row.sound_category and target_category and row.sound_category != target_category:
            raise CalibrationError(
                f"Query {row.query_id} category {row.sound_category!r} disagrees with target "
                f"{row.target_id} category {target_category!r}"
            )
    if len(cs) < 2:
        raise CalibrationError("Each split needs at least two candidate references")
    return qs, cs


def _prepare_split(qs: pd.DataFrame, cs: pd.DataFrame, cfg: PipelineConfig,
                   cache_root: Path, preproc_hash: str, hash_cache: dict[str, str]) -> tuple[_ManifestDataset, dict[str, Path], list[str], list[str]]:
    mel_paths: dict[str, Path] = {}
    clap_paths: dict[str, Path] = {}
    q_ids: list[str] = []
    excluded: list[str] = []
    for row in cs.itertuples():
        mel, clean, _ = _resolve_audio_cache(Path(row.audio_path), cache_root, preproc_hash, cfg, hash_cache)
        key = f"ref:{row.clip_id}"
        mel_paths[key], clap_paths[key] = mel, clean
    valid_queries: list[str] = []
    for row in qs.itertuples():
        key = f"query:{row.query_id}"
        try:
            mel, _, _ = _resolve_audio_cache(Path(row.imitation_path), cache_root, preproc_hash, cfg, hash_cache)
        except CalibrationError as exc:
            log.warning("Excluding query %s: %s", row.query_id, exc)
            excluded.append(row.query_id)
            continue
        mel_paths[key] = mel
        valid_queries.append(row.query_id)
    if not valid_queries:
        raise CalibrationError("No valid query audio remains after pipeline cleaning")
    return _ManifestDataset(mel_paths), clap_paths, valid_queries, excluded


def _score_split(args, cfg: PipelineConfig, qs: pd.DataFrame, cs: pd.DataFrame,
                 compatibility_hash: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    cache_root = args.output_dir / "cache"
    preproc = {"audio": asdict(cfg.audio), "features": asdict(cfg.features)}
    preproc_hash = _json_hash(preproc)
    all_paths = [Path(p) for p in cs.audio_path] + [Path(p) for p in qs.imitation_path]
    file_hashes = {str(path): _file_sha256(path, args._hash_cache) for path in all_paths}
    score_key = _json_hash({"compatibility": compatibility_hash, "split": args.split,
                            "hint_condition": args.hint_condition, "selected_audio": sorted(file_hashes.values())})
    cache_path = cache_root / "scores" / f"{score_key}.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as saved:
                metadata = json.loads(str(saved["metadata"].item()))
                arrays = {name: saved[name] for name in ("voice", "text", "targets", "query_ids", "groups")}
            meta = {"cache": str(cache_path), "excluded_query_ids": metadata["excluded_query_ids"],
                    "candidate_ids": metadata["candidate_ids"], "categories": metadata["categories"],
                    "score_generation_device": metadata["score_generation_device"], "cache_hit": True}
            if metadata.get("compatibility_hash") == compatibility_hash:
                _validate_score_arrays(arrays, meta, qs, cs)
                return arrays, meta
        except (OSError, ValueError, KeyError, json.JSONDecodeError, CalibrationError) as exc:
            log.warning("Ignoring invalid score cache %s: %s", cache_path, exc)

    dataset, cleaned_candidates, q_ids, excluded = _prepare_split(
        qs, cs, cfg, cache_root, preproc_hash, args._hash_cache
    )
    # Reorder and filter exactly once; both branches use this candidate list and query order.
    cs = cs.set_index("clip_id").loc[sorted(cs.clip_id)].reset_index()
    qs = qs.set_index("query_id").loc[q_ids].reset_index()
    model, tcfg = _load_voice(args.checkpoint, args.device)
    ref_ids = [f"ref:{cid}" for cid in cs.clip_id]
    query_ids = [f"query:{qid}" for qid in qs.query_id]
    with __import__("torch").no_grad():
        voice_q = T.embed(model, dataset, query_ids, "imitation", tcfg, bs=args.batch_size)
        voice_c = T.embed(model, dataset, ref_ids, "sfx", tcfg, bs=args.batch_size)
    voice_scores = (voice_q @ voice_c.T).astype(np.float32)

    try:
        clap = ClapScorer(args.clap_model, device=args.device, backend="hf", batch_size=args.batch_size)
        audio = clap.embed_audio(list(cleaned_candidates[f"ref:{cid}"] for cid in cs.clip_id))
        text_vectors = clap.embed_text(list(qs.text_hint))
    except Exception as exc:
        raise CalibrationError(f"Could not load or run the configured frozen CLAP model: {exc}") from exc
    text_scores = (text_vectors @ audio.T).astype(np.float32)
    index = {cid: i for i, cid in enumerate(cs.clip_id)}
    targets = np.asarray([index[t] for t in qs.target_id], dtype=np.int64)
    groups = np.asarray(list(qs.recording_group), dtype=str)
    q_ids_array = np.asarray(list(qs.query_id), dtype=str)
    candidate_ids = list(map(str, cs.clip_id))
    categories = [str(v) if v else "" for v in cs.sound_category]
    metadata = {"compatibility_hash": compatibility_hash, "excluded_query_ids": excluded,
                "candidate_ids": candidate_ids, "categories": categories,
                "score_generation_device": args.device}
    arrays = {"voice": voice_scores, "text": text_scores, "targets": targets,
              "query_ids": q_ids_array, "groups": groups}
    meta = {"cache": str(cache_path), "excluded_query_ids": excluded,
            "candidate_ids": candidate_ids, "categories": categories,
            "score_generation_device": args.device, "cache_hit": False}
    _validate_score_arrays(arrays, meta, qs, cs)
    np.savez_compressed(cache_path, voice=voice_scores, text=text_scores, targets=targets,
                        query_ids=q_ids_array, groups=groups, metadata=np.asarray(json.dumps(metadata)))
    return arrays, meta


def _compatibility(args, queries: pd.DataFrame, candidates: pd.DataFrame, cfg: PipelineConfig) -> dict[str, Any]:
    args._hash_cache = {}
    checkpoint_hash = _sha256(args.checkpoint)
    preproc = {"audio": asdict(cfg.audio), "features": asdict(cfg.features)}
    local_clap_hash = _clap_assets_hash(args.clap_model)
    model = {"implementation": CALIBRATION_VERSION, "checkpoint_sha256": checkpoint_hash,
             "clap_model": "local_snapshot" if local_clap_hash is not None else args.clap_model,
             "preprocessing": preproc,
             "clap_local_assets_sha256": local_clap_hash,
             "hint_condition": args.hint_condition,
             "recording_exclusion_signature": getattr(args, "_recording_exclusion", {}).get(
                 "signature", _json_hash({"policy": "none"}))}
    q_signature = _row_signature(queries, "imitation_path", "query_id", args._hash_cache)
    c_signature = _row_signature(candidates, "audio_path", "clip_id", args._hash_cache)
    audio_splits: dict[str, set[str]] = {}
    for row in q_signature + c_signature:
        audio_splits.setdefault(row["audio_sha256"], set()).add(str(row["split"]))
    crossed_audio = [digest for digest, splits in audio_splits.items() if len(splits) > 1]
    if crossed_audio:
        raise CalibrationError(f"Found {len(crossed_audio)} identical audio contents assigned across splits")
    candidate_hashes: dict[str, list[dict[str, Any]]] = {}
    for row in c_signature:
        candidate_hashes.setdefault(row["audio_sha256"], []).append(row)
    repeated = [rows for rows in candidate_hashes.values() if len(rows) > 1]
    if repeated:
        examples = [[row["clip_id"] for row in rows] for rows in repeated[:5]]
        raise CalibrationError(f"Candidate catalog repeats identical audio under multiple clip IDs: {examples}")
    query_audio_hashes = {row["audio_sha256"] for row in q_signature}
    candidate_audio_hashes = {row["audio_sha256"] for row in c_signature}
    query_candidate_overlap = query_audio_hashes & candidate_audio_hashes
    if query_candidate_overlap:
        raise CalibrationError(
            f"Found {len(query_candidate_overlap)} exact audio matches between vocal imitations and SFX references"
        )
    args._training_inventory = _training_inventory(args, args._hash_cache)
    data_hash = _json_hash({"queries": q_signature, "candidates": c_signature})
    payload = {**model, "data_hash": data_hash,
               "training_inventory_sha256": args._training_inventory["signature"] if args._training_inventory else None}
    return {**payload, "clap_model": args.clap_model, "compatibility_hash": _json_hash(payload)}


def _validate_score_arrays(arrays: dict[str, np.ndarray], meta: dict[str, Any],
                           queries: pd.DataFrame, candidates: pd.DataFrame) -> None:
    voice, text = np.asarray(arrays["voice"]), np.asarray(arrays["text"])
    targets, query_ids, groups = (np.asarray(arrays[k]) for k in ("targets", "query_ids", "groups"))
    candidate_ids, categories = meta["candidate_ids"], meta["categories"]
    if voice.ndim != 2 or text.shape != voice.shape:
        raise CalibrationError("Voice and text score matrices must be aligned 2D arrays")
    if not np.isfinite(voice).all() or not np.isfinite(text).all():
        raise CalibrationError("Score matrices contain NaN or infinite values")
    n_queries, n_candidates = voice.shape
    if targets.shape != (n_queries,) or query_ids.shape != (n_queries,) or groups.shape != (n_queries,):
        raise CalibrationError("Scores, targets, query IDs, and recording groups are not aligned")
    if not np.issubdtype(targets.dtype, np.integer):
        raise CalibrationError("Target indexes must be integers")
    if n_candidates != len(candidate_ids) or n_candidates != len(categories):
        raise CalibrationError("Score columns, candidate IDs, and category labels are not aligned")
    if len(set(map(str, candidate_ids))) != n_candidates:
        raise CalibrationError("Candidate IDs in score cache are not unique")
    if list(map(str, candidate_ids)) != sorted(map(str, candidate_ids)):
        raise CalibrationError("Candidate IDs must be in ascending clip-ID order for deterministic tie-breaking")
    if (targets < 0).any() or (targets >= n_candidates).any():
        raise CalibrationError("A score cache contains an out-of-range target index")
    if n_queries == 0 or n_candidates < 2:
        raise CalibrationError("Need at least one query and two candidates to calculate retrieval metrics")
    expected_candidates = list(map(str, candidates.sort_values("clip_id").clip_id))
    if list(map(str, candidate_ids)) != expected_candidates:
        raise CalibrationError("Cached candidate IDs do not match the current manifest")
    excluded = set(map(str, meta["excluded_query_ids"]))
    expected_queries = queries.sort_values("query_id")
    expected_queries = expected_queries[~expected_queries.query_id.astype(str).isin(excluded)]
    if list(map(str, query_ids)) != list(map(str, expected_queries.query_id)):
        raise CalibrationError("Cached query IDs do not match the selected manifest rows")
    if list(map(str, groups)) != list(map(str, expected_queries.recording_group)):
        raise CalibrationError("Cached recording groups do not match the query manifest")
    target_index = {clip_id: i for i, clip_id in enumerate(expected_candidates)}
    expected_targets = np.asarray([target_index[str(t)] for t in expected_queries.target_id], dtype=np.int64)
    if not np.array_equal(targets, expected_targets):
        raise CalibrationError("Cached target indexes do not match the query targets")


def _compare_methods(arrays: dict[str, np.ndarray], candidate_ids: list[str], categories: list[str],
                     alphas: dict[str, float], bootstrap_seed: int, bootstrap_draws: int = 1000) -> dict[str, Any]:
    targets, voice, text = arrays["targets"], arrays["voice"], arrays["text"]
    groups = list(map(str, arrays["groups"]))
    per_alpha: dict[float, dict[str, np.ndarray]] = {}
    for alpha in set(alphas.values()):
        per_alpha[alpha] = _per_query_metrics(fuse(voice, text, alpha), targets, categories, candidate_ids)
    methods = {name: _aggregate(per_alpha[alpha]) for name, alpha in alphas.items()}
    comparisons = {}
    for other in ("voice_only", "text_only", "equal_weight"):
        if other not in alphas or "selected" not in alphas:
            continue
        comparisons[f"selected_minus_{other}"] = {
            metric: _bootstrap_difference(per_alpha[alphas["selected"]][metric], per_alpha[alphas[other]][metric],
                                          groups, bootstrap_seed + ix, bootstrap_draws)
            for ix, metric in enumerate(("mrr", "category_precision@20", "within_category_mrr"))
        }
    return {"methods": methods, "paired_group_bootstrap_95ci": comparisons,
            "uncertainty": {"method": "paired recording-group bootstrap", "seed": bootstrap_seed,
                            "resamples": bootstrap_draws}}


def _validation_report(args, arrays: dict[str, np.ndarray], meta: dict[str, Any],
                       compatibility: dict[str, Any]) -> dict[str, Any]:
    candidate_ids = meta["candidate_ids"]
    categories = meta["categories"]
    target, voice, text = arrays["targets"], arrays["voice"], arrays["text"]
    curve: list[dict[str, float]] = []
    voice_z, text_z = znorm(voice), znorm(text)
    for alpha in _grid(args.beta):
        scores = alpha * voice_z + (1 - alpha) * text_z
        mrr = _target_mrr(scores, target, candidate_ids)
        curve.append({"alpha": alpha, "mrr": mrr, "mrr_loss": 1.0 - mrr})
    # Deterministic tie-breaker from the plan: more voice weight wins tied MRR.
    selected = max(curve, key=lambda item: (item["mrr"], item["alpha"]))
    interior = [item for item in curve if 0.0 < item["alpha"] < 1.0]
    best_interior = max(interior, key=lambda item: (item["mrr"], item["alpha"])) if interior else None
    alphas = {"selected": selected["alpha"], "text_only": 0.0, "equal_weight": 0.5, "voice_only": 1.0}
    if best_interior is not None:
        alphas["best_interior"] = best_interior["alpha"]
    diagnostics = _compare_methods(arrays, candidate_ids, categories, alphas, args.seed)
    return {
        "phase": "validation", "selected_alpha": selected["alpha"], "selected_text_weight": 1 - selected["alpha"],
        "beta": args.beta, "best_interior_alpha": best_interior["alpha"] if best_interior else None,
        "validation_curve": curve, "diagnostics": diagnostics["methods"],
        "paired_group_bootstrap_95ci": diagnostics["paired_group_bootstrap_95ci"],
        "uncertainty": diagnostics["uncertainty"],
        "n_queries_scored": int(len(target)), "n_candidates": int(len(candidate_ids)),
        "category_diagnostic_coverage": {
            "target_category_known": int(sum(bool(categories[t]) for t in target)),
            "missing_candidate_category_labels": int(sum(not bool(category) for category in categories)),
        },
        "cache": meta["cache"], "excluded_query_ids": meta["excluded_query_ids"],
        "compatibility": compatibility,
    }


def _validate_phase(args) -> dict[str, Any]:
    _explicit_device(args.device)
    _check_clap_reference(args)
    cfg = load_config(args.preprocessing_config)
    defer_audio_check = getattr(args, "exclude_recordings", None) is not None
    queries = _read_manifest(args.query_manifest, QUERY_COLUMNS, args.audio_root,
                              check_audio_files=not defer_audio_check)
    candidates = _read_manifest(args.candidate_manifest, CANDIDATE_COLUMNS, args.audio_root,
                                 check_audio_files=not defer_audio_check)
    queries, candidates, recording_exclusion = _recording_exclusion(args, queries, candidates)
    _resolve_retained_audio_files(queries, "imitation_path", args.audio_root, args.query_manifest)
    _resolve_retained_audio_files(candidates, "audio_path", args.audio_root, args.candidate_manifest)
    _check_manifest_integrity(queries, candidates)
    compatibility = _compatibility(args, queries, candidates, cfg)
    qs, cs = _data_for_split(queries, candidates, args.validation_split, args.hint_condition)
    overlap_audit = _training_overlap_audit(args, qs, cs)
    args.split = args.validation_split
    arrays, meta = _score_split(args, cfg, qs, cs, compatibility["compatibility_hash"])
    report = _validation_report(args, arrays, meta, compatibility)
    report.update({"dataset": args.dataset, "validation_split": args.validation_split,
                   "hint_condition": args.hint_condition, "device": args.device,
                   "score_generation_device": meta["score_generation_device"],
                   "score_cache_hit": meta["cache_hit"], "training_overlap_audit": overlap_audit,
                   "recording_exclusion": recording_exclusion})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _evaluate_phase(args) -> dict[str, Any]:
    _explicit_device(args.device)
    _check_clap_reference(args)
    try:
        validation = json.loads(args.validation_report.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibrationError(f"Could not read validation report: {exc}") from exc
    if validation.get("phase") != "validation":
        raise CalibrationError("--validation-report must be a validation phase report")
    if args.evaluation_split == validation.get("validation_split"):
        raise CalibrationError("The held-out evaluation split must differ from the validation split")
    if args.report.resolve() == args.validation_report.resolve():
        raise CalibrationError("Evaluation report path cannot overwrite the validation report")
    if not math.isfinite(args.alpha) or not 0.0 <= args.alpha <= 1.0:
        raise CalibrationError("--alpha must be between 0 and 1")
    if not math.isclose(args.alpha, float(validation["selected_alpha"]), abs_tol=1e-12):
        raise CalibrationError("--alpha must equal the selected_alpha recorded in the validation report")
    cfg = load_config(args.preprocessing_config)
    defer_audio_check = getattr(args, "exclude_recordings", None) is not None
    queries = _read_manifest(args.query_manifest, QUERY_COLUMNS, args.audio_root,
                              check_audio_files=not defer_audio_check)
    candidates = _read_manifest(args.candidate_manifest, CANDIDATE_COLUMNS, args.audio_root,
                                 check_audio_files=not defer_audio_check)
    queries, candidates, recording_exclusion = _recording_exclusion(args, queries, candidates)
    _resolve_retained_audio_files(queries, "imitation_path", args.audio_root, args.query_manifest)
    _resolve_retained_audio_files(candidates, "audio_path", args.audio_root, args.candidate_manifest)
    _check_manifest_integrity(queries, candidates)
    compatibility = _compatibility(args, queries, candidates, cfg)
    if compatibility["compatibility_hash"] != validation.get("compatibility", {}).get("compatibility_hash"):
        raise CalibrationError("Inputs, model, CLAP, hint condition, or preprocessing settings differ from validation")
    qs, cs = _data_for_split(queries, candidates, args.evaluation_split, args.hint_condition)
    overlap_audit = _training_overlap_audit(args, qs, cs)
    args.split = args.evaluation_split
    arrays, meta = _score_split(args, cfg, qs, cs, compatibility["compatibility_hash"])
    candidate_ids, categories = meta["candidate_ids"], meta["categories"]
    diagnostics = _compare_methods(
        arrays, candidate_ids, categories,
        {"selected": args.alpha, "text_only": 0.0, "equal_weight": 0.5, "voice_only": 1.0},
        args.seed,
    )
    report = {
        "phase": "evaluation", "selected_alpha": args.alpha, "selected_text_weight": 1 - args.alpha,
        "evaluation_split": args.evaluation_split, "hint_condition": args.hint_condition,
        "dataset": args.dataset, "device": args.device,
        "score_generation_device": meta["score_generation_device"], "score_cache_hit": meta["cache_hit"],
        "training_overlap_audit": overlap_audit,
        "recording_exclusion": recording_exclusion,
        "n_queries_scored": int(len(arrays["targets"])), "n_candidates": len(candidate_ids),
        "selected": diagnostics["methods"]["selected"],
        "baselines": {key: diagnostics["methods"][key] for key in ("text_only", "equal_weight", "voice_only")},
        "paired_group_bootstrap_95ci": diagnostics["paired_group_bootstrap_95ci"],
        "uncertainty": diagnostics["uncertainty"],
        "category_diagnostic_coverage": {
            "target_category_known": int(sum(bool(categories[t]) for t in arrays["targets"])),
            "missing_candidate_category_labels": int(sum(not bool(category) for category in categories)),
        },
        "cache": meta["cache"], "excluded_query_ids": meta["excluded_query_ids"],
        "compatibility": compatibility,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--query-manifest", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="trusted VocaLocate voice checkpoint")
    parser.add_argument("--clap-model", required=True, help="path to a local CLAP snapshot directory")
    parser.add_argument("--preprocessing-config", type=Path, help="pipeline TOML with audio and feature settings")
    parser.add_argument("--training-inventory", type=Path,
                        help="optional CSV of training recording IDs, SHA-256 values, and/or audio paths")
    parser.add_argument("--exclude-recordings", type=Path,
                        help="optional overlap CSV; remove matching Freesound recording groups/references and their target queries before either phase")
    parser.add_argument("--hint-condition", required=True, help="query-manifest condition to score")
    parser.add_argument("--dataset", required=True, help="dataset label included in the run report")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, help="report JSON path; defaults under --output-dir")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), required=True,
                        help="choose explicitly; run in the corresponding local or Modal environment")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=490)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="calibration_phase", required=True)
    val = sub.add_parser("validate", help="cache scores and choose alpha on validation only")
    _common_arguments(val)
    val.add_argument("--validation-split", default="val")
    val.add_argument("--beta", type=float, default=0.01, help="alpha grid step (default: 0.01; set 0.1 for a coarser sweep)")
    eva = sub.add_parser("evaluate", help="evaluate a validation-selected alpha once on a held-out split")
    _common_arguments(eva)
    eva.add_argument("--validation-report", type=Path, required=True)
    eva.add_argument("--evaluation-split", default="test")
    eva.add_argument("--alpha", type=float, required=True, help="must match selected_alpha in validation report")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return execute(args)


def execute(args) -> int:
    """Run the selected calibration phase."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.batch_size <= 0:
            raise CalibrationError("--batch-size must be positive")
        default_name = "validation.json" if args.calibration_phase == "validate" else "evaluation.json"
        if args.report is None:
            args.report = args.output_dir / default_name
        args.checkpoint = args.checkpoint.expanduser().resolve()
        if not args.checkpoint.is_file():
            raise CalibrationError(f"Voice checkpoint not found: {args.checkpoint}")
        args.audio_root = args.audio_root.expanduser().resolve()
        args.output_dir = args.output_dir.expanduser().resolve()
        args.report = args.report.expanduser().resolve()
        args.query_manifest = args.query_manifest.expanduser().resolve()
        args.candidate_manifest = args.candidate_manifest.expanduser().resolve()
        if args.preprocessing_config:
            args.preprocessing_config = args.preprocessing_config.expanduser().resolve()
        if args.training_inventory:
            args.training_inventory = args.training_inventory.expanduser().resolve()
        if args.exclude_recordings:
            args.exclude_recordings = args.exclude_recordings.expanduser().resolve()
        if args.calibration_phase == "evaluate":
            args.validation_report = args.validation_report.expanduser().resolve()
        report = run(args)
    except (CalibrationError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"report": str(args.report), "phase": report["phase"],
                      "selected_alpha": report["selected_alpha"], "n_queries": report["n_queries_scored"]}, indent=2))
    return 0


def run(args) -> dict[str, Any]:
    """Run one explicitly selected phase and write its report."""
    phase = getattr(args, "calibration_phase", getattr(args, "phase", None))
    if phase == "validate":
        return _validate_phase(args)
    if phase == "evaluate":
        return _evaluate_phase(args)
    raise CalibrationError(f"Unknown calibration phase: {phase!r}")


if __name__ == "__main__":
    raise SystemExit(main())
