"""Export QVIM DEV/EVAL as query and reference manifests for fusion_calibration (#76).

QVIM DEV becomes the validation split ("val") and QVIM EVAL the held-out split ("test"), so
calibrate_fusion chooses α on DEV and reports it once on EVAL. Every imitation gets one row per
hint condition. The hints come from scripts/build_qvim_hints.py (hints.csv), and #74's annotation
columns come from the MOSS run (moss_acoustic.json).

    python scripts/qvim_calibration_manifests.py --lake $LAKE --audio-root $AUDIO_ROOT \
        --hints results/fusion_calibration_qvim/hints.csv \
        --moss results/fusion_calibration_qvim/moss_acoustic.json \
        --out results/fusion_calibration_qvim

$AUDIO_ROOT is the folder the lake's relative audio paths start from (the parent of the lake
folder in our setup). Audio paths in the manifests are written relative to it with forward slashes,
so the same CSVs work on Windows, Linux and Modal.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path, PureWindowsPath

SPLITS = {"qvim_dev": "val", "qvim_eval": "test"}
CONDITIONS = ("class", "class_filename", "acoustic", "literal_acoustic", "combined")
QUERY_COLUMNS = ("query_id", "imitation_path", "target_id", "recording_group", "split", "hint_condition",
                 "text_hint", "sound_category", "acoustic_keywords", "additional_literal_descriptors")
CANDIDATE_COLUMNS = ("clip_id", "audio_path", "split", "sound_category", "recording_group")


def relative(path: str, root: Path) -> str:
    """Lake paths may be absolute or relative to the audio root; write them relative, '/'-separated."""
    p = Path(path)
    if p.is_absolute():
        p = p.relative_to(root)
    out = PureWindowsPath(str(p)).as_posix()
    if not (root / out).is_file():
        raise FileNotFoundError(root / out)
    return out


def main(argv: list[str] | None = None) -> dict:
    from vocalocate_pipeline.config import PipelineConfig
    from vocalocate_demo.data import load_dataset

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lake", required=True)
    ap.add_argument("--audio-root", required=True)
    ap.add_argument("--hints", required=True, help="hints.csv from scripts/build_qvim_hints.py")
    ap.add_argument("--moss", required=True, help="moss_acoustic.json from moss_modal.py")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    root = Path(args.audio_root).resolve()
    with open(args.hints, encoding="utf-8", newline="") as f:
        hints = {row["group_key"]: row for row in csv.DictReader(f)}
    moss = json.loads(Path(args.moss).read_text(encoding="utf-8"))["sounds"]
    cfg = PipelineConfig(lake_root=Path(args.lake))

    queries, candidates, skipped = [], [], {c: 0 for c in CONDITIONS}
    for bench, split in SPLITS.items():
        ds = load_dataset(cfg, [bench])
        pairs, cands = ds.split_pairs("test"), ds.split_candidates("test")
        by_clip = {}
        for c in cands.itertuples():
            by_clip[c.clip_id] = c
            candidates.append({"clip_id": c.clip_id, "audio_path": relative(c.clean_path, root), "split": split,
                               "sound_category": c.category, "recording_group": c.group_key})
        for p in pairs.itertuples():
            ref = by_clip.get(p.reference_clip_id)
            if ref is None:
                continue
            h = hints[ref.group_key]
            m = moss.get(ref.group_key, {})
            tags = m.get("tags", []) if m.get("status") == "success" else []
            literal = h["class_filename"].split()
            extra = " ".join(w for w in literal if w not in h["class"].split())
            for cond in CONDITIONS:
                text = (h.get(cond) or "").strip()
                if not text:
                    skipped[cond] += 1
                    continue
                queries.append({"query_id": f"{bench}:{p.imitation_clip_id}",
                                "imitation_path": relative(p.imitation_path, root),
                                "target_id": ref.clip_id, "recording_group": ref.group_key, "split": split,
                                "hint_condition": cond, "text_hint": text, "sound_category": ref.category,
                                "acoustic_keywords": ", ".join(tags), "additional_literal_descriptors": extra})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows, cols in (("queries.csv", queries, QUERY_COLUMNS), ("references.csv", candidates, CANDIDATE_COLUMNS)):
        with open(out / name, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    summary = {"query_rows": len(queries), "references": len(candidates),
               "imitations": len({q["query_id"] for q in queries}), "skipped_missing_hint": skipped}
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    main()
