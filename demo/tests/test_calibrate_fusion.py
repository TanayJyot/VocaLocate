"""Exercise the calibration command without downloading model weights."""

import csv
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from vocalocate_demo.fusion_calibration import calibrate_fusion as calibration

main = calibration.main


def _write_manifest(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def test_calibrate_fusion_separates_phases_and_reuses_scores(tmp_path, monkeypatch, capsys):
    references, queries = [], []
    sample_times = np.arange(4_800) / 32_000
    for split_number, split in enumerate(("val", "test")):
        for i, category in enumerate(("door", "door", "footstep")):
            clip_id = f"{split}-{i}"
            group = f"group-{clip_id}"
            audio_path = f"ref-{clip_id}.wav"
            imitation_path = f"query-{clip_id}.wav"
            frequency = 220 + 40 * i + 300 * split_number
            sf.write(tmp_path / audio_path, 0.2 * np.sin(2 * np.pi * frequency * sample_times), 32_000)
            sf.write(tmp_path / imitation_path, 0.3 * np.sin(2 * np.pi * (frequency + 3) * sample_times), 32_000)
            references.append({
                "clip_id": clip_id, "audio_path": audio_path, "split": split,
                "sound_category": category, "recording_group": group,
            })
            queries.append({
                "query_id": clip_id, "imitation_path": imitation_path, "target_id": clip_id,
                "recording_group": group, "split": split, "hint_condition": "combined",
                "text_hint": category, "sound_category": category, "acoustic_keywords": "",
                "additional_literal_descriptors": "",
            })

    query_csv = tmp_path / "queries.csv"
    reference_csv = tmp_path / "references.csv"
    _write_manifest(query_csv, calibration.QUERY_COLUMNS, queries)
    _write_manifest(reference_csv, calibration.CANDIDATE_COLUMNS, references)
    checkpoint = tmp_path / "fixture.pt"
    checkpoint.write_bytes(b"fixture placeholder")
    output = tmp_path / "output"
    validation_path = output / "validation.json"
    scored_splits = []

    def embed_voice(_model, dataset, ids, tower, _config, **_kwargs):
        assert all(dataset.mel(clip_id).shape[0] == 128 for clip_id in ids)
        if tower == "imitation":
            scored_splits.append(ids[0].split(":")[-1].split("-")[0])
        return np.eye(3, dtype=np.float32)

    class FakeClap:
        def __init__(self, *_args, **_kwargs):
            pass

        def embed_audio(self, paths):
            assert len(paths) == 3
            assert all(Path(path).is_file() for path in paths)
            return np.eye(3, dtype=np.float32)

        def embed_text(self, hints):
            assert hints == ["door", "door", "footstep"]
            return np.zeros((3, 3), dtype=np.float32)

    monkeypatch.setattr(calibration, "_load_voice", lambda *_args: (None, None))
    monkeypatch.setattr(calibration.T, "embed", embed_voice)
    monkeypatch.setattr(calibration, "ClapScorer", FakeClap)
    snapshot = tmp_path / "clap-snapshot"
    snapshot.mkdir()
    common = [
        "--query-manifest", str(query_csv), "--candidate-manifest", str(reference_csv),
        "--audio-root", str(tmp_path), "--checkpoint", str(checkpoint),
        "--hint-condition", "combined", "--dataset", "synthetic",
        "--device", "cpu", "--output-dir", str(output),
        "--clap-model", str(snapshot),
    ]
    validate = ["validate", *common]
    evaluate = [
        "evaluate", *common,
        "--alpha", "1", "--validation-report", str(validation_path),
    ]

    assert main(validate) == 0
    report = json.loads(validation_path.read_text(encoding="utf-8"))
    assert report["selected_alpha"] == 1.0
    assert len(report["validation_curve"]) == 101
    assert report["training_overlap_audit"]["status"] == "not_checked"
    assert scored_splits == ["val"]

    assert main([*evaluate, "--evaluation-split", "val"]) == 2
    assert "must differ from the validation split" in capsys.readouterr().err
    assert main([*evaluate, "--alpha", "0.5"]) == 2
    assert "must equal the selected_alpha" in capsys.readouterr().err
    assert main(evaluate) == 0
    assert scored_splits == ["val", "test"]

    coarse_path = output / "validation-coarse.json"
    assert main([*validate, "--beta", "0.1", "--report", str(coarse_path)]) == 0
    coarse = json.loads(coarse_path.read_text(encoding="utf-8"))
    assert len(coarse["validation_curve"]) == 11
    assert coarse["score_cache_hit"]
    assert scored_splits == ["val", "test"]

    cache = Path(report["cache"])
    with np.load(cache) as z:
        arrays = dict(z)
    metadata = json.loads(arrays["metadata"].item())
    arrays["metadata"] = np.array(json.dumps(dict(metadata, compatibility_hash="stale")))
    np.savez_compressed(cache, **arrays)
    assert main(validate) == 0
    assert scored_splits[-1] == "val"
    cache.write_bytes(b"corrupt")
    assert main(validate) == 0
    assert not json.loads(validation_path.read_text())["score_cache_hit"]
    assert len(scored_splits) == 4

    assert main([*evaluate, "--report", str(validation_path)]) == 2
    assert "cannot overwrite" in capsys.readouterr().err
    assert main([*evaluate, "--alpha", "nan"]) == 2
    assert "must be between" in capsys.readouterr().err
    bad_report = output / "bad.json"
    assert main([*evaluate, "--validation-report", str(bad_report)]) == 2
    assert "Could not read" in capsys.readouterr().err
    bad_report.write_text("{}")
    assert main([*evaluate, "--validation-report", str(bad_report)]) == 2
    assert "must be a validation phase report" in capsys.readouterr().err
    other_snapshot = tmp_path / "other-clap"
    other_snapshot.mkdir()
    (other_snapshot / "config.json").write_text("{}")
    assert main([*evaluate, "--clap-model", str(other_snapshot)]) == 2
    assert "differ from validation" in capsys.readouterr().err
    assert main([*validate, "--batch-size", "0"]) == 2
    assert "must be positive" in capsys.readouterr().err
    assert main([*validate, "--checkpoint", str(tmp_path / "missing.pt")]) == 2
    assert "checkpoint not found" in capsys.readouterr().err

    inventory = tmp_path / "training.csv"
    known_ref = references[0]
    known_sha256 = sha256((tmp_path / known_ref["audio_path"]).read_bytes()).hexdigest()
    _write_manifest(inventory, ("source_recording_id", "sha256"), [
        {"source_recording_id": known_ref["recording_group"], "sha256": known_sha256},
    ])
    audited_path = output / "validation-audited.json"
    assert main([*validate, "--training-inventory", str(inventory), "--report", str(audited_path)]) == 0
    audited = json.loads(audited_path.read_text(encoding="utf-8"))
    overlap = audited["training_overlap_audit"]
    assert overlap["status"] == "overlap_detected"
    assert overlap["candidate_audio_hash_overlap_count"] == 1
    assert overlap["candidate_recording_group_overlap_count"] == 1
    assert scored_splits == ["val", "test", "val", "val", "val"]

    (tmp_path / references[-1]["audio_path"]).write_bytes(
        (tmp_path / references[0]["audio_path"]).read_bytes()
    )
    assert main(validate) == 2
    assert "identical audio contents assigned across splits" in capsys.readouterr().err
    assert scored_splits == ["val", "test", "val", "val", "val"]


def test_ranking_distinguishes_category_precision_and_exact_target_rank():
    scores = np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
    targets = np.array([0, 2])
    metrics = calibration._per_query_metrics(scores, targets, ["door", "door", "footstep"], ["a", "b", "c"])
    np.testing.assert_allclose(metrics["mrr"], [1 / 3, 1 / 3])
    np.testing.assert_allclose(metrics["category_precision@20"], [2 / 3, 1 / 3])
    np.testing.assert_allclose(metrics["top1_category_accuracy"], [0, 0])
    np.testing.assert_allclose(metrics["within_category_mrr"], [1 / 2, np.nan])
    assert calibration._target_mrr(scores, targets, ["a", "b", "c"]) == metrics["mrr"].mean()


def test_exclude_recordings_filters_references_and_target_queries_before_scoring(tmp_path, monkeypatch):
    references, queries = [], []
    sample_times = np.arange(4_800) / 32_000
    paths_to_remove = []
    for split_number, split in enumerate(("val", "test")):
        for i, category in enumerate(("door", "door", "footstep")):
            clip_id = f"{split}-{i}"
            group = f"group-{clip_id}"
            if i == 0 and split == "val":
                group = "vis:freesound:101"
            audio_path = f"ref-{clip_id}.wav"
            imitation_path = f"query-{clip_id}.wav"
            frequency = 220 + 40 * i + 300 * split_number
            sf.write(tmp_path / audio_path, 0.2 * np.sin(2 * np.pi * frequency * sample_times), 32_000)
            sf.write(tmp_path / imitation_path, 0.3 * np.sin(2 * np.pi * (frequency + 3) * sample_times), 32_000)
            references.append({
                "clip_id": clip_id, "audio_path": audio_path, "split": split,
                "sound_category": category, "recording_group": group,
            })
            queries.append({
                "query_id": clip_id, "imitation_path": imitation_path, "target_id": clip_id,
                "recording_group": group, "split": split, "hint_condition": "combined",
                "text_hint": category, "sound_category": category, "acoustic_keywords": "",
                "additional_literal_descriptors": "",
            })
            if i == 0:
                paths_to_remove.extend((tmp_path / audio_path, tmp_path / imitation_path))

    query_csv = tmp_path / "queries.csv"
    reference_csv = tmp_path / "references.csv"
    exclusion_csv = tmp_path / "overlaps.csv"
    _write_manifest(query_csv, calibration.QUERY_COLUMNS, queries)
    _write_manifest(reference_csv, calibration.CANDIDATE_COLUMNS, references)
    _write_manifest(exclusion_csv, ("recording_id", "clip_id"), [
        {"recording_id": "101", "clip_id": ""},
        {"recording_id": "", "clip_id": "test-0"},
    ])
    # Excluded assets are intentionally absent: the filter must run before path checks.
    for path in paths_to_remove:
        path.unlink()
    checkpoint = tmp_path / "fixture.pt"
    checkpoint.write_bytes(b"fixture placeholder")
    output = tmp_path / "output"
    validation_path = output / "validation.json"
    embedded_queries = []

    def embed_voice(_model, dataset, ids, tower, _config, **_kwargs):
        if tower == "imitation":
            embedded_queries.append(tuple(ids))
        return np.eye(len(ids), dtype=np.float32)

    class FakeClap:
        def __init__(self, *_args, **_kwargs):
            pass

        def embed_audio(self, paths):
            assert len(paths) == 2
            assert all(Path(path).is_file() for path in paths)
            return np.eye(len(paths), dtype=np.float32)

        def embed_text(self, hints):
            assert hints == ["door", "footstep"]
            return np.zeros((len(hints), len(hints)), dtype=np.float32)

    monkeypatch.setattr(calibration, "_load_voice", lambda *_args: (None, None))
    monkeypatch.setattr(calibration.T, "embed", embed_voice)
    monkeypatch.setattr(calibration, "ClapScorer", FakeClap)
    snapshot = tmp_path / "clap-snapshot"
    snapshot.mkdir()
    common = [
        "--query-manifest", str(query_csv), "--candidate-manifest", str(reference_csv),
        "--audio-root", str(tmp_path), "--checkpoint", str(checkpoint),
        "--hint-condition", "combined", "--dataset", "synthetic",
        "--device", "cpu", "--output-dir", str(output),
        "--clap-model", str(snapshot), "--exclude-recordings", str(exclusion_csv),
    ]
    assert main(["validate", *common]) == 0
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    exclusion = validation["recording_exclusion"]
    assert exclusion["excluded_candidate_ids"] == ["test-0", "val-0"]
    assert exclusion["excluded_query_ids"] == ["test-0", "val-0"]
    assert exclusion["unmatched_recording_ids"] == []
    assert embedded_queries == [("query:val-1", "query:val-2")]

    evaluation_path = output / "evaluation.json"
    assert main([
        "evaluate", *common,
        "--alpha", str(validation["selected_alpha"]), "--validation-report", str(validation_path),
    ]) == 0
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    assert evaluation["recording_exclusion"]["signature"] == exclusion["signature"]
    assert evaluation["compatibility"]["compatibility_hash"] == validation["compatibility"]["compatibility_hash"]
    assert embedded_queries[-1] == ("query:test-1", "query:test-2")



@pytest.mark.parametrize(("beta", "message"), [(0, "must be in"), (float("nan"), "must be in"), (.3, "divide")])
def test_invalid_grid(beta, message):
    with pytest.raises(calibration.CalibrationError, match=message):
        calibration._grid(beta)


def test_manifest_paths_and_headers(tmp_path):
    path = tmp_path / "manifest.csv"
    required = ("audio_path", "sound_category")
    with pytest.raises(calibration.CalibrationError, match="Manifest not found"):
        calibration._read_manifest(path, required, tmp_path)
    for contents, message in [
        ("audio_path,category,sound_category\na.wav,a,b\n", "duplicate columns"),
        ("audio_path\na.wav\n", "missing required columns"),
        ("audio_path,category\n", "no rows"),
        ("audio_path,category\nmissing.wav,a\n", "does not exist"),
    ]:
        path.write_text(contents)
        with pytest.raises(calibration.CalibrationError, match=message):
            calibration._read_manifest(path, required, tmp_path)
    with pytest.raises(calibration.CalibrationError, match="cannot be empty"):
        calibration._manifest_audio_path("", tmp_path)
    if not Path("C:/audio.wav").is_absolute():
        with pytest.raises(calibration.CalibrationError, match="not absolute"):
            calibration._manifest_audio_path("C:/audio.wav", tmp_path)
    audio = tmp_path / "clip.wav"
    with pytest.raises(calibration.CalibrationError, match="does not exist"):
        calibration._resolve_retained_audio_files(pd.DataFrame({"audio_path": [str(audio)]}),
                                                 "audio_path", tmp_path, path)
    audio.write_bytes(b"clip")
    assert calibration._file_sha256(audio) == sha256(b"clip").hexdigest()
    path.write_text("audio_path,category\nclip.wav, door \n")
    frame = calibration._read_manifest(path, required, tmp_path)
    assert frame.iloc[0].to_dict() == {"audio_path": str(audio.resolve()), "sound_category": "door"}


def _manifest_frames():
    candidates = pd.DataFrame({
        "clip_id": ["a", "b"], "audio_path": ["a.wav", "b.wav"], "split": ["val", "val"],
        "sound_category": ["door", "door"], "recording_group": ["g1", "g2"],
    })
    queries = pd.DataFrame({
        "query_id": ["q"], "imitation_path": ["q.wav"], "target_id": ["a"], "split": ["val"],
        "sound_category": ["door"], "recording_group": ["g1"], "hint_condition": ["combined"],
        "text_hint": ["door"],
    })
    return queries, candidates


@pytest.mark.parametrize(("case", "message"), [
    ("empty_id", "IDs cannot be empty"), ("duplicate_candidate", "Duplicate candidate IDs"),
    ("empty_group", "non-empty recording_group"), ("group_crosses", "groups cross splits"),
    ("missing_condition", "must name"), ("duplicate_query", "at most one"),
    ("variant_mismatch", "remain the same"), ("cross_manifest", "cross query/reference splits"),
])
def test_manifest_integrity_errors(case, message):
    q, c = _manifest_frames()
    if case == "empty_id":
        q.loc[0, "query_id"] = ""
    elif case == "duplicate_candidate":
        c.loc[1, "clip_id"] = "a"
    elif case == "empty_group":
        q.loc[0, "recording_group"] = ""
    elif case == "group_crosses":
        c.loc[1, ["recording_group", "split"]] = ["g1", "test"]
    elif case == "missing_condition":
        q.loc[0, "hint_condition"] = ""
    elif case == "duplicate_query":
        q = pd.concat([q, q])
    elif case == "variant_mismatch":
        q = pd.concat([q, q.assign(hint_condition="literal", target_id="b")])
    else:
        c.loc[0, "split"] = "test"
    with pytest.raises(calibration.CalibrationError, match=message):
        calibration._check_manifest_integrity(q, c)


@pytest.mark.parametrize(("case", "message"), [
    ("queries", "No query rows"), ("candidate_split", "No candidate references"),
    ("duplicate", "more than one"), ("hint", "non-empty text_hint"), ("target", "absent"),
    ("group", "disagrees with target"), ("category", "disagrees with target"), ("single", "at least two"),
])
def test_split_validation(case, message):
    q, c = _manifest_frames()
    if case == "queries":
        q = q.iloc[:0]
    elif case == "candidate_split":
        c["split"] = "test"
    elif case == "duplicate":
        q = pd.concat([q, q])
    elif case == "hint":
        q["text_hint"] = ""
    elif case == "target":
        q["target_id"] = "missing"
    elif case == "group":
        q["recording_group"] = "other"
    elif case == "category":
        q["sound_category"] = "other"
    else:
        c = c.iloc[:1]
    with pytest.raises(calibration.CalibrationError, match=message):
        calibration._data_for_split(q, c, "val", "combined")


@pytest.mark.parametrize(("key", "value", "message"), [
    ("text", [[0]], "aligned 2D"), ("voice", [[float("nan"), 0]], "NaN"),
    ("targets", [], "not aligned"), ("targets", [0.0], "must be integers"),
    ("categories", [], "category labels"), ("candidate_ids", ["a", "a"], "not unique"),
    ("candidate_ids", ["b", "a"], "ascending"), ("targets", [2], "out-of-range"),
    ("candidate_ids", ["a", "c"], "current manifest"), ("query_ids", ["other"], "Cached query IDs"),
    ("groups", ["other"], "Cached recording"), ("targets", [1], "Cached target"),
])
def test_score_cache_integrity(key, value, message):
    q, c = _manifest_frames()
    arrays = {k: np.asarray(v) for k, v in {
        "voice": [[1., 0.]], "text": [[0., 1.]], "targets": [0], "query_ids": ["q"], "groups": ["g1"],
    }.items()}
    meta = {"candidate_ids": ["a", "b"], "categories": ["door", "door"], "excluded_query_ids": []}
    if key in arrays:
        arrays[key] = np.asarray(value)
    else:
        meta[key] = value
    with pytest.raises(calibration.CalibrationError, match=message):
        calibration._validate_score_arrays(arrays, meta, q, c)


def test_inventory_and_exclusion_csv_validation(tmp_path):
    p = tmp_path / "audit.csv"
    args = SimpleNamespace(training_inventory=p, exclude_recordings=p, audio_root=tmp_path)
    q, c = _manifest_frames()
    with pytest.raises(calibration.CalibrationError, match="inventory not found"):
        calibration._training_inventory(args, {})
    with pytest.raises(calibration.CalibrationError, match="exclusion CSV not found"):
        calibration._recording_exclusion(args, q, c)
    for content, message in [
        ("unknown\na\n", "needs recording_group"),
        ("sha256\nbad\n", "Invalid SHA"),
        ("audio_path\nmissing.wav\n", "audio file not found"),
        ("audio_path,recording_group\n,\n", "no usable"),
    ]:
        p.write_text(content)
        with pytest.raises(calibration.CalibrationError, match=message):
            calibration._training_inventory(args, {})
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"example")
    p.write_text("audio_path,sha256\na.wav,\n")
    assert calibration._training_inventory(args, {})["audio_sha256"] == [sha256(b"example").hexdigest()]
    for content, message in [
        ("recording_id, RECORDING_ID\na,b\n", "duplicate columns"),
        ("unknown\na\n", "needs a Freesound"),
    ]:
        p.write_text(content)
        with pytest.raises(calibration.CalibrationError, match=message):
            calibration._recording_exclusion(args, q, c)
    p.write_text("recording_id\n999\ng1\n")
    kept_q, kept_c, report = calibration._recording_exclusion(args, q, c)
    assert kept_q.empty and len(kept_c) == 1
    assert report["unmatched_recording_ids"] == ["999"]
    assert calibration._id_tokens("") == set()


def test_local_model_and_device_guards(tmp_path, monkeypatch):
    import torch
    args = SimpleNamespace(clap_model=str(tmp_path))
    (tmp_path / "weights").write_bytes(b"weights")
    calibration._check_clap_reference(args)
    assert calibration._clap_assets_hash(args.clap_model)
    args.clap_model = "org/model"
    with pytest.raises(calibration.CalibrationError, match="local CLAP snapshot"):
        calibration._check_clap_reference(args)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    for device, message in [("auto", "explicit"), ("cuda", "CUDA"), ("mps", "MPS")]:
        with pytest.raises(calibration.CalibrationError, match=message):
            calibration._explicit_device(device)
    model = torch.nn.Linear(2, 1)
    monkeypatch.setattr(calibration, "DualEncoder", lambda **kwargs: model)
    monkeypatch.setattr(torch, "load", lambda *a, **kw: {
        "train": {}, "hparams": {}, "state": model.state_dict(),
    })
    loaded, config = calibration._load_voice(tmp_path / "model.pt", "cpu")
    assert loaded is model and config.device == "cpu"
    assert not loaded.training and all(not p.requires_grad for p in loaded.parameters())
    monkeypatch.setattr(torch, "load", lambda *a, **kw: {})
    with pytest.raises(calibration.CalibrationError, match="safely load"):
        calibration._load_voice(tmp_path / "model.pt", "cpu")


def test_category_and_grid_edge_cases():
    scores = np.array([[0., 1.]])
    arrays = {"voice": scores, "text": scores, "targets": np.array([0]), "groups": ["g1"]}
    result = calibration._validation_report(SimpleNamespace(beta=1, seed=0), arrays,
                                             {"candidate_ids": ["a", "b"], "categories": ["door", ""],
                                              "cache": "", "excluded_query_ids": []}, {})
    assert result["best_interior_alpha"] is None
    assert result["diagnostics"]["selected"]["within_category_mrr"] is None
    assert calibration._aggregate({"mrr": np.array([np.nan])})["mrr_loss"] is None
    np.testing.assert_allclose(calibration._metrics_for_alpha(scores, scores, arrays["targets"], 0.5),
                               [[-1., 1.]])
    methods = calibration._compare_methods(arrays, ["a", "b"], ["", ""], {"selected": .5}, 0)
    assert methods["paired_group_bootstrap_95ci"] == {}
    assert methods["methods"]["selected"]["category_precision@20"] is None


@pytest.mark.parametrize(("duplicate", "message"), [
    ("reference", "identical audio under multiple clip IDs"),
    ("query", "exact audio matches"),
])
def test_compatibility_rejects_same_split_duplicate_audio(tmp_path, duplicate, message):
    q, c = _manifest_frames()
    a, b, voice = [tmp_path / f"{name}.wav" for name in ("a", "b", "voice")]
    a.write_bytes(b"target")
    b.write_bytes(b"target" if duplicate == "reference" else b"alternate")
    voice.write_bytes(b"target" if duplicate == "query" else b"imitated")
    c["audio_path"] = [str(a), str(b)]
    q["imitation_path"] = str(voice)
    args = SimpleNamespace(
        checkpoint=a, clap_model="org/model", hint_condition="combined",
    )
    with pytest.raises(calibration.CalibrationError, match=message):
        calibration._compatibility(args, q, c, calibration.load_config(None))


def test_bad_audio_is_rejected_and_invalid_imitation_is_excluded(tmp_path, monkeypatch):
    cfg = calibration.load_config(None)
    audio = tmp_path / "invalid.wav"
    sf.write(audio, np.zeros(4800), 32000)
    with pytest.raises(calibration.CalibrationError, match="Audio rejected"):
        calibration._resolve_audio_cache(audio, tmp_path, "config", cfg, {})
    q, c = _manifest_frames()
    def resolve(path, *_args):
        if path.name == "q.wav":
            raise calibration.CalibrationError("bad imitation")
        return path, path, path.name
    monkeypatch.setattr(calibration, "_resolve_audio_cache", resolve)
    with pytest.raises(calibration.CalibrationError, match="No valid query audio"):
        calibration._prepare_split(q, c, cfg, tmp_path, "config", {})
    q = pd.concat([q, q.assign(query_id="valid", imitation_path="valid.wav")])
    _, _, kept, removed = calibration._prepare_split(q, c, cfg, tmp_path, "config", {})
    assert kept == ["valid"] and removed == ["q"]


def test_clap_load_failure_is_actionable(tmp_path, monkeypatch):
    q, c = _manifest_frames()
    for name in ["a.wav", "b.wav", "q.wav"]:
        (tmp_path / name).write_bytes(name.encode())
    q["imitation_path"] = str(tmp_path / "q.wav")
    c["audio_path"] = [str(tmp_path / name) for name in c.audio_path]
    args = SimpleNamespace(output_dir=tmp_path, split="val", hint_condition="combined",
                           _hash_cache={}, checkpoint=tmp_path / "voice.pt", device="cpu",
                           clap_model="org/model", batch_size=1)
    monkeypatch.setattr(calibration, "_prepare_split", lambda *unused: (
        None, {f"ref:{clip}": tmp_path / f"{clip}.wav" for clip in c.clip_id}, ["q"], [],
    ))
    monkeypatch.setattr(calibration, "_load_voice", lambda *unused: (None, None))
    monkeypatch.setattr(calibration.T, "embed", lambda *a, **kw: np.ones((len(a[2]), 2)))
    def unavailable(*a, **kw):
        raise OSError("missing weights")
    monkeypatch.setattr(calibration, "ClapScorer", unavailable)
    with pytest.raises(calibration.CalibrationError, match="frozen CLAP model: missing weights"):
        calibration._score_split(args, calibration.load_config(None), q, c, "signature")


def test_single_candidate_scores_fail_validation():
    q, c = _manifest_frames()
    arrays = {"voice": np.array([[1.]]), "text": np.array([[1.]]), "targets": np.array([0]),
              "query_ids": ["q"], "groups": ["g1"]}
    with pytest.raises(calibration.CalibrationError, match="at least one query and two candidates"):
        calibration._validate_score_arrays(arrays, {"candidate_ids": ["a"], "categories": ["door"]}, q, c)


def test_standalone_cli_and_run_dispatch(tmp_path, monkeypatch, capsys):
    import runpy
    import sys
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.touch()
    captured = []
    def fake_run(args):
        captured.append(args)
        return {"phase": "validation", "selected_alpha": 0.5, "n_queries_scored": 2}
    with monkeypatch.context() as patch:
        patch.setattr(calibration, "run", fake_run)
        from io import StringIO
        patch.setattr(sys, "stdout", StringIO())
        assert calibration.main([
            "validate", "--query-manifest", "queries.csv", "--candidate-manifest", "refs.csv",
            "--audio-root", str(tmp_path), "--checkpoint", str(checkpoint), "--dataset", "fixture",
            "--hint-condition", "combined", "--output-dir", str(tmp_path), "--device", "cpu",
            "--preprocessing-config", "config.toml", "--clap-model", str(tmp_path),
        ]) == 0
    assert captured[0].preprocessing_config.is_absolute()
    with pytest.raises(calibration.CalibrationError, match="Unknown calibration phase"):
        calibration.run(SimpleNamespace(calibration_phase="invalid"))
    monkeypatch.setattr(sys, "argv", ["calibrate_fusion.py", "--help"])
    monkeypatch.delitem(sys.modules, calibration.__name__)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module(calibration.__name__, run_name="__main__")
    assert exit_info.value.code == 0
    assert "validate" in capsys.readouterr().out
