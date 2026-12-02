"""MOSS acoustic keywords for every QVIM DEV/EVAL reference sound, on Modal GPUs.

Runs the annotation of scripts/moss-acoustic-tag-generation (#74) unchanged: Carmen's acoustic
prompt, `moss.annotate_audio` and its parser, MOSS-Audio-4B-Instruct pinned to one revision. Only the
batching and the GPU are new: a CPU laptop takes minutes per clip, a GPU container seconds.

Inputs are the cleaned reference clips (32 kHz mono, the audio the retrievers see), read locally
from the lake and sent to the containers; the output is one JSON keyed by each clip's group_key,
the key demo/scripts/build_qvim_hints.py reads.

    modal run scripts/moss-acoustic-tag-generation/moss_modal.py --lake <lake> --limit 2      # smoke test
    modal run scripts/moss-acoustic-tag-generation/moss_modal.py --lake <lake>                # all 217 sounds
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal

MODEL_ID = "OpenMOSS-Team/MOSS-Audio-4B-Instruct"
MODEL_REVISION = "3d06de33e750be89cf13630274d90fcee81d128f"
MOSS_REPO = "https://github.com/OpenMOSS/MOSS-Audio.git"
# This file sits beside moss.py; inside the container it is /root/moss_modal.py and the folder is mounted.
SCRIPT_DIR = Path(__file__).resolve().parent
BENCHES = ("qvim_dev", "qvim_eval")


def _download():
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_ID, revision=MODEL_REVISION)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .run_commands(
        f"git clone {MOSS_REPO} /opt/MOSS-Audio",
        "cd /opt/MOSS-Audio && pip install --extra-index-url https://download.pytorch.org/whl/cu128 "
        "-e '.[torch-runtime]'",
    )
    .pip_install("huggingface_hub", "soundfile", "scipy")
    .run_function(_download)
)
if (SCRIPT_DIR / "moss.py").is_file():
    image = image.add_local_dir(str(SCRIPT_DIR), "/opt/moss-tags")
app = modal.App("vocalocate-moss-tags", image=image)


@app.cls(gpu="L4", timeout=3600, max_containers=4)
class Annotator:
    @modal.enter()
    def load(self):
        import os
        import sys

        os.chdir("/opt/MOSS-Audio")  # moss.py imports the runtime as `src.*` from the repo root
        sys.path[:0] = ["/opt/MOSS-Audio", "/opt/moss-tags"]
        import moss

        self.moss = moss
        self.prompt = moss.load_prompt()
        self.model, self.processor, self.torch = moss.load_runtime(MODEL_ID, "cuda")
        self.git = os.popen("git -C /opt/MOSS-Audio rev-parse HEAD").read().strip()

    @modal.method()
    def annotate(self, items: list[tuple[str, bytes]]) -> list[dict]:
        import tempfile

        import io
        from math import gcd

        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly

        sr_out = int(self.processor.config.mel_sr)
        out = []
        for key, audio in items:
            # MOSS's own loader (src.audio_io, via torchcodec) cannot find FFmpeg in this image, so the WAV
            # is decoded here and resampled to MOSS's rate; the annotation itself is moss.annotate_audio.
            try:
                wav, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
                wav = wav.mean(axis=1)
                if sr != sr_out:
                    g = gcd(sr, sr_out)
                    wav = resample_poly(wav, sr_out // g, sr // g).astype(np.float32)
                if len(wav) == 0:
                    raise ValueError("Empty audio")
                rec = self.moss.annotate_audio(wav, self.prompt, self.model, self.processor, self.torch)
                rec.update(duration_sec=round(len(wav) / sr_out, 3), sample_rate=sr_out)
            except Exception as exc:  # recorded per clip, as moss.main does
                rec = {"status": "fail", "tags": [], "error": f"{type(exc).__name__}: {exc}"}
            rec.update(group_key=key, file_sha256=hashlib.sha256(audio).hexdigest(), moss_code=self.git)
            out.append(rec)
            print(f"{key}: {rec['status']} {', '.join(rec.get('tags', []))}", flush=True)
        return out


def _references(lake: Path) -> list[tuple[str, Path]]:
    import duckdb

    con = duckdb.connect(str(lake / "warehouse" / "vocalocate.duckdb"), read_only=True)
    try:
        rows = con.execute(
            "SELECT group_key, clean_path FROM v_sfx_candidates WHERE source IN ('qvim_dev', 'qvim_eval') "
            "AND split = 'test' ORDER BY group_key").fetchall()
    finally:
        con.close()
    out = []
    for key, clean in rows:
        p = Path(clean)
        if not p.is_absolute():  # warehouse paths are relative to the lake's parent (e.g. runs_vim\lake\...)
            p = lake.parent / Path(*Path(clean.replace("\\", "/")).parts[1:])
        out.append((key, p))
    return out


@app.local_entrypoint()
def main(lake: str, out: str = "demo/results/fusion_calibration_qvim/moss_acoustic.json", limit: int = 0, batch: int = 16):
    refs = _references(Path(lake))
    if limit:
        refs = refs[:limit]
    items = [(k, p.read_bytes()) for k, p in refs]
    batches = [items[i:i + batch] for i in range(0, len(items), batch)]
    print(f"{len(items)} reference sounds in {len(batches)} batches")
    records = [r for chunk in Annotator().annotate.map(batches) for r in chunk]
    prompt = (SCRIPT_DIR / "prompts" / "acoustic_keyword_gen_instruction.txt").read_text(encoding="utf-8").strip()
    result = {
        "model": MODEL_ID, "model_revision": MODEL_REVISION,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "n": len(records), "n_failed": sum(r["status"] != "success" for r in records),
        "sounds": {r.pop("group_key"): r for r in records},
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}: {result['n']} sounds, {result['n_failed']} failed")
