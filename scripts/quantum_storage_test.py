#!/usr/bin/env python3
"""QMS part-3 measurement: MPS (tensor-network) storage of NLLB body
vs OCJS 446 MB baseline, plus entanglement-guided sub-byte fallback.

Usage: .venv/bin/python scripts/quantum_storage_test.py
Builds reconstructed variants under models/ (gitignored), translates the 18-sentence
physics lesson ar->en with each, reports size/RAM/latency/terms.
"""
import json
import os
import resource
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from lesson_test import LESSON
from lvt.engines import NLLBMT
from lvt.quantum_storage import compress_matrix, entropy_bits, requantise_rows
from lvt.storage import read_ct2, write_ct2

SRC = ROOT / "models" / "nllb-600m-ocjs"


def lesson_score(models_dir, variant):
    mt = NLLBMT(models_dir, "ar", "en", variant=variant)
    mt.beam_size = 1
    hits = total = 0
    t0 = time.time()
    outs = []
    for ar, terms in LESSON:
        en = mt.translate(ar)
        outs.append(en)
        low = en.lower()
        hits += sum(1 for t in terms if t in low)
        total += len(terms)
    dt = time.time() - t0
    ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    return {"terms": f"{hits}/{total}", "sec_per_sentence": round(dt / len(LESSON), 2),
            "peak_ram_gb": round(ram, 2), "sample": outs[-1]}


def build_variant(bits, dest):
    model = read_ct2(SRC / "model.bin")
    scales = {v.name: v for v in model["variables"]}
    packed = rest = 0
    rel_errs = []
    for v in model["variables"]:
        if v.dtype == 1 and len(v.dims) == 2:
            W = np.frombuffer(v.data, dtype=np.int8).reshape(v.dims).astype(np.float32)
            codes, row_scale, rel = requantise_rows(W, bits)
            rel_errs.append(rel)
            packed += (codes.size * bits + 7) // 8
            sv = scales[v.name + "_scale"]
            orig = np.frombuffer(sv.data, dtype=np.float32).copy()
            # CT2 stores reciprocal scale: float = code / weight_scale
            sv.data = (orig / row_scale).astype(np.float32).tobytes()
            v.data = codes.astype(np.int8).tobytes()
        else:
            rest += len(v.data)
    dest.mkdir(parents=True, exist_ok=True)
    for f in SRC.iterdir():
        if f.name != "model.bin":
            shutil.copy(f, dest / f.name)
    write_ct2(model, dest / "model.bin")
    return {"stored_mb": round((packed + rest) / 1e6, 1),
            "mean_rel_err": round(float(np.mean(rel_errs)), 4)}


def main():
    model = read_ct2(SRC / "model.bin")
    variables = {v.name: v for v in model["variables"]}
    body = [v for v in model["variables"]
            if v.dtype == 1 and len(v.dims) == 2 and "embeddings" not in v.name]
    print(f"OCJS baseline model.bin: {(SRC / 'model.bin').stat().st_size/1e6:.0f} MB, "
          f"body matrices: {len(body)}")
    # --- MPS sweep on representative body matrices
    seen = set()
    if os.environ.get("QMS_SKIP_MPS"):
        seen = {tuple(v.dims) for v in body}
    for v in body:
        if tuple(v.dims) in seen:
            continue
        seen.add(tuple(v.dims))
        W = np.frombuffer(v.data, dtype=np.int8).reshape(v.dims).astype(np.float32)
        print(f"\nMPS {v.name} {v.dims} code-entropy {entropy_bits(W):.2f} bits")
        for chi in (8, 16, 32, 64):
            r = compress_matrix(W, chi)
            print(f"  chi={chi:3d} stored={r['size_bytes']/1024:7.0f} KB "
                  f"ratio={r['size_bytes']/W.size:.3f} rel_err={r['rel_err']:.4f} "
                  f"S={[round(s, 2) for s in r['entropies']]}")
    # --- lesson quality: baseline vs sub-byte fallback
    results = {"ocjs_baseline": lesson_score(ROOT / "models", "nllb-600m-ocjs")}
    print("\nbaseline", json.dumps(results["ocjs_baseline"], ensure_ascii=False))
    for bits in (5, 4):
        dest = ROOT / "models" / f"qms-int{bits}"
        info = build_variant(bits, dest)
        score = lesson_score(ROOT / "models", f"qms-int{bits}")
        results[f"int{bits}"] = {**info, **score}
        print(f"int{bits}", json.dumps(results[f"int{bits}"], ensure_ascii=False))
    Path("/tmp/lvt-qms-report.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print("\nreport /tmp/lvt-qms-report.json")


if __name__ == "__main__":
    main()
