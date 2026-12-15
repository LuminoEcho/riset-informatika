#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Jalankan baseline minutiae untuk seluruh lipatan secara berurutan.

Setiap lipatan disimpan ke berkas terpisah agar kemajuan tidak hilang bila
proses terhenti. Skrip melewati lipatan yang berkasnya sudah ada, sehingga
dapat dijalankan ulang dengan aman.

Biaya dominan adalah ekstraksi minutiae, sekitar 33 detik per citra. Ekstraksi
per citra di-cache lintas lipatan, jadi setiap citra hanya diekstrak sekali.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from baseline_minutiae import extract_minutiae, match_score  # noqa: E402
import minex_loader as ml  # noqa: E402

ROOT = Path("E:/datasets/fingerprint/minexiii")
OUT = Path("E:/datasets/fingerprint/processed")
CACHE_FILE = OUT / "minutiae_cache.json"


def main() -> int:
    folds = json.loads((OUT / "splits_clean.json").read_text())
    idx = ml.build_index(ROOT)
    by = {im.name: im for im in idx["images"]}

    # cache minutiae lintas lipatan
    cache: dict[str, np.ndarray] = {}
    if CACHE_FILE.exists():
        raw = json.loads(CACHE_FILE.read_text())
        cache = {k: np.array(v, dtype=np.float32) for k, v in raw.items()}
        print(f"cache dimuat: {len(cache)} citra", flush=True)

    def minutiae_of(name: str) -> np.ndarray:
        if name not in cache:
            im = by[name]
            cache[name] = extract_minutiae(ml.load_image(ROOT / "img" / name, im.width, im.height))
            # simpan berkala agar hasil ekstraksi tidak hilang
            if len(cache) % 50 == 0:
                (CACHE_FILE).write_text(
                    json.dumps({k: v.tolist() for k, v in cache.items()})
                )
                print(f"  cache disimpan ({len(cache)} citra)", flush=True)
        return cache[name]

    for fold in folds:
        f = fold["fold"]
        out_file = OUT / f"scores_minutiae_fold{f}.json"
        if out_file.exists():
            print(f"fold {f}: sudah ada, dilewati", flush=True)
            continue

        t0 = time.time()
        gen = fold["genuine_test"]
        imp = fold["impostor_test"][:800]
        names = {a for a, b, y in gen + imp} | {b for a, b, y in gen + imp}
        print(f"\nfold {f}: {len(gen)} genuine, {len(imp)} impostor, {len(names)} citra", flush=True)

        for k, n in enumerate(sorted(names)):
            minutiae_of(n)
            if (k + 1) % 20 == 0:
                print(f"  ekstraksi {k+1}/{len(names)}  {time.time()-t0:.0f}s", flush=True)

        (CACHE_FILE).write_text(json.dumps({k: v.tolist() for k, v in cache.items()}))
        print(f"  cache disimpan ({len(cache)} citra)", flush=True)

        labels, scores = [], []
        for k, (a, b, y) in enumerate(gen + imp):
            labels.append(int(y))
            scores.append(match_score(cache[a], cache[b]))
            if (k + 1) % 100 == 0:
                print(f"  pasangan {k+1}/{len(gen)+len(imp)}  {time.time()-t0:.0f}s", flush=True)

        payload = {
            "method": "minutiae_pyfing_leader",
            "fold": f,
            "labels": labels,
            "scores": scores,
            "n_genuine": len(gen),
            "n_impostor": len(imp),
            "elapsed_s": round(time.time() - t0, 1),
        }
        out_file.write_text(json.dumps(payload), encoding="utf-8")
        print(f"  fold {f} selesai dalam {time.time()-t0:.0f}s -> {out_file.name}", flush=True)

    print("\nSEMUA LIPATAN SELESAI", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
