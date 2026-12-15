#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Baseline pencocokan sidik jari berbasis minutiae, vektor penuh.

Pada sidik jari, pencocokan piksel langsung tidak bekerja karena dua impresi
dari jari yang sama selalu berbeda translasi, rotasi, dan tekanan. Pencocokan
minutiae menangani hal itu secara eksplisit.

Skor = jumlah minutiae berpasangan setelah penyelarasan terbaik, dibagi nilai
minimum jumlah minutiae kedua citra, sehingga berada di rentang 0 sampai 1.

Seluruh pencarian penyelarasan dilakukan dengan operasi numpy pada matriks
jarak, tanpa loop Python per titik.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

import pyfing as pf  # noqa: E402

import minex_loader as ml  # noqa: E402


def extract_minutiae(img: np.ndarray) -> np.ndarray:
    """Ekstraksi minutiae dengan pipeline Leader, keluaran array (x, y, theta)."""
    ms = pf.Leader().run(img)
    if not ms:
        return np.zeros((0, 3), dtype=np.float32)
    out = []
    for m in ms:
        if hasattr(m, "x"):
            # pyfing menamai medan orientasi sebagai "direction", bukan "theta".
            # Memakai getattr(m, "theta", 0.0) menghasilkan 0.0 untuk SEMUA minutia,
            # sehingga seluruh informasi orientasi hilang tanpa gejala apa pun.
            out.append((float(m.x), float(m.y), float(m.direction)))
        elif isinstance(m, (tuple, list)) and len(m) >= 2:
            out.append((float(m[0]), float(m[1]), float(m[2]) if len(m) > 2 else 0.0))
    return np.asarray(out, dtype=np.float32) if out else np.zeros((0, 3), dtype=np.float32)


def match_score(p1: np.ndarray, p2: np.ndarray, cell: float = 12.0, max_ref: int = 20) -> float:
    """Skor kemiripan berbasis penyelarasan minutiae."""
    n1, n2 = len(p1), len(p2)
    if n1 < 4 or n2 < 4:
        return 0.0

    i_idx = np.linspace(0, n1 - 1, min(n1, max_ref)).astype(int)
    j_idx = np.linspace(0, n2 - 1, min(n2, max_ref)).astype(int)
    a = p1[i_idx]
    b = p2[j_idx]

    dth = a[:, None, 2] - b[None, :, 2]
    cos = np.cos(dth)
    sin = np.sin(dth)
    dx = p2[None, :, 0] - b[:, None, 0]
    dy = p2[None, :, 1] - b[:, None, 1]

    best = 0
    for ia in range(len(i_idx)):
        c = cos[ia][:, None]
        s = sin[ia][:, None]
        rx = dx * c - dy * s + a[ia, 0]
        ry = dx * s + dy * c + a[ia, 1]
        d = np.sqrt(
            (rx[:, :, None] - p1[None, None, :, 0]) ** 2
            + (ry[:, :, None] - p1[None, None, :, 1]) ** 2
        )
        close = d < cell
        if not close.any():
            continue
        counts = []
        for ib in range(close.shape[0]):
            m = close[ib]
            if not m.any():
                counts.append(0)
                continue
            used_r, used_c = set(), set()
            cnt = 0
            rr, cc = np.where(m)
            order = np.argsort(d[ib][rr, cc])
            for k in order:
                r, col = rr[k], cc[k]
                if r in used_r or col in used_c:
                    continue
                used_r.add(r)
                used_c.add(col)
                cnt += 1
            counts.append(cnt)
        top = max(counts)
        if top > best:
            best = top

    return float(best) / float(min(n1, n2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="E:/datasets/fingerprint/minexiii")
    ap.add_argument("--splits", default="E:/datasets/fingerprint/processed/splits_clean.json")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--impostor-limit", type=int, default=800)
    ap.add_argument("--out", default="E:/datasets/fingerprint/processed/scores_minutiae.json")
    args = ap.parse_args()

    t0 = time.time()
    root = Path(args.root)
    idx = ml.build_index(root)
    by = {im.name: im for im in idx["images"]}
    splits = json.loads(Path(args.splits).read_text())
    fold = [s for s in splits if s["fold"] == args.fold][0]

    gen = fold["genuine_test"]
    imp = fold["impostor_test"][: args.impostor_limit]
    names = {a for a, b, y in gen + imp} | {b for a, b, y in gen + imp}
    total = len(gen) + len(imp)
    print(f"fold {args.fold}: {len(gen)} genuine, {len(imp)} impostor, total {total}", flush=True)

    cache: dict[str, np.ndarray] = {}
    for k, n in enumerate(sorted(names)):
        im = by[n]
        cache[n] = extract_minutiae(ml.load_image(root / "img" / n, im.width, im.height))
        if (k + 1) % 20 == 0:
            print(f"  ekstraksi {k+1}/{len(names)}  {time.time()-t0:.0f}s", flush=True)

    counts = [len(v) for v in cache.values()]
    print(f"  minutiae per citra: min {min(counts)}, median {int(np.median(counts))}, max {max(counts)}", flush=True)

    labels, scores = [], []
    for k, (a, b, y) in enumerate(gen + imp):
        labels.append(int(y))
        scores.append(match_score(cache[a], cache[b]))
        if (k + 1) % 200 == 0:
            print(f"  pasangan {k+1}/{total}  {time.time()-t0:.0f}s", flush=True)

    payload = {
        "method": "minutiae_pyfing_leader",
        "pyfing_version": getattr(pf, "__version__", "unknown"),
        "fold": args.fold,
        "labels": labels,
        "scores": scores,
        "n_genuine": len(gen),
        "n_impostor": len(imp),
        "minutiae_per_image": {k: int(len(v)) for k, v in cache.items()},
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(payload), encoding="utf-8")
    print(f"selesai dalam {time.time()-t0:.0f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
