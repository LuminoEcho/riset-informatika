# -*- coding: utf-8 -*-
"""Baseline minutiae versi perbaikan, untuk perbandingan yang adil.

Baseline asli memiliki tiga kelemahan yang membuatnya lebih lemah daripada
seharusnya, sehingga perbandingan menjadi tidak adil bagi model:

  1. Tidak memakai orientasi minutiae saat mencocokkan.
  2. Arah putaran salah tanda pada koordinat layar, sehingga rotasi justru
     menambah galat.
  3. Penyebut memakai min(n1, n2) tanpa konstanta, sehingga pasangan dengan
     sedikit minutiae mudah memperoleh skor tinggi karena kebetulan.

Versi ini memperbaiki ketiganya sehingga baseline tampil pada kemampuan
terbaiknya. Model tetap dibandingkan terhadap versi yang lebih kuat ini, bukan
terhadap versi yang lemah.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

P = Path("E:/datasets/fingerprint/processed")


def metrics_from_distances(dist, labels):
    g = dist[labels == 1]
    i = dist[labels == 0]
    ths = np.linspace(dist.min(), dist.max(), 20000)
    fmr = np.searchsorted(np.sort(i), ths, side="right") / len(i)
    fnmr = 1.0 - np.searchsorted(np.sort(g), ths, side="right") / len(g)
    d = fmr - fnmr
    sc = np.where(np.diff(np.sign(d)) != 0)[0]
    if len(sc):
        k = sc[0]
        t = d[k] / (d[k] - d[k + 1])
        eer = float(fmr[k] + t * (fmr[k + 1] - fmr[k]))
    else:
        k = int(np.argmin(np.abs(d)))
        eer = float((fmr[k] + fnmr[k]) / 2)
    gs = np.sort(g)
    le = np.searchsorted(gs, i, side="right").sum()
    lt = np.searchsorted(gs, i, side="left").sum()
    eq = le - lt
    auc = float((lt + 0.5 * eq) / (len(g) * len(i)))
    return eer, auc


def score_pair(ma, mb, max_dist, max_dtheta, c, n_hyp=400):
    """Skor berkas minutiae: transformasi kaku terbaik + inlier 1-ke-1.

    Mengembalikan nilai kemiripan ternormalisasi, besar berarti mirip.
    """
    na, nb = len(ma), len(mb)
    if na == 0 or nb == 0:
        return 0.0

    rng = np.random.default_rng(0)
    pairs = [(i, j) for i in range(na) for j in range(nb)]
    if len(pairs) > n_hyp:
        idx = rng.choice(len(pairs), n_hyp, replace=False)
        pairs = [pairs[k] for k in idx]

    best = 0.0
    for i, j in pairs:
        # transformasi yang membawa ma[i] tepat ke mb[j]
        dth = float(mb[j, 2] - ma[i, 2])
        cc, ss = math.cos(dth), math.sin(dth)
        rel = ma[:, :2] - ma[i, :2]
        # rotasi pada koordinat layar: y ke bawah
        moved = np.column_stack([rel[:, 0] * cc + rel[:, 1] * ss,
                                 -rel[:, 0] * ss + rel[:, 1] * cc]) + mb[j, :2]

        d = np.hypot(mb[None, :, 0] - moved[:, None, 0], mb[None, :, 1] - moved[:, None, 1])
        ang = np.abs(((mb[None, :, 2] - (ma[:, None, 2] + dth) + np.pi) % (2 * np.pi)) - np.pi)
        ok = (d < max_dist) & (ang < np.radians(max_dtheta))
        if ok.sum() < 4:
            continue

        # penugasan 1-ke-1 memaksimalkan jumlah pasangan, lalu minimalkan jarak
        cost = np.where(ok, d, 1e6)
        ri, ci = linear_sum_assignment(cost)
        sel = [(a, b) for a, b in zip(ri, ci) if cost[a, b] < 1e6]
        if len(sel) < 4:
            continue

        s = float(len(sel)) / (min(na, nb) + c)
        best = max(best, s)
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=None)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--splits", default=str(P / "splits_clean.json"))
    ap.add_argument("--max-dist", type=float, default=14.0)
    ap.add_argument("--max-dtheta", type=float, default=30.0)
    ap.add_argument("--c", type=float, default=8.0)
    ap.add_argument("--impostor-limit", type=int, default=800)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from mine_minutiae_pairs_v2 import load_minutiae

    cache = Path(args.cache) if args.cache else None
    if cache is None:
        v2 = P / "minutiae_cache_v2.json"
        cache = v2 if v2.exists() else (P / "minutiae_cache.json")
    ms = load_minutiae(cache)
    print(f"cache: {cache.name} | citra: {len(ms)}")

    splits = json.loads(Path(args.splits).read_text())
    s = [x for x in splits if x["fold"] == args.fold][0]

    test = [(a, b, int(y)) for a, b, y in s["genuine_test"]]
    test += [(a, b, int(y)) for a, b, y in s["impostor_test"][: args.impostor_limit]]
    print(f"pasangan uji: {len(test)}")

    scores, labels = [], []
    for n, (a, b, y) in enumerate(test):
        if a in ms and b in ms:
            sc = score_pair(ms[a], ms[b], args.max_dist, args.max_dtheta, args.c)
        else:
            sc = 0.0
        scores.append(sc)
        labels.append(y)
        if (n + 1) % 200 == 0:
            print(f"  {n+1}/{len(test)}", flush=True)

    eer, auc = metrics_from_distances(-np.array(scores), np.array(labels))
    print()
    print("=" * 54)
    print(f"BASELINE PERBAIKAN, LIPATAN {args.fold}")
    print("=" * 54)
    print(f"EER     : {eer*100:.2f}%")
    print(f"ROC-AUC : {auc:.4f}")
    print(f"parameter: max_dist {args.max_dist}, max_dtheta {args.max_dtheta}, c {args.c}")

    dest = Path(args.out) if args.out else (P / f"baseline_fair_fold{args.fold}.json")
    dest.write_text(json.dumps({
        "method": "minutiae_fair",
        "fold": args.fold,
        "labels": labels,
        "scores": scores,
        "eer": eer,
        "auc": auc,
        "config": vars(args),
        "cache_used": cache.name,
    }, indent=2), encoding="utf-8")
    print(f"Disimpan: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
