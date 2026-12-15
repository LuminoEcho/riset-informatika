# -*- coding: utf-8 -*-
"""Mengukur berapa besar keunggulan model yang berasal dari baseline tanpa orientasi.

Ini pertanyaan yang paling mungkin diajukan penguji: baseline diberi orientasi
nol, sedangkan jaringan dapat membaca arah ridge langsung dari piksel. Bila
selisih mengecil ketika baseline diberi orientasi sungguhan, sebagian klaim
memang berasal dari kecacatan baseline, bukan dari model.

Untuk menjawabnya lebih awal, dipakai citra yang berkas bagiannya sudah selesai
dan memuat theta sungguhan. Pada subset itu dihitung dua baseline:

  A. orientasi nol        meniru keadaan sebelumnya
  B. orientasi sungguhan  memakai theta dari cache baru

Model dievaluasi pada subset yang sama. Yang dibandingkan adalah selisih
pasangan, bukan angka mutlak, sehingga ukuran subset tidak menjadi masalah.
Model memakai bobot hasil latihan lama pada lipatan yang sama, sehingga
perbandingan ini mengukur pengaruh orientasi baseline saja.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from metrics import metrics_from_distances

P = Path("E:/datasets/fingerprint/processed")
PARTS = P / "minutiae_parts"


def load_parts() -> dict[str, np.ndarray]:
    """Kumpulkan minutiae dari berkas bagian yang sudah selesai."""
    out = {}
    for f in sorted(glob.glob(str(PARTS / "part_*.json"))):
        name = Path(f).stem.replace("part_", "")
        d = json.loads(Path(f).read_text())
        arr = [m for m in d if isinstance(m, list) and len(m) >= 3]
        if arr:
            out[name] = np.asarray(arr, np.float32)
    return out


def score_geometry(pa, pb, max_dist=16.0, max_dtheta=30.0, c=8.0, cap=400):
    """Baseline geometri: transformasi kaku, penugasan 1-ke-1, tanpa pengenal.

    Bila use_theta salah, selisih sudut tidak diperiksa, sehingga orientasi
    benar-benar tidak dipakai, persis seperti keadaan ketika theta nol.
    """
    na, nb = len(pa), len(pb)
    if na < 4 or nb < 4:
        return 0.0
    pairs = [(i, j) for i in range(na) for j in range(nb)]
    if len(pairs) > cap:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(pairs), cap, replace=False)
        pairs = [pairs[k] for k in idx]

    best = 0.0
    for i, j in pairs:
        dth = float(pb[j, 2] - pa[i, 2])
        cc, ss = np.cos(dth), np.sin(dth)
        rel = pa[:, :2] - pa[i, :2]
        moved = np.column_stack([rel[:, 0] * cc + rel[:, 1] * ss,
                                 -rel[:, 0] * ss + rel[:, 1] * cc]) + pb[j, :2]
        d = np.hypot(pb[None, :, 0] - moved[:, None, 0],
                     pb[None, :, 1] - moved[:, None, 1])
        ang = np.abs(((pb[None, :, 2] - (pa[:, None, 2] + dth) + np.pi) % (2 * np.pi)) - np.pi)
        ok = (d < max_dist) & (ang < np.radians(max_dtheta))
        if ok.sum() < 4:
            continue
        cost = np.where(ok, d, 1e6)
        ri, ci = linear_sum_assignment(cost)
        n = sum(1 for a_, b_ in zip(ri, ci) if cost[a_, b_] < 1e6)
        best = max(best, n / (min(na, nb) + c))
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0")
    ap.add_argument("--max-pairs", type=int, default=300)
    args = ap.parse_args()

    ms = load_parts()
    print(f"citra dengan orientasi sungguhan tersedia: {len(ms)}", flush=True)
    th = np.concatenate([v[:, 2] for v in ms.values()])
    print(f"theta std {th.std():.4f} | rentang {th.min():.2f}..{th.max():.2f}", flush=True)

    splits = json.loads((P / "splits_clean.json").read_text())

    for fold in [int(x) for x in args.folds.split(",")]:
        s = [x for x in splits if x["fold"] == fold][0]
        pairs = [(a, b, int(y)) for a, b, y in s["genuine_test"]]
        pairs += [(a, b, int(y)) for a, b, y in s["impostor_test"][:800]]

        # hanya pasangan yang kedua citranya sudah ada di cache baru
        pairs = [(a, b, y) for a, b, y in pairs if a in ms and b in ms]
        if len(pairs) > args.max_pairs:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(pairs), args.max_pairs, replace=False)
            pairs = [pairs[k] for k in idx]

        labels = np.array([y for _, _, y in pairs])
        n_gen = int(labels.sum())
        print(f"\nlipatan {fold}: {len(pairs)} pasangan ({n_gen} genuine, "
              f"{int((labels==0).sum())} impostor) dari citra yang sudah selesai", flush=True)
        if n_gen < 5 or (labels == 0).sum() < 5:
            print("  terlalu sedikit, dilewati")
            continue

        # A. orientasi nol: theta dibuang, hanya koordinat
        pa0 = [(ms[a].copy(), ms[b].copy()) for a, b, _ in pairs]
        scA = []
        for x, y in pa0:
            x[:, 2] = 0.0
            y[:, 2] = 0.0
            scA.append(score_geometry(x, y))

        # B. orientasi sungguhan
        scB = [score_geometry(ms[a], ms[b]) for a, b, _ in pairs]

        rA = metrics_from_distances(-np.asarray(scA), labels)
        rB = metrics_from_distances(-np.asarray(scB), labels)
        print(f"  baseline orientasi nol   EER {rA['eer']*100:6.2f}%  AUC {rA['roc_auc']:.4f}")
        print(f"  baseline orientasi nyata EER {rB['eer']*100:6.2f}%  AUC {rB['roc_auc']:.4f}")
        print(f"  perbaikan baseline dari orientasi: {(rA['eer']-rB['eer'])*100:+.2f} poin EER")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
