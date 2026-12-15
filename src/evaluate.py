#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Hitung metrik biometrik dari skor jarak.

Metrik dilaporkan sesuai praktik yang dijelaskan ISO/IEC 19795-1 dan NPL
CMSC 14/02: FMR dan FNMR dihitung per perbandingan pada ambang eksplisit,
bukan satu angka akurasi. Interval kepercayaan memakai cluster bootstrap
pada tingkat subjek, bukan per pasangan, karena pasangan dalam satu subjek
saling berkorelasi.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def compute_det(genuine: np.ndarray, impostor: np.ndarray, n_points: int = 2000):
    """Kembalikan grid ambang dan pasangan (FMR, FNMR) untuk kurva DET.

    Jarak kecil berarti mirip, sehingga pasangan diterima bila jarak <= ambang.
    """
    all_scores = np.concatenate([genuine, impostor])
    lo, hi = float(all_scores.min()), float(all_scores.max())
    ths = np.linspace(lo - 1e-6, hi + 1e-6, n_points)
    fmr = np.array([(impostor <= t).mean() for t in ths])
    fnmr = np.array([(genuine > t).mean() for t in ths])
    return ths, fmr, fnmr


def eer_from_curve(fmr: np.ndarray, fnmr: np.ndarray, ths: np.ndarray):
    """Titik EER: di mana FMR dan FNMR paling dekat. Interpolasi linear."""
    diff = fmr - fnmr
    sign_change = np.where(np.diff(np.sign(diff)) != 0)[0]
    if len(sign_change) == 0:
        i = int(np.argmin(np.abs(diff)))
        return float((fmr[i] + fnmr[i]) / 2), float(ths[i])
    i = sign_change[0]
    d0, d1 = diff[i], diff[i + 1]
    t = d0 / (d0 - d1) if d0 != d1 else 0.0
    eer = float(fmr[i] + t * (fmr[i + 1] - fmr[i]))
    th = float(ths[i] + t * (ths[i + 1] - ths[i]))
    return eer, th


def at_fmr(fmr: np.ndarray, fnmr: np.ndarray, ths: np.ndarray, target: float):
    """FNMR pada FMR target terdekat yang dapat dicapai."""
    i = int(np.argmin(np.abs(fmr - target)))
    return float(fnmr[i]), float(fmr[i]), float(ths[i])


def auc(fmr: np.ndarray, fnmr: np.ndarray) -> float:
    """Area under ROC. ROC: TPR = 1 - FNMR terhadap FPR = FMR."""
    order = np.argsort(fmr)
    f, t = fmr[order], 1 - fnmr[order]
    return float(np.trapezoid(t, f))


def cluster_bootstrap_eer(genuine, impostor, subject_gen, subject_imp, n_boot=2000, seed=42):
    """Bootstrap EER dengan meresampel SUBJEK, bukan pasangan.

    Parameter:
      genuine, impostor : array skor
      subject_gen       : id subjek untuk setiap skor genuine
      subject_imp       : id subjek untuk setiap skor impostor

    Meresampel subjek (bukan pasangan) penting karena pasangan yang berasal
    dari subjek yang sama saling berkorelasi. Bootstrap per pasangan akan
    memberi interval terlalu sempit.
    """
    rng = np.random.default_rng(seed)
    subjects = np.unique(np.concatenate([subject_gen, subject_imp]))
    eers = []
    for _ in range(n_boot):
        pick = rng.choice(subjects, size=len(subjects), replace=True)
        g_parts, i_parts = [], []
        for s in pick:
            g = genuine[subject_gen == s]
            i = impostor[subject_imp == s]
            if len(g):
                g_parts.append(g)
            if len(i):
                i_parts.append(i)
        if not g_parts or not i_parts:
            continue
        ths, f, fn = compute_det(
            np.concatenate(g_parts), np.concatenate(i_parts), n_points=400
        )
        e, _ = eer_from_curve(f, fn, ths)
        eers.append(e)
    if not eers:
        return None
    return float(np.percentile(eers, 2.5)), float(np.percentile(eers, 97.5))


def rule_of_3(n: int) -> float:
    """Batas atas 95 persen bila tidak ada galat teramati (ISO/IEC 19795-1)."""
    return 3.0 / n if n > 0 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--bootstrap", type=int, default=500)
    args = ap.parse_args()

    payload = json.loads(Path(args.scores).read_text())
    splits = {s["fold"]: s for s in json.loads(Path(args.splits).read_text())}

    report = {"condition": payload["condition"], "config": payload["config"], "folds": []}
    all_eer, all_fnmr_1, all_fnmr_01 = [], [], []

    print("=" * 72)
    print(f"METRIK VERIFIKASI | kondisi: {payload['condition']}")
    print("=" * 72)

    for f in payload["folds"]:
        labels = np.array(f["labels"])
        dist = np.array(f["distances"])
        genuine = dist[labels == 1]
        impostor = dist[labels == 0]

        ths, fmr, fnmr = compute_det(genuine, impostor)
        eer, eer_th = eer_from_curve(fmr, fnmr, ths)
        fnmr1, fmr1_obs, th1 = at_fmr(fmr, fnmr, ths, 0.01)
        fnmr01, fmr01_obs, th01 = at_fmr(fmr, fnmr, ths, 0.001)
        a = auc(fmr, fnmr)

        # CI pada tingkat subjek: pisahkan id subjek untuk genuine dan impostor
        split = splits[f["fold"]]
        gen_pairs = split["genuine_test"]
        imp_pairs = split["impostor_test"]
        subj_gen = np.array([a_name.split("_")[0][1:] for a_name, b_name, _ in gen_pairs])
        subj_imp = np.array([a_name.split("_")[0][1:] for a_name, b_name, _ in imp_pairs])
        ci = (
            cluster_bootstrap_eer(genuine, impostor, subj_gen, subj_imp, n_boot=args.bootstrap)
            if args.bootstrap
            else None
        )

        print(f"\nfold {f['fold']}  (latih {f['n_train']}, uji {f['n_test']})")
        print(f"  pasangan genuine {len(genuine)}, impostor {len(impostor)}")
        print(f"  jarak genuine  median {np.median(genuine):.4f}  IQR {np.percentile(genuine,25):.4f}-{np.percentile(genuine,75):.4f}")
        print(f"  jarak impostor median {np.median(impostor):.4f}  IQR {np.percentile(impostor,25):.4f}-{np.percentile(impostor,75):.4f}")
        print(f"  EER      {eer*100:.2f}%  pada ambang {eer_th:.4f}" + (f"  CI95 [{ci[0]*100:.2f}, {ci[1]*100:.2f}]" if ci else ""))
        print(f"  FNMR@FMR=1%    {fnmr1*100:.2f}%  (FMR teramati {fmr1_obs*100:.2f}%, ambang {th1:.4f})")
        print(f"  FNMR@FMR=0.1%  {fnmr01*100:.2f}%  (FMR teramati {fmr01_obs*100:.2f}%, ambang {th01:.4f})")
        print(f"  ROC-AUC  {a:.4f}")
        print(f"  resolusi FMR terkecil teramati: {1/len(impostor):.2e}")

        all_eer.append(eer)
        all_fnmr_1.append(fnmr1)
        all_fnmr_01.append(fnmr01)
        report["folds"].append(
            {
                "fold": f["fold"],
                "eer": eer,
                "eer_threshold": eer_th,
                "eer_ci95": ci,
                "fnmr_at_fmr_1pct": fnmr1,
                "fnmr_at_fmr_01pct": fnmr01,
                "roc_auc": a,
                "n_genuine": int(len(genuine)),
                "n_impostor": int(len(impostor)),
                "median_genuine": float(np.median(genuine)),
                "median_impostor": float(np.median(impostor)),
            }
        )

    print("\n" + "-" * 72)
    print("RINGKASAN ANTAR LIPATAN (mean +- std pada tingkat lipatan)")
    print(f"  EER           {np.mean(all_eer)*100:.2f}% +- {np.std(all_eer)*100:.2f}%")
    print(f"  FNMR@FMR=1%   {np.mean(all_fnmr_1)*100:.2f}% +- {np.std(all_fnmr_1)*100:.2f}%")
    print(f"  FNMR@FMR=0.1% {np.mean(all_fnmr_01)*100:.2f}% +- {np.std(all_fnmr_01)*100:.2f}%")
    report["summary"] = {
        "eer_mean": float(np.mean(all_eer)),
        "eer_std": float(np.std(all_eer)),
        "fnmr_1_mean": float(np.mean(all_fnmr_1)),
        "fnmr_01_mean": float(np.mean(all_fnmr_01)),
        "n_folds": len(all_eer),
    }

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nLaporan disimpan: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
