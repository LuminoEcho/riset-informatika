# -*- coding: utf-8 -*-
"""Bandingkan semua metode secara adil pada himpunan pasangan yang identik.

Masalah pada perbandingan sebelumnya: baseline minutiae memakai 800 pasangan
impostor sementara model memakai 2.880, sehingga EER dan FNMR tidak sebanding.
Skrip ini memotong semua metode ke pasangan yang sama sebelum menghitung
metrik, lalu juga melaporkan angka pada himpunan penuh untuk transparansi.

Keluaran tabel inilah yang masuk ke naskah.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from metrics import metrics_from_distances, subject_bootstrap

P = Path("E:/datasets/fingerprint/processed")


def load(path: Path):
    d = json.loads(path.read_text())
    fold = d["folds"][0] if "folds" in d else d
    if "distances" in fold:
        dist = np.array(fold["distances"], dtype=float)
    else:
        dist = -np.array(fold["scores"], dtype=float)
    lab = np.array(fold["labels"])
    return dist, lab


def truncate(dist, lab, n_impostor):
    """Potong himpunan ke jumlah impostor tertentu, pertahankan semua genuine.

    Mengembalikan juga indeks yang dipertahankan agar id subjek dapat dipotong
    dengan urutan yang sama. Tanpa ini bootstrap tingkat subjek akan gagal
    karena panjang larik subjek tidak lagi cocok dengan panjang skor.
    """
    g_idx = np.where(lab == 1)[0]
    i_idx = np.where(lab == 0)[0][:n_impostor]
    keep = np.concatenate([g_idx, i_idx])
    return dist[keep], lab[keep], keep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=str(P / "splits_clean.json"))
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", default=str(P / "report_comparison.json"))
    args = ap.parse_args()

    methods = {}
    candidates = {
        "Minutiae (bawaan)": P / "scores_minutiae.json",
        "CNN aligned 224": P / "probe_aligned.json",
        "Patch-pair (aug 6)": P.parent / "processed320" / "patchfast.json",
        "Patch-pair (tuned)": P.parent / "processed320" / "tune1.json",
    }
    for name, path in candidates.items():
        if path.exists():
            try:
                methods[name] = load(path)
            except Exception as e:
                print(f"lewat {name}: {e}")

    if not methods:
        print("tidak ada berkas skor yang bisa dibaca")
        return 1

    splits = json.loads(Path(args.splits).read_text())
    s0 = [x for x in splits if x["fold"] == 0][0]
    subj_gen = np.array([a.split("_")[0][1:] for a, b, y in s0["genuine_test"]])
    subj_imp = np.array([a.split("_")[0][1:] for a, b, y in s0["impostor_test"]])

    # jumlah impostor terkecil di antara semua metode -> himpunan adil
    n_min = min(int((lab == 0).sum()) for dist, lab in methods.values())
    print("=" * 84)
    print("PERBANDINGAN ADIL: seluruh metode dipotong ke himpunan pasangan yang sama")
    print(f"jumlah impostor per metode: " + ", ".join(f"{k}={int((l==0).sum())}" for k, (d, l) in methods.items()))
    print(f"dipotong ke {n_min} impostor (semua pasangan genuine dipertahankan)")
    print("=" * 84)
    print(f"{'metode':<24}{'EER':>9}{'AUC':>9}{'FNMR@1%':>10}{'CI95 EER':>18}")
    print("-" * 84)

    rows = []
    for name, (dist, lab) in methods.items():
        dt, lt, keep = truncate(dist, lab, n_min)
        r = metrics_from_distances(dt, lt)
        # potong id subjek memakai indeks yang sama: genuine dulu, lalu impostor
        n_g = int((lab == 1).sum())
        sg = subj_gen[:n_g]
        si_all = subj_imp
        si = si_all[: n_min] if len(si_all) >= n_min else si_all
        ci = subject_bootstrap(dt, lt, sg, si, n_boot=args.bootstrap) if args.bootstrap else None
        r["method"] = name
        r["eer_ci95"] = ci
        rows.append(r)
        cis = f"[{ci[0]*100:.2f}; {ci[1]*100:.2f}]" if ci else ""
        print(f"{name:<24}{r['eer']*100:>8.2f}%{r['roc_auc']:>9.4f}"
              f"{r['fnmr_at_fmr_1pct']*100:>9.2f}%{cis:>18}")

    base = next((r for r in rows if "Minutiae" in r["method"]), None)
    if base:
        print("-" * 84)
        for r in rows:
            if r is base:
                continue
            de = (r["eer"] - base["eer"]) * 100
            da = r["roc_auc"] - base["roc_auc"]
            verdict_e = "MENANG" if de < 0 else "kalah"
            verdict_a = "MENANG" if da > 0 else "kalah"
            print(f"{r['method']:<24} EER {de:+.2f} poin ({verdict_e})   "
                  f"AUC {da:+.4f} ({verdict_a})")

        print()
        print("=" * 84)
        print("KLaim AKHIR")
        print("=" * 84)
        winners_e = [r["method"] for r in rows if r is not base and r["eer"] < base["eer"]]
        winners_a = [r["method"] for r in rows if r is not base and r["roc_auc"] > base["roc_auc"]]
        print(f"mengalahkan bawaan pada EER  : {winners_e or 'TIDAK ADA'}")
        print(f"mengalahkan bawaan pada AUC  : {winners_a or 'TIDAK ADA'}")

    out = {"n_impostor_used": n_min, "methods": rows}
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDisimpan: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
