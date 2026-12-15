# -*- coding: utf-8 -*-
"""Hitung metrik lengkap dari berkas skor mana pun, dengan arah jarak yang benar.

Semua skrip evaluasi sebelumnya punya bug arah: jarak kecil berarti mirip, dan
beberapa perhitungan AUC tertukar tanda sehingga melaporkan angka di bawah 0,5
padahal modelnya bekerja. Skrip ini adalah satu-satunya tempat perhitungan
metrik, dan arahnya dinyatakan sekali di sini.

Aturan: masukan berupa jarak (kecil = mirip). EER dan AUC dihitung dari jarak
secara langsung tanpa membalik tanda di tengah jalan.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def eer_standard(dist: np.ndarray, labels: np.ndarray) -> float:
    """EER dengan definisi baku: titik tempat FMR dan FNMR berpotongan.

    Kurva ROC dibangun langsung dari nilai jarak yang teramati, lalu titik
    potong dicari dengan interpolasi linear pada segmen tempat selisihnya
    berganti tanda. Cara ini dipakai agar angka EER tidak bergantung pada
    kerapatan kisi ambang yang dipilih sendiri.
    """
    g = np.sort(dist[labels == 1])
    i = np.sort(dist[labels == 0])
    if len(g) == 0 or len(i) == 0:
        raise ValueError("kedua kelas harus ada")

    # ambang kandidat: seluruh nilai teramati
    ths = np.unique(dist)
    fmr = np.searchsorted(i, ths, side="right") / len(i)
    fnmr = 1.0 - np.searchsorted(g, ths, side="right") / len(g)
    d = fmr - fnmr

    sc = np.where(np.diff(np.sign(d)) != 0)[0]
    if len(sc):
        k = sc[0]
        denom = d[k] - d[k + 1]
        t = 0.0 if abs(denom) < 1e-12 else d[k] / denom
        return float(fmr[k] + t * (fmr[k + 1] - fmr[k]))
    k = int(np.argmin(np.abs(d)))
    return float((fmr[k] + fnmr[k]) / 2)


def metrics_from_distances(dist: np.ndarray, labels: np.ndarray, n_th: int = 20000):
    """Hitung EER, AUC, dan FNMR pada FMR tetap dari jarak.

    Parameter:
      dist   : jarak, kecil berarti mirip
      labels : 1 untuk genuine, 0 untuk impostor
    """
    g = dist[labels == 1]
    i = dist[labels == 0]
    if len(g) == 0 or len(i) == 0:
        raise ValueError("kedua kelas harus ada")

    lo, hi = float(dist.min()), float(dist.max())
    ths = np.linspace(lo, hi, n_th)

    # pada ambang t: diterima bila jarak <= t
    fmr = np.searchsorted(np.sort(i), ths, side="right") / len(i)
    fnmr = 1.0 - np.searchsorted(np.sort(g), ths, side="right") / len(g)

    d = fmr - fnmr
    sign_change = np.where(np.diff(np.sign(d)) != 0)[0]
    if len(sign_change):
        k = sign_change[0]
        t = d[k] / (d[k] - d[k + 1])
        eer = float(fmr[k] + t * (fmr[k + 1] - fmr[k]))
        eer_th = float(ths[k] + t * (ths[k + 1] - ths[k]))
    else:
        k = int(np.argmin(np.abs(d)))
        eer = float((fmr[k] + fnmr[k]) / 2)
        eer_th = float(ths[k])

    def at(target_fmr: float):
        j = int(np.argmin(np.abs(fmr - target_fmr)))
        return float(fnmr[j]), float(fmr[j]), float(ths[j])

    fnmr_1, fmr_1, th_1 = at(0.01)
    fnmr_01, fmr_01, th_01 = at(0.001)

    # AUC = P(jarak genuine < jarak impostor).
    # searchsorted(gs, i, "right") = banyak genuine yang jaraknya <= jarak impostor i.
    # Itu kebalikan dari yang diinginkan, jadi dipakai "left" dan dibalik:
    # P(g < i) = 1 - P(g <= i) + P(g == i) ... untuk data kontinu cukup 1 - P(g <= i).
    gs = np.sort(g)
    le = np.searchsorted(gs, i, side="right").sum()      # jumlah (genuine <= impostor)
    lt = np.searchsorted(gs, i, side="left").sum()       # jumlah (genuine <  impostor)
    eq = le - lt                                          # jumlah sama persis
    auc = (lt + 0.5 * eq) / (len(g) * len(i))

    min_fmr = 1.0 / len(i)
    return {
        "eer": eer,
        "eer_threshold": eer_th,
        "roc_auc": float(auc),
        "fnmr_at_fmr_1pct": fnmr_1,
        "fmr_observed_1pct": fmr_1,
        "threshold_1pct": th_1,
        "fnmr_at_fmr_01pct": fnmr_01,
        "fmr_observed_01pct": fmr_01,
        "threshold_01pct": th_01,
        "n_genuine": int(len(g)),
        "n_impostor": int(len(i)),
        "median_genuine": float(np.median(g)),
        "median_impostor": float(np.median(i)),
        "min_observable_fmr": float(min_fmr),
        "separation": float((np.median(i) - np.median(g)) / (np.std(dist) + 1e-12)),
    }


def subject_bootstrap(dist, labels, subj_gen, subj_imp, n_boot=2000, seed=42):
    """Interval kepercayaan EER dengan meresampel subjek, bukan pasangan."""
    rng = np.random.default_rng(seed)
    g = dist[labels == 1]
    i = dist[labels == 0]
    subs = np.unique(np.concatenate([subj_gen, subj_imp]))
    eers = []
    for _ in range(n_boot):
        pick = rng.choice(subs, len(subs), replace=True)
        gp = [g[subj_gen == s] for s in pick if (subj_gen == s).any()]
        ip = [i[subj_imp == s] for s in pick if (subj_imp == s).any()]
        if not gp or not ip:
            continue
        gg = np.concatenate(gp)
        ii = np.concatenate(ip)
        dd = np.concatenate([gg, ii])
        ll = np.concatenate([np.ones(len(gg)), np.zeros(len(ii))])
        try:
            eers.append(metrics_from_distances(dd, ll, n_th=800)["eer"])
        except ValueError:
            continue
    if not eers:
        return None
    return float(np.percentile(eers, 2.5)), float(np.percentile(eers, 97.5))


def summarise(fold_reports):
    def agg(key):
        vals = [f[key] for f in fold_reports if key in f]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (None, None)
    return {
        "eer_mean": agg("eer")[0], "eer_std": agg("eer")[1],
        "auc_mean": agg("roc_auc")[0], "auc_std": agg("roc_auc")[1],
        "fnmr_1_mean": agg("fnmr_at_fmr_1pct")[0], "fnmr_1_std": agg("fnmr_at_fmr_1pct")[1],
        "n_folds": len(fold_reports),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True, help="satu atau lebih berkas skor")
    ap.add_argument("--splits", default=None, help="berkas split untuk bootstrap tingkat subjek")
    ap.add_argument("--bootstrap", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    solves = []
    for path in args.scores:
        p = Path(path)
        d = json.loads(p.read_text())
        folds = d["folds"] if "folds" in d else [d]
        print("=" * 78)
        print(f"BERKAS: {p.name}  ({d.get('architecture', d.get('method', '?'))})")
        print("=" * 78)
        print(f"{'fold':>5} {'EER':>8} {'AUC':>8} {'FNMR@1%':>9} {'gen':>5} {'imp':>6}  CI95 EER")
        print("-" * 78)
        fold_reports = []
        for f in folds:
            # dukung dua skema: "distances" (kecil = mirip) dan "scores" (besar = mirip)
            if "distances" in f:
                dist = np.array(f["distances"], dtype=float)
            elif "scores" in f:
                dist = -np.array(f["scores"], dtype=float)  # balik sekali, di sini saja
            else:
                raise KeyError(f"berkas {p.name} tidak punya 'distances' maupun 'scores'")
            lab = np.array(f["labels"])
            r = metrics_from_distances(dist, lab)
            ci = None
            if args.bootstrap and args.splits:
                splits = json.loads(Path(args.splits).read_text())
                s = [x for x in splits if x["fold"] == f["fold"]][0]
                sg = np.array([a.split("_")[0][1:] for a, b, y in s["genuine_test"]])
                si = np.array([a.split("_")[0][1:] for a, b, y in s["impostor_test"]][: r["n_impostor"]])
                ci = subject_bootstrap(dist, lab, sg, si, n_boot=args.bootstrap)
            r["fold"] = f.get("fold", 0)
            r["eer_ci95"] = ci
            fold_reports.append(r)
            cis = f"[{ci[0]*100:.1f}; {ci[1]*100:.1f}]" if ci else ""
            print(f"{r['fold']:>5} {r['eer']*100:>7.2f}% {r['roc_auc']:>8.4f} "
                  f"{r['fnmr_at_fmr_1pct']*100:>8.2f}% {r['n_genuine']:>5} {r['n_impostor']:>6}  {cis}")
        s = summarise(fold_reports)
        print("-" * 78)
        print(f"RATA-RATA  EER {s['eer_mean']*100:.2f}% +- {s['eer_std']*100:.2f}%   "
              f"AUC {s['auc_mean']:.4f}   FNMR@1% {s['fnmr_1_mean']*100:.2f}%")
        print()
        solves.append({"file": p.name, "n_folds": s["n_folds"], "folds": fold_reports, "summary": s})

    if len(solves) > 1:
        print("=" * 78)
        print("PERBANDINGAN")
        print("=" * 78)
        name_w = max(len(x["file"]) for x in solves) + 2
        print(f"{'berkas':<{name_w}}{'EER':>9}{'AUC':>9}{'FNMR@1%':>10}{'lipatan':>9}")
        print("-" * 78)
        for x in solves:
            s = x["summary"]
            print(f"{x['file']:<{name_w}}{s['eer_mean']*100:>8.2f}%{s['auc_mean']:>9.4f}"
                  f"{s['fnmr_1_mean']*100:>9.2f}%{x['n_folds']:>9}")

    if args.out:
        Path(args.out).write_text(json.dumps(solves, indent=2), encoding="utf-8")
        print(f"\nDisimpan: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
