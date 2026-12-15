# -*- coding: utf-8 -*-
"""Statistik gabungan dengan bootstrap dua arah yang benar.

Kenapa perlu skrip tersendiri:

  Rata-rata dari lima EER lipatan memasang lima ambang berbeda, sehingga
  sedikit optimistis dan mengkuantisasi galat dalam langkah 1,25 poin. Angka
  yang lebih jujur adalah EER gabungan dari seluruh pasangan di luar lipatan.

  Bootstrap yang benar untuk data ini harus meresampel SUBJEK, bukan pasangan,
  karena pasangan dari subjek yang sama tidak saling bebas. Selain itu, untuk
  pasangan impostor yang melibatkan dua subjek, bobotnya adalah hasil kali
  bobot kedua subjek. Meresampel hanya subjek pertama, seperti pada versi
  sebelumnya, mengecilkan ragam dan membuat selang kepercayaan terlalu sempit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

P = Path("E:/datasets/fingerprint/processed")


def eer_from_scores(scores, labels, weights=None):
    """EER berbobot dari skor kemiripan (besar berarti mirip)."""
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    w = np.ones_like(s) if weights is None else np.asarray(weights, float)

    g, i = y == 1, y == 0
    if g.sum() == 0 or i.sum() == 0:
        return np.nan

    # ambang menurun: kemiripan di atas ambang dianggap diterima
    ths = np.unique(s)[::-1]
    ws, wg, wi = w.sum(), w[g].sum(), w[i].sum()
    # distribusi kumulatif berbobot
    order = np.argsort(-s)
    s_sorted, y_sorted, w_sorted = s[order], y[order], w[order]
    cum_g = np.cumsum(w_sorted * (y_sorted == 1)) / max(wg, 1e-12)
    cum_i = np.cumsum(w_sorted * (y_sorted == 0)) / max(wi, 1e-12)
    fnmr = 1.0 - cum_g          # genuine yang ditolak
    fmr = cum_i                 # impostor yang diterima
    d = fmr - fnmr
    sc = np.where(np.diff(np.sign(d)) != 0)[0]
    if len(sc):
        k = sc[0]
        denom = d[k] - d[k + 1]
        t = 0.0 if abs(denom) < 1e-12 else d[k] / denom
        return float(fmr[k] + t * (fmr[k + 1] - fmr[k]))
    k = int(np.argmin(np.abs(d)))
    return float((fmr[k] + fnmr[k]) / 2)


def auc_from_scores(scores, labels, weights=None):
    """ROC-AUC berbobot untuk skor kemiripan (besar berarti mirip).

    Menghitung peluang bahwa pasangan genuine memperoleh skor lebih tinggi
    daripada pasangan impostor. Perbandingan harus dilakukan pada arah skor
    kemiripan, bukan jarak, sehingga penelusuran dilakukan dari impostor
    terhadap genuine yang skornya LEBIH RENDAH.
    """
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    w = np.ones_like(s) if weights is None else np.asarray(weights, float)
    g, i = y == 1, y == 0
    if g.sum() == 0 or i.sum() == 0:
        return np.nan

    sg, wg = s[g], w[g]
    si, wi = s[i], w[i]
    order = np.argsort(sg)
    sg_s, wg_s = sg[order], wg[order]
    cw = np.cumsum(wg_s)
    tot = cw[-1]

    # berapa bobot genuine yang skornya di ATAS tiap impostor
    left = np.searchsorted(sg_s, si, side="left")
    right = np.searchsorted(sg_s, si, side="right")
    cw_left = np.where(left > 0, cw[np.clip(left - 1, 0, len(cw) - 1)], 0.0)
    cw_right = np.where(right > 0, cw[np.clip(right - 1, 0, len(cw) - 1)], 0.0)

    # genuine di atas impostor + setengah yang seri
    above = tot - cw_right
    ties = cw_right - cw_left
    return float(np.sum(wi * (above + 0.5 * ties)) / (tot * wi.sum()))


def load_run(prefix: str):
    """Gabungkan skor lima lipatan, sertakan identitas subjek tiap pasangan."""
    scores, labels, sa, sb = [], [], [], []
    splits = json.loads((P / "splits_clean.json").read_text())
    used = []
    for f in range(5):
        fn = P / f"{prefix}_fold{f}.json"
        if not fn.exists():
            continue
        d = json.loads(fn.read_text())
        sp = [x for x in splits if x["fold"] == f][0]
        pairs = [(a, b, int(y)) for a, b, y in sp["genuine_test"]]
        pairs += [(a, b, int(y)) for a, b, y in sp["impostor_test"]]
        if len(pairs) != len(d["scores"]):
            # skor lebih pendek bila ada pasangan yang gagal dinilai
            pairs = pairs[: len(d["scores"])]
        used.append(f)
        for (a, b, y), s in zip(pairs, d["scores"]):
            scores.append(float(s))
            labels.append(y)
            sa.append(a.split("_")[0][1:])
            sb.append(b.split("_")[0][1:])
    return (np.array(scores), np.array(labels), np.array(sa), np.array(sb), used)


def twoway_bootstrap(scores, labels, sa, sb, n_boot=10000, seed=0):
    """Bootstrap dua arah pada tingkat subjek."""
    subs = sorted(set(sa) | set(sb))
    idx = {s: i for i, s in enumerate(subs)}
    ia = np.array([idx[s] for s in sa])
    ib = np.array([idx[s] for s in sb])
    n = len(subs)
    rng = np.random.default_rng(seed)

    eers = np.empty(n_boot)
    for b in range(n_boot):
        m = rng.multinomial(n, np.ones(n) / n).astype(float)
        w = m[ia] * m[ib]
        eers[b] = eer_from_scores(scores, labels, w)
    return eers


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="desc2")
    ap.add_argument("--baseline", default="bfair")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    sm, lm, am, bm, folds_m = load_run(args.model)
    sb_, lb, ab_, bb, folds_b = load_run(args.baseline)

    print("=" * 70)
    print("STATISTIK GABUNGAN DI LUAR LIPATAN")
    print("=" * 70)
    print(f"lipatan model    : {folds_m}")
    print(f"lipatan baseline : {folds_b}")
    print(f"pasangan model   : {len(sm)} ({int(lm.sum())} genuine, {int((lm==0).sum())} impostor)")

    eer_m = eer_from_scores(sm, lm)
    auc_m = auc_from_scores(sm, lm)
    eer_b = eer_from_scores(sb_, lb)
    auc_b = auc_from_scores(sb_, lb)

    print()
    print(f"{'':<22}{'EER gabungan':>15}{'ROC-AUC':>12}")
    print("-" * 70)
    print(f"{'model':<22}{eer_m*100:>14.2f}%{auc_m:>12.4f}")
    print(f"{'baseline diperbaiki':<22}{eer_b*100:>14.2f}%{auc_b:>12.4f}")
    print(f"{'selisih':<22}{(eer_b-eer_m)*100:>+14.2f} poin")

    # bootstrap dua arah, pakai undian yang sama untuk kedua model
    print()
    print(f"bootstrap dua arah ({args.n_boot} undian, 50 subjek) ...", flush=True)
    subs_m = sorted(set(am) | set(bm) | set(ab_) | set(bb))
    idx = {s: i for i, s in enumerate(subs_m)}
    n = len(subs_m)
    rng = np.random.default_rng(7)

    # Model dan baseline dapat memiliki jumlah pasangan berbeda karena pasangan
    # yang citranya tidak lengkap dibuang. Bobot harus dibangun terpisah untuk
    # masing-masing, bukan memakai satu vektor untuk keduanya.
    def weights(da, db, w):
        ia = np.array([idx[s] for s in da])
        ib = np.array([idx[s] for s in db])
        return w[ia] * w[ib]

    diffs = np.empty(args.n_boot)
    eers_m = np.empty(args.n_boot)
    eers_b = np.empty(args.n_boot)
    for k in range(args.n_boot):
        w = rng.multinomial(n, np.ones(n) / n).astype(float)
        eers_m[k] = eer_from_scores(sm, lm, weights(am, bm, w))
        eers_b[k] = eer_from_scores(sb_, lb, weights(ab_, bb, w))
        diffs[k] = eers_b[k] - eers_m[k]

    ci_m = np.percentile(eers_m * 100, [2.5, 97.5])
    ci_b = np.percentile(eers_b * 100, [2.5, 97.5])
    ci_d = np.percentile(diffs * 100, [2.5, 97.5])
    p = (1 + int((diffs <= 0).sum())) / (args.n_boot + 1)

    print()
    print(f"{'':<22}{'EER':>9}{'CI95 bawah':>13}{'CI95 atas':>12}")
    print("-" * 70)
    print(f"{'model':<22}{eer_m*100:>8.2f}%{ci_m[0]:>12.2f}%{ci_m[1]:>11.2f}%")
    print(f"{'baseline diperbaiki':<22}{eer_b*100:>8.2f}%{ci_b[0]:>12.2f}%{ci_b[1]:>11.2f}%")
    print()
    print(f"selisih (baseline - model): {(eer_b-eer_m)*100:+.2f} poin")
    print(f"CI95 selisih              : [{ci_d[0]:+.2f}, {ci_d[1]:+.2f}] poin")
    print(f"p (bootstrap dua arah)    : {p:.4f}")
    print(f"undian yang membalik      : {int((diffs<=0).sum())} / {args.n_boot}")

    out = {
        "model": args.model, "baseline": args.baseline,
        "n_pairs": int(len(sm)), "n_genuine": int(lm.sum()),
        "pooled_eer_model": float(eer_m), "pooled_auc_model": float(auc_m),
        "pooled_eer_baseline": float(eer_b), "pooled_auc_baseline": float(auc_b),
        "ci95_model": [float(ci_m[0]), float(ci_m[1])],
        "ci95_baseline": [float(ci_b[0]), float(ci_b[1])],
        "delta_pp": float((eer_b - eer_m) * 100),
        "ci95_delta_pp": [float(ci_d[0]), float(ci_d[1])],
        "p_value": float(p),
        "n_boot": args.n_boot,
    }
    dest = P / "stats_pooled.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDisimpan: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
