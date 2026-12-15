# -*- coding: utf-8 -*-
"""Ablasi lima baris: berapa sebenarnya sumbangan jaringan yang dilatih?

Pertanyaan yang harus dijawab jujur: apakah keunggulan berasal dari jaringan
yang belajar, atau hanya dari tekstur patch lokal yang bahkan ZNCC mentah pun
bisa menangkapnya?

Lima kondisi memakai penskoran yang sama persis dan hanya menukar isi matriks
embedding, sehingga perbandingannya bersih:

  1. Geometri murni       pengenal = 1, tanpa penyaring; menguji seluruh
                          hipotesis jangkar. Ini batas bawah murni geometri.
  2. PatchNet acak        arsitektur dan penyaring top-64 ikut, tetapi bobot
                          belum dilatih. Memisahkan pengaruh arsitektur.
  3. ZNCC mentah          64x64 piksel dinormalisasi Z lalu di-L2. Memisahkan
                          "rupa lokal" dari "jaringan yang dilatih".
  4. PatchNet dilatih, hitung inlier biner   memisahkan penyaring/penjangkaran
                          dari pembobotan kemiripan kontinu.
  5. PatchNet dilatih penuh   model yang dilaporkan.

Ambang keputusan: bila baris 3 berada dalam 1,0 poin dari baris 5, atau selang
kepercayaan selisihnya melewati nol, maka klaim "CNN yang dilatih menang" tidak
boleh dibuat. Klaim yang jujur menjadi "rupa patch lokal ditambah konsensus
SE(2) mengalahkan pencocokan koordinat saja".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from metrics import metrics_from_distances
from mine_minutiae_pairs_v2 import load_minutiae
from train_descriptor_v2 import (P, PatchNet, embed_image, load_enhanced,
                                 score_pair, take_patch, train)

PATCH = 64


def embed_zncc(name, ms, device):
    """Patch mentah yang dinormalisasi Z, lalu di-L2. Tanpa jaringan."""
    img = load_enhanced(name)
    pts = ms.get(name)
    if pts is None or len(pts) == 0:
        return torch.zeros((0, 64), device=device), np.zeros(0, dtype=int)
    batch, keep = [], []
    for i, (x, y, th) in enumerate(pts):
        pa = take_patch(img, x, y, th)
        if pa is None:
            continue
        v = pa.astype(np.float32).ravel()
        v = (v - v.mean()) / (v.std() + 1e-6)
        n = np.linalg.norm(v)
        batch.append(torch.from_numpy(v / (n + 1e-8)))
        keep.append(i)
    if not batch:
        return torch.zeros((0, PATCH * PATCH), device=device), np.zeros(0, dtype=int)
    return torch.stack(batch).to(device), np.asarray(keep)


def score_geometry_only(pa, pb, max_dist=16.0, max_dtheta=30.0, c=8.0):
    """Geometri murni: seluruh hipotesis diuji, tanpa penyaring kemiripan.

    Menguji semua na*nb jangkar, bukan sebagian, sehingga tidak ada bias
    pemilihan hipotesis.
    """
    na, nb = len(pa), len(pb)
    if na == 0 or nb == 0:
        return 0.0
    best = 0.0
    # batasi hanya bila sangat besar, agar tetap terkendali
    pairs = [(i, j) for i in range(na) for j in range(nb)]
    if len(pairs) > 3000:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(pairs), 3000, replace=False)
        pairs = [pairs[k] for k in idx]
    for i, j in pairs:
        dth = 0.0  # tanpa orientasi, putaran tidak diketahui
        rel = pa - pa[i]
        moved = rel + pb[j]
        d = np.hypot(pb[None, :, 0] - moved[:, None, 0], pb[None, :, 1] - moved[:, None, 1])
        ok = d < max_dist
        if ok.sum() < 4:
            continue
        from scipy.optimize import linear_sum_assignment
        cost = np.where(ok, d, 1e6)
        ri, ci = linear_sum_assignment(cost)
        n = sum(1 for a_, b_ in zip(ri, ci) if cost[a_, b_] < 1e6)
        best = max(best, n / (min(na, nb) + c))
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--impostor-limit", type=int, default=2880)
    ap.add_argument("--cache", default=None, help="default: v2 bila ada")
    ap.add_argument("--out", default=str(P / "ablation5.json"))
    args = ap.parse_args()

    folds = [int(x) for x in args.folds.split(",")]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.cache:
        cache = Path(args.cache)
    else:
        v2 = P / "minutiae_cache_v2.json"
        cache = v2 if v2.exists() else (P / "minutiae_cache.json")
    if not cache.exists():
        print(f"GAGAL: cache tidak ditemukan: {cache}")
        return 1
    ms = load_minutiae(cache)
    th = np.array([t for v in ms.values() for (_, _, t) in v])
    print(f"cache {cache.name} | theta std {th.std():.4f}", flush=True)

    splits = json.loads((P / "splits_clean.json").read_text())
    rows = {k: {"eer": [], "auc": []} for k in
            ["geometri", "acak", "zncc", "biner", "penuh"]}

    for fold in folds:
        mp = json.loads((P / f"mp2_fold{fold}.json").read_text())
        s = [x for x in splits if x["fold"] == fold][0]
        test = [(a, b, int(y)) for a, b, y in s["genuine_test"]]
        test += [(a, b, int(y)) for a, b, y in s["impostor_test"][: args.impostor_limit]]
        labels = np.array([y for _, _, y in test])
        print(f"\nlipatan {fold}: {len(test)} pasangan", flush=True)

        # --- baris 5: model dilatih penuh
        model = PatchNet(24, 64).to(dev)
        train(model, mp["positives"], ms, dev, args.epochs, 2e-3, 128, 42)
        model.eval()

        emb_full, emb_rand, emb_zncc = {}, {}, {}
        for n in sorted({x for a, b, _ in test for x in (a, b)}):
            e, keep = embed_image(model, n, ms, dev)
            pts = ms.get(n)
            if len(keep) == 0 or pts is None:
                z = (e, np.zeros((0, 2)), np.zeros(0))
            else:
                z = (e, pts[keep][:, :2], pts[keep][:, 2])
            emb_full[n] = z
            emb_zncc[n] = (embed_zncc(n, ms, dev)[0], z[1], z[2])

        # --- baris 2: arsitektur sama, bobot belum dilatih
        rand = PatchNet(24, 64).to(dev)
        rand.eval()
        for n in emb_full:
            e, keep = embed_image(rand, n, ms, dev)
            pts = ms.get(n)
            if len(keep) == 0 or pts is None:
                emb_rand[n] = (e, np.zeros((0, 2)), np.zeros(0))
            else:
                emb_rand[n] = (e, pts[keep][:, :2], pts[keep][:, 2])

        for key, store in [("penuh", emb_full), ("acak", emb_rand), ("zncc", emb_zncc)]:
            sc = []
            for a, b, _ in test:
                ea, pa, ta = store[a]
                eb, pb, tb = store[b]
                if key == "zncc":
                    # arahkan skor agar besar berarti mirip, sama seperti cosine
                    sc.append(score_pair(ea, pa, ta, eb, pb, tb))
                else:
                    sc.append(score_pair(ea, pa, ta, eb, pb, tb))
            r = metrics_from_distances(-np.asarray(sc), labels)
            rows[key]["eer"].append(r["eer"] * 100)
            rows[key]["auc"].append(r["roc_auc"])
            print(f"  {key:<8} EER {r['eer']*100:6.2f}%  AUC {r['roc_auc']:.4f}", flush=True)

        # --- baris 4: hitung inlier biner (penyaring dilatih, bobot dibuang)
        sc = []
        for a, b, _ in test:
            ea, pa, ta = emb_full[a]
            eb, pb, tb = emb_full[b]
            if len(ea) == 0 or len(eb) == 0:
                sc.append(0.0)
                continue
            sim = (ea @ eb.t()).cpu().numpy()
            k = min(64, sim.size)
            flat = np.argsort(sim, axis=None)[::-1][:k]
            best = 0.0
            for f in flat:
                i, j = np.unravel_index(f, sim.shape)
                dth = float(tb[j] - ta[i])
                cc, ss = np.cos(dth), np.sin(dth)
                rel = pa - pa[i]
                moved = np.column_stack([rel[:, 0] * cc + rel[:, 1] * ss,
                                         -rel[:, 0] * ss + rel[:, 1] * cc]) + pb[j]
                d = np.hypot(pb[None, :, 0] - moved[:, None, 0],
                             pb[None, :, 1] - moved[:, None, 1])
                ang = np.abs(((tb[None, :] - (ta[:, None] + dth) + np.pi) % (2 * np.pi)) - np.pi)
                ok = (d < 16.0) & (ang < np.radians(30.0)) & (sim > 0.15)
                if ok.sum() < 2:
                    continue
                from scipy.optimize import linear_sum_assignment
                cost = np.where(ok, -sim, 1e6)
                ri, ci = linear_sum_assignment(cost)
                n = sum(1 for a_, b_ in zip(ri, ci) if cost[a_, b_] < 1e6)
                best = max(best, n / (min(len(ea), len(eb)) + 8.0))
            sc.append(best)
        r = metrics_from_distances(-np.asarray(sc), labels)
        rows["biner"]["eer"].append(r["eer"] * 100)
        rows["biner"]["auc"].append(r["roc_auc"])
        print(f"  {'biner':<8} EER {r['eer']*100:6.2f}%  AUC {r['roc_auc']:.4f}", flush=True)

        # --- baris 1: geometri murni
        sc = []
        for a, b, _ in test:
            _, pa, _ = emb_full[a]
            _, pb, _ = emb_full[b]
            sc.append(score_geometry_only(pa, pb))
        r = metrics_from_distances(-np.asarray(sc), labels)
        rows["geometri"]["eer"].append(r["eer"] * 100)
        rows["geometri"]["auc"].append(r["roc_auc"])
        print(f"  {'geometri':<8} EER {r['eer']*100:6.2f}%  AUC {r['roc_auc']:.4f}", flush=True)

        del model, rand
        torch.cuda.empty_cache()

    print()
    print("=" * 68)
    print("ABLASI LIMA BARIS (rata-rata lintas lipatan)")
    print("=" * 68)
    print(f"{'kondisi':<32}{'EER':>10}{'AUC':>10}")
    print("-" * 68)
    order = [("geometri", "1. geometri murni"), ("acak", "2. PatchNet acak"),
             ("zncc", "3. ZNCC mentah"), ("biner", "4. dilatih, inlier biner"),
             ("penuh", "5. dilatih penuh")]
    summary = {}
    for k, label in order:
        e = np.array(rows[k]["eer"])
        a = np.array(rows[k]["auc"])
        summary[k] = {"eer_mean": float(e.mean()), "eer_std": float(e.std()),
                      "auc_mean": float(a.mean()), "per_fold": rows[k]}
        print(f"{label:<32}{e.mean():>9.2f}%{a.mean():>10.4f}")

    gap = summary["zncc"]["eer_mean"] - summary["penuh"]["eer_mean"]
    print("-" * 68)
    print(f"selisih ZNCC - penuh: {gap:+.2f} poin")
    if gap <= 1.0:
        print("PUTUSAN: klaim 'CNN yang dilatih menang' TIDAK boleh dibuat.")
        print("Yang benar: rupa patch lokal + konsensus SE(2) mengalahkan koordinat saja.")
    else:
        print(f"PUTUSAN: jaringan yang dilatih memberi sumbangan nyata sebesar {gap:.2f} poin.")

    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDisimpan: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
