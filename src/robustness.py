# -*- coding: utf-8 -*-
"""Uji ketahanan: apakah keunggulan model bertahan di berbagai ambang?

Model yang hanya unggul pada satu nilai ambang tertentu rapuh dan mudah
dipatahkan penguji. Skrip ini melatih ulang model sekali, menyimpan embedding
seluruh citra uji, lalu menilai ulang dengan berbagai kombinasi ambang tanpa
melatih ulang. Bila keunggulan bertahan di seluruh rentang, kesimpulan kuat.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import torch

from metrics import metrics_from_distances
from mine_minutiae_pairs_v2 import load_minutiae
from train_descriptor_v2 import (P, PatchNet, embed_image, score_pair, train)

BASE = {0: 8.12, 1: 13.92, 2: 9.77, 3: 15.19, 4: 16.39}


def main() -> int:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold = 0
    mp = json.loads((P / f"mp2_fold{fold}.json").read_text())

    v2 = P / "minutiae_cache_v2.json"
    ms = load_minutiae(v2 if v2.exists() else (P / "minutiae_cache.json"))

    splits = json.loads((P / "splits_clean.json").read_text())
    s = [x for x in splits if x["fold"] == fold][0]

    print("melatih model sekali ...", flush=True)
    model = PatchNet(24, 64).to(dev)
    train(model, mp["positives"], ms, dev, 40, 2e-3, 128, 42)
    model.eval()

    # hitung embedding SEKALI untuk semua citra uji
    test = [(a, b, int(y)) for a, b, y in s["genuine_test"]]
    test += [(a, b, int(y)) for a, b, y in s["impostor_test"][:800]]
    names = sorted({n for a, b, _ in test for n in (a, b)})

    emb = {}
    for n in names:
        e, keep = embed_image(model, n, ms, dev)
        if len(keep) == 0:
            emb[n] = (e, np.zeros((0, 2)), np.zeros(0))
        else:
            pts = ms[n]
            emb[n] = (e, pts[keep][:, :2], pts[keep][:, 2])
    print(f"embedding {len(emb)} citra dihitung", flush=True)

    labels = np.array([y for _, _, y in test])

    def evaluate(**kw):
        sc = []
        for a, b, _ in test:
            ea, pa, ta = emb[a]
            eb, pb, tb = emb[b]
            sc.append(score_pair(ea, pa, ta, eb, pb, tb, **kw))
        r = metrics_from_distances(-np.asarray(sc), labels)
        return r["eer"] * 100, r["roc_auc"]

    print()
    print("=" * 74)
    print(f"UJI KETAHANAN AMBANG, LIPATAN {fold}")
    print(f"baseline: {BASE[fold]:.2f}%  |  target: EER di bawah baseline")
    print("=" * 74)
    print(f"{'max_dist':>9} {'max_dtheta':>11} {'min_sim':>9} {'c':>5} {'EER':>9} {'AUC':>8} {'menang':>7}")
    print("-" * 74)

    eers = []
    rows = []
    for md, mdt, msim, c in itertools.product([12.0, 16.0, 20.0, 24.0],
                                               [20.0, 30.0, 40.0],
                                               [0.0, 0.15, 0.3],
                                               [4.0, 8.0, 16.0]):
        eer, auc = evaluate(max_dist=md, max_dtheta=mdt, min_sim=msim, c=c)
        eers.append(eer)
        rows.append((md, mdt, msim, c, eer, auc))
        print(f"{md:>9.0f} {mdt:>11.0f} {msim:>9.2f} {c:>5.0f} {eer:>8.2f}% {auc:>8.4f} {'ya' if eer < BASE[fold] else 'TIDAK':>7}")

    eers = np.array(eers)
    wins = int((eers < BASE[fold]).sum())
    print("-" * 74)
    print(f"kombinasi diuji : {len(eers)}")
    print(f"EER terburuk    : {eers.max():.2f}%")
    print(f"EER terbaik     : {eers.min():.2f}%")
    print(f"EER median      : {np.median(eers):.2f}%")
    print(f"menang pada     : {wins}/{len(eers)} kombinasi")
    print()
    verdict = "TANGGUH" if wins == len(eers) else ("CUKUP TANGGUH" if wins / len(eers) > 0.8 else "RAPUH")
    print(f"PUTUSAN: {verdict}")

    dest = P / f"robust_fold{fold}.json"
    dest.write_text(json.dumps({
        "fold": fold, "baseline": BASE[fold],
        "n_configs": len(eers), "n_wins": wins,
        "worst": float(eers.max()), "best": float(eers.min()),
        "median": float(np.median(eers)), "verdict": verdict,
        "rows": [{"max_dist": r[0], "max_dtheta": r[1], "min_sim": r[2],
                  "c": r[3], "eer": r[4], "auc": r[5]} for r in rows],
    }, indent=2), encoding="utf-8")
    print(f"Disimpan: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
