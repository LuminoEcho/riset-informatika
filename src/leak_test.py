# -*- coding: utf-8 -*-
"""Uji kebocoran: pastikan skor tinggi berasal dari identitas, bukan artefak.

Tiga uji yang saling melengkapi:

  UJI 1  Kebalikan. Pasangan genuine seharusnya mendapat skor tinggi tanpa
         memandang urutan citra. Bila skor bergantung pada urutan, ada cacat.

  UJI 2  Negatif sulit. Jari berbeda pada subjek yang SAMA (misal telunjuk
         kiri lawan telunjuk kanan orang yang sama) harus mendapat skor rendah.
         Model yang hanya menghafal "subjek" akan gagal di sini, sedangkan
         model yang benar-benar membandingkan pola lokal akan lolos.

  UJI 3  Kendali acak. Pasangan acak antar subjek berbeda harus mendapat skor
         jauh lebih rendah daripada pasangan genuine. Bila tidak, penskoran
         memberi nilai tinggi pada apa pun.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_descriptor_v2 import (P, PatchNet, embed_image, load_enhanced,
                                 score_pair)
from mine_minutiae_pairs_v2 import load_minutiae
from metrics import metrics_from_distances

import argparse


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mp_path = Path(args.pairs) if args.pairs else (P / f"mp2_fold{args.fold}.json")
    mp = json.loads(mp_path.read_text())

    cache = Path(args.cache) if args.cache else None
    if cache is None:
        v2 = P / "minutiae_cache_v2.json"
        cache = v2 if v2.exists() else (P / "minutiae_cache.json")
    ms = load_minutiae(cache)

    splits = json.loads((P / "splits_clean.json").read_text())
    s = [x for x in splits if x["fold"] == args.fold][0]

    # latih ulang model yang sama (deterministik karena seed tetap)
    from train_descriptor_v2 import train
    model = PatchNet(24, 64).to(dev)
    train(model, mp["positives"], ms, dev, args.epochs, 2e-3, 128, args.seed)
    model.eval()

    emb = {}

    def get(name):
        if name not in emb:
            e, keep = embed_image(model, name, ms, dev)
            emb[name] = (e, ms[name][keep][:, :2], ms[name][keep][:, 2])
        return emb[name]

    def sc(a, b):
        ea, pa, ta = get(a)
        eb, pb, tb = get(b)
        return score_pair(ea, pa, ta, eb, pb, tb)

    print()
    print("=" * 66)
    print(f"UJI KEBOCORAN, LIPATAN {args.fold}")
    print("=" * 66)

    # UJI 1: simetri pada pasangan genuine
    gen = s["genuine_test"][:30]
    diffs = []
    for a, b, _ in gen:
        d = abs(sc(a, b) - sc(b, a))
        diffs.append(d)
    print(f"\nUJI 1 simetri (30 pasangan genuine)")
    print(f"  selisih skor maksimum : {max(diffs):.6f}")
    print(f"  {'LULUS' if max(diffs) < 1e-6 else 'GAGAL: penskoran tidak simetris'}")

    # UJI 2: jari berbeda pada subjek yang sama
    by_sub: dict[str, list[str]] = {}
    for a, b, _ in s["genuine_test"]:
        by_sub.setdefault(a.split("_")[0][1:], []).extend([a, b])

    same_subj = []
    subs = sorted(by_sub)
    for subj in subs[:10]:
        fingers = sorted(set(by_sub[subj]))
        for i in range(len(fingers)):
            for j in range(i + 1, len(fingers)):
                if fingers[i].split("_")[1] != fingers[j].split("_")[1]:
                    same_subj.append((fingers[i], fingers[j]))
    same_subj = same_subj[:40]

    gen_scores = [sc(a, b) for a, b, _ in s["genuine_test"]]
    ss_scores = [sc(a, b) for a, b in same_subj]
    print(f"\nUJI 2 jari berbeda, subjek sama ({len(ss_scores)} pasangan)")
    print(f"  genuine     rata-rata {np.mean(gen_scores):.4f}  median {np.median(gen_scores):.4f}")
    print(f"  subjek sama rata-rata {np.mean(ss_scores):.4f}  median {np.median(ss_scores):.4f}")
    sep = np.mean(gen_scores) > np.mean(ss_scores)
    print(f"  {'LULUS: genuine lebih tinggi' if sep else 'GAGAL: model hanya mengenali subjek'}")

    # UJI 3: kendali acak
    rng = np.random.default_rng(0)
    all_imgs = sorted(ms.keys())
    rand_pairs = []
    while len(rand_pairs) < 60:
        a, b = rng.choice(all_imgs, 2, replace=False)
        if a.split("_")[0][1:] != b.split("_")[0][1:]:
            rand_pairs.append((str(a), str(b)))
    rnd_scores = [sc(a, b) for a, b in rand_pairs]
    print(f"\nUJI 3 kendali acak ({len(rnd_scores)} pasangan)")
    print(f"  acak        rata-rata {np.mean(rnd_scores):.4f}  median {np.median(rnd_scores):.4f}")
    print(f"  genuine     rata-rata {np.mean(gen_scores):.4f}  median {np.median(gen_scores):.4f}")
    print(f"  {'LULUS: ada pemisahan jelas' if np.mean(gen_scores) > np.mean(rnd_scores) * 2 else 'PERIKSA: pemisahan tipis'}")

    # ringkasan
    print()
    print("=" * 66)
    print("RINGKASAN")
    print("=" * 66)
    print(f"genuine      n={len(gen_scores)} media {np.mean(gen_scores):.4f}")
    print(f"subjek sama  n={len(ss_scores)} media {np.mean(ss_scores):.4f}")
    print(f"acak         n={len(rnd_scores)} media {np.mean(rnd_scores):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
