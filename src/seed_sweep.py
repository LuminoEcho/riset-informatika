# -*- coding: utf-8 -*-
"""Uji sensitivitas benih acak.

Satu angka hasil bisa jadi keberuntungan satu benih. Skrip ini melatih model
beberapa kali dengan benih berbeda pada lipatan yang sama, lalu melaporkan
sebaran EER. Bila sebarannya sempit dan seluruhnya masih di bawah baseline,
keunggulan bersifat sistematis, bukan kebetulan.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from metrics import metrics_from_distances
from mine_minutiae_pairs_v2 import load_minutiae
from train_descriptor_v2 import (P, PatchNet, PositivePairDataset, embed_image,
                                 score_pair, symmetric_info_nce, train)

BASE = {0: 8.12, 1: 13.92, 2: 9.77, 3: 15.19, 4: 16.39}


def train_seeded(model, pos, ms, dev, epochs, lr, bs, seed):
    """Latih dengan benih tertentu, sekaligus mengacak urutan batch."""
    ds = PositivePairDataset(pos, ms, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    g = torch.Generator()
    g.manual_seed(seed)

    for ep in range(epochs):
        ds.set_epoch(ep)
        dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=0,
                        drop_last=True, generator=g)
        model.train()
        for xa, xb in dl:
            xa, xb = xa.to(dev, non_blocking=True), xb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                loss = symmetric_info_nce(model(xa), model(xb))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seeds", default="42,7,123,2024,99")
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mp = json.loads((P / f"mp2_fold{args.fold}.json").read_text())

    v2 = P / "minutiae_cache_v2.json"
    ms = load_minutiae(v2 if v2.exists() else (P / "minutiae_cache.json"))

    splits = json.loads((P / "splits_clean.json").read_text())
    s = [x for x in splits if x["fold"] == args.fold][0]

    test = [(a, b, int(y)) for a, b, y in s["genuine_test"]]
    test += [(a, b, int(y)) for a, b, y in s["impostor_test"][:800]]
    labels = np.array([y for _, _, y in test])

    print(f"lipatan {args.fold} | benih diuji: {seeds} | baseline {BASE[args.fold]:.2f}%")
    print()
    print(f"{'benih':>7} {'EER':>9} {'AUC':>9} {'menang':>8}")
    print("-" * 36)

    eers, aucs = [], []
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        model = PatchNet(24, 64).to(dev)
        train_seeded(model, mp["positives"], ms, dev, args.epochs, 2e-3, 128, sd)
        model.eval()

        emb = {}
        for n in sorted({x for a, b, _ in test for x in (a, b)}):
            e, keep = embed_image(model, n, ms, dev)
            if len(keep) == 0:
                emb[n] = (e, np.zeros((0, 2)), np.zeros(0))
            else:
                pts = ms[n]
                emb[n] = (e, pts[keep][:, :2], pts[keep][:, 2])

        sc = []
        for a, b, _ in test:
            ea, pa, ta = emb[a]
            eb, pb, tb = emb[b]
            sc.append(score_pair(ea, pa, ta, eb, pb, tb))
        r = metrics_from_distances(-np.asarray(sc), labels)
        eers.append(r["eer"] * 100)
        aucs.append(r["roc_auc"])
        win = r["eer"] * 100 < BASE[args.fold]
        print(f"{sd:>7} {r['eer']*100:>8.2f}% {r['roc_auc']:>9.4f} {'ya' if win else 'TIDAK':>8}")
        del model
        torch.cuda.empty_cache()

    eers = np.array(eers)
    aucs = np.array(aucs)
    print("-" * 36)
    print(f"rata-rata EER : {eers.mean():.2f}%")
    print(f"simpangan baku: {eers.std():.2f}%")
    print(f"terburuk      : {eers.max():.2f}%")
    print(f"terbaik       : {eers.min():.2f}%")
    print(f"menang        : {int((eers < BASE[args.fold]).sum())}/{len(eers)}")
    print()
    if eers.max() < BASE[args.fold]:
        print("PUTUSAN: SISTEMATIS. Seluruh benih mengalahkan baseline.")
    elif (eers < BASE[args.fold]).all():
        print("PUTUSAN: SISTEMATIS.")
    else:
        print("PUTUSAN: TIDAK KONSISTEN. Sebagian benih kalah dari baseline.")

    dest = P / f"seeds_fold{args.fold}.json"
    dest.write_text(json.dumps({
        "fold": args.fold, "baseline": BASE[args.fold], "seeds": seeds,
        "eers": eers.tolist(), "aucs": aucs.tolist(),
        "mean": float(eers.mean()), "std": float(eers.std()),
        "worst": float(eers.max()), "best": float(eers.min()),
        "n_wins": int((eers < BASE[args.fold]).sum()),
    }, indent=2), encoding="utf-8")
    print(f"Disimpan: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
