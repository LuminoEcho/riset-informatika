#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Latih model Siamese untuk verifikasi sidik jari.

Arsitektur dipilih kecil dan sadar-keterbatasan: 50 subjek tidak cukup untuk
melatih backbone besar dari nol, sehingga dipakai CNN kompak dengan
prapemrosesan yang menjaga geometri ridge. Semua hyperparameter dicatat ke
berkas JSON hasil.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


class EmbeddingNet(nn.Module):
    """CNN kompak untuk citra sidik jari 224x224, keluaran embedding ternormalisasi L2."""

    def __init__(self, embed_dim: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, embed_dim),
        )

    def forward(self, x):
        v = self.head(self.features(x))
        return F.normalize(v, p=2, dim=1)


class PairDataset(Dataset):
    def __init__(self, pairs, images, name_to_idx):
        self.pairs = pairs
        self.images = images
        self.name_to_idx = name_to_idx

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        a, b, label = self.pairs[i]
        xa = self.images[self.name_to_idx[a]]
        xb = self.images[self.name_to_idx[b]]
        return (
            torch.from_numpy(xa).float().div_(255.0).unsqueeze(0),
            torch.from_numpy(xb).float().div_(255.0).unsqueeze(0),
            torch.tensor(float(label)),
        )


def train_fold(pairs, images, name_to_idx, device, epochs, seed, embed_dim, margin, lr, batch_size):
    g = torch.Generator().manual_seed(seed)
    random.Random(seed).shuffle(pairs)
    ds = PairDataset(pairs, images, name_to_idx)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
    model = EmbeddingNet(embed_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    use_amp = device.type == "cuda"
    hist = []
    model.train()
    for ep in range(epochs):
        tot, n = 0.0, 0
        for xa, xb, y in dl:
            xa, xb, y = xa.to(device), xb.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                ea, eb = model(xa), model(xb)
                d = F.pairwise_distance(ea, eb, p=2)
                # Contrastive loss Hadsell 2006
                loss = (y * d.pow(2) + (1 - y) * F.relu(margin - d).pow(2)).mean() * 0.5
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * y.size(0)
            n += y.size(0)
        sched.step()
        hist.append(tot / max(n, 1))
    return model, hist


@torch.no_grad()
def score_pairs(model, pairs, images, name_to_idx, device, batch_size=128):
    """Kembalikan jarak embedding untuk setiap pasangan. Jarak kecil = mirip."""
    model.eval()
    out = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i : i + batch_size]
        xa = torch.stack([torch.from_numpy(images[name_to_idx[a]]).float().div_(255.0).unsqueeze(0) for a, b, l in chunk]).to(device)
        xb = torch.stack([torch.from_numpy(images[name_to_idx[b]]).float().div_(255.0).unsqueeze(0) for a, b, l in chunk]).to(device)
        d = F.pairwise_distance(model(xa), model(xb), p=2)
        out.append(d.cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="E:/datasets/fingerprint/processed")
    ap.add_argument("--condition", default="clean", choices=["clean", "r307"])
    ap.add_argument("--folds", default=None, help="jalankan hanya satu fold (default semua)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cpu", action="store_true", help="paksa CPU walau CUDA tersedia")
    args = ap.parse_args()

    dev = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    data_dir = Path(args.data)
    npz = np.load(data_dir / f"images_{args.condition}.npz", allow_pickle=True)
    names = list(npz["names"])
    images = npz["data"]
    name_to_idx = {n: i for i, n in enumerate(names)}
    splits = json.loads((data_dir / f"splits_{args.condition}.json").read_text())

    if args.folds is not None:
        splits = [s for s in splits if s["fold"] == int(args.folds)]

    out_path = Path(args.out) if args.out else data_dir / f"scores_{args.condition}.json"
    results = []
    t_all = time.time()

    for s in splits:
        t0 = time.time()
        train_pairs = [tuple(p) for p in s["genuine_train"]] + [tuple(p) for p in s["impostor_train"]]
        test_pairs = [tuple(p) for p in s["genuine_test"]] + [tuple(p) for p in s["impostor_test"]]
        print(f"\nfold {s['fold']}: latih {len(train_pairs)} pasangan | uji {len(test_pairs)} pasangan", flush=True)

        model, hist = train_fold(
            train_pairs, images, name_to_idx, dev,
            args.epochs, args.seed + s["fold"], args.embed_dim, args.margin, args.lr, args.batch_size,
        )
        d = score_pairs(model, test_pairs, images, name_to_idx, dev)
        labels = np.array([p[2] for p in test_pairs])
        results.append(
            {
                "fold": s["fold"],
                "test_subjects": s["test_subjects"],
                "labels": labels.tolist(),
                "distances": d.tolist(),
                "train_loss": hist,
                "n_train": len(train_pairs),
                "n_test": len(test_pairs),
                "seconds": round(time.time() - t0, 1),
            }
        )
        print(f"  selesai dalam {time.time()-t0:.1f}s | loss akhir {hist[-1]:.4f}", flush=True)

    payload = {
        "condition": args.condition,
        "config": {
            "epochs": args.epochs, "embed_dim": args.embed_dim, "margin": args.margin,
            "lr": args.lr, "batch_size": args.batch_size, "seed": args.seed,
            "device": str(dev),
        },
        "folds": results,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"\nSkor disimpan: {out_path}")
    print(f"Total waktu: {time.time()-t_all:.1f}s | perangkat: {dev}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
