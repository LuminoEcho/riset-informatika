#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Siamese patch-based sadar-penyelarasan untuk verifikasi sidik jari.

Arsitektur ini meniru cara kerja pencocokan kelas atas dan dicatat di literatur
(Chowdhury et al., WACV 2020): jaringan membandingkan PATCH lokal, bukan
gambar utuh, sehingga pergeseran global tidak lagi menjadi masalah.

Alur:
  1. Ekstrak representasi fitur padat dari kedua citra dengan satu backbone
     bersama (shared weights), menghasilkan peta fitur H/4 x W/4.
  2. Untuk setiap posisi pada peta fitur citra A, hitung kemiripan dengan
     jendela tetangga pada peta fitur citra B. Operasi ini secara implisit
     mencari padanan lokal, sehingga toleran terhadap pergeseran.
  3. Kemiripan tertinggi per posisi dirata-ratakan menjadi skor pasangan.

Karena operasi ini dapat diturunkan, jaringan dapat dilatih ujung ke ujung
dengan Contrastive Loss.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class SharedBackbone(nn.Module):
    """Backbone konvolusi yang menghasilkan peta fitur padat, bukan vektor global."""

    def __init__(self, width: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, width, 5, stride=2, padding=2), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.Conv2d(width, width * 2, 3, padding=1), nn.BatchNorm2d(width * 2), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, 3, padding=1), nn.BatchNorm2d(width * 4), nn.ReLU(inplace=True),
            nn.Conv2d(width * 4, width * 4, 3, padding=1), nn.BatchNorm2d(width * 4), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # keluaran: (B, C, H/4, W/4); dinormalisasi L2 per posisi agar
        # kemiripan berupa kosinus dan tidak dipengaruhi besaran aktifasi
        f = self.net(x)
        return F.normalize(f, p=2, dim=1)


class AlignedSiamese(nn.Module):
    """Siamese yang membandingkan patch lokal dengan pencarian tetangga terbatas.

    Pencarian padanan dibatasi pada jendela radius r di sekitar posisi yang
    sama. Batas ini penting: pencarian global membuat setiap patch bebas
    mencocokkan ke posisi mana pun, sehingga pasangan acak pun dapat menemukan
    kebetulan yang tinggi dan skor kehilangan daya pisah. Jendela lokal menjaga
    koherensi spasial sekaligus tetap toleran terhadap pergeseran kecil.
    """

    def __init__(self, width: int = 32, radius: int = 3):
        super().__init__()
        self.backbone = SharedBackbone(width)
        self.radius = radius

    def forward(self, xa, xb):
        fa = self.backbone(xa)  # (B,C,H,W)
        fb = self.backbone(xb)
        B, C, H, W = fa.shape
        r = self.radius

        # padding spasial pada B agar pergeseran dapat dicari tanpa batas tepi
        fb_pad = F.pad(fb, (r, r, r, r), mode="replicate")

        # kumpulkan kemiripan untuk setiap offset dalam jendela
        best = None
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                shifted = fb_pad[:, :, r + dy : r + dy + H, r + dx : r + dx + W]
                sim = (fa * shifted).sum(dim=1)  # (B,H,W) kosinus, karena L2-normal
                best = sim if best is None else torch.maximum(best, sim)

        # skor akhir: rata-rata kemiripan terbaik, dinormalisasi ke 0..1
        return best.mean(dim=(1, 2))


class PairDataset(Dataset):
    def __init__(self, pairs, images, name_to_idx):
        self.pairs = pairs
        self.images = images
        self.name_to_idx = name_to_idx

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        a, b, y = self.pairs[i]
        xa = self.images[self.name_to_idx[a]]
        xb = self.images[self.name_to_idx[b]]
        return (
            torch.from_numpy(xa).float().div_(255.0).unsqueeze(0),
            torch.from_numpy(xb).float().div_(255.0).unsqueeze(0),
            torch.tensor(float(y)),
        )


def train_fold(pairs, images, name_to_idx, device, epochs, seed, width, margin, lr, batch_size, radius=3):
    import random

    random.Random(seed).shuffle(pairs)
    ds = PairDataset(pairs, images, name_to_idx)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
    model = AlignedSiamese(width, radius).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    hist = []
    model.train()
    for ep in range(epochs):
        tot, n = 0.0, 0
        for xa, xb, y in dl:
            xa, xb, y = xa.to(device), xb.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                s = model(xa, xb)                 # kosinus, -1..1
                d = 1.0 - s                       # jarak semu, 0..2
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
def score_pairs(model, pairs, images, name_to_idx, device, batch_size=64):
    model.eval()
    out = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i : i + batch_size]
        xa = torch.stack([torch.from_numpy(images[name_to_idx[a]]).float().div_(255.0).unsqueeze(0) for a, b, y in chunk]).to(device)
        xb = torch.stack([torch.from_numpy(images[name_to_idx[b]]).float().div_(255.0).unsqueeze(0) for a, b, y in chunk]).to(device)
        s = model(xa, xb)
        out.append((1.0 - s).float().cpu().numpy())  # simpan sebagai jarak
    return np.concatenate(out) if out else np.array([])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="E:/datasets/fingerprint/processed")
    ap.add_argument("--condition", default="clean", choices=["clean", "r307"])
    ap.add_argument("--folds", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--radius", type=int, default=3, help="radius jendela pencarian padanan")
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out", default=None)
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

    out_path = Path(args.out) if args.out else data_dir / f"scores_aligned_{args.condition}.json"
    results = []
    t_all = time.time()

    for s in splits:
        t0 = time.time()
        train_pairs = [tuple(p) for p in s["genuine_train"]] + [tuple(p) for p in s["impostor_train"]]
        test_pairs = [tuple(p) for p in s["genuine_test"]] + [tuple(p) for p in s["impostor_test"]]
        print(f"\nfold {s['fold']}: latih {len(train_pairs)} | uji {len(test_pairs)}", flush=True)

        model, hist = train_fold(
            train_pairs, images, name_to_idx, dev,
            args.epochs, args.seed + s["fold"], args.width, args.margin, args.lr, args.batch_size, args.radius,
        )
        d = score_pairs(model, test_pairs, images, name_to_idx, dev)
        labels = np.array([p[2] for p in test_pairs])
        results.append({
            "fold": s["fold"], "labels": labels.tolist(), "distances": d.tolist(),
            "train_loss": hist, "n_train": len(train_pairs), "n_test": len(test_pairs),
            "seconds": round(time.time() - t0, 1),
        })
        print(f"  selesai {time.time()-t0:.1f}s | loss akhir {hist[-1]:.4f}", flush=True)

    payload = {
        "condition": args.condition,
        "architecture": "aligned_patch_siamese",
        "config": {
            "epochs": args.epochs, "width": args.width, "margin": args.margin,
            "lr": args.lr, "batch_size": args.batch_size, "seed": args.seed, "radius": args.radius, "device": str(dev),
        },
        "folds": results,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"\nSkor disimpan: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
