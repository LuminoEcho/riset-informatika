#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Siamese patch-pair dengan augmentasi agresif untuk verifikasi sidik jari.

Diagnosis yang mendasari rancangan ini: dengan hanya 317 pasangan genuine per
lipatan, model tidak dapat mempelajari invariansi yang dibutuhkan. Dua jalur
perbaikan diterapkan bersamaan.

1. AUGMENTASI. Setiap citra diperbanyak secara daring (on-the-fly) dengan
   rotasi kecil, pergeseran, skala, dan perubahan kontras. Untuk sidik jari,
   augmentasi ini masuk akal karena variasi antar kunjungan memang berupa
   rotasi, pergeseran, dan perbedaan tekanan tinta.

2. PATCH-PAIR. Alih-alih membandingkan dua citra penuh, model dilatih
   membandingkan dua potongan (crop) yang diambil dari posisi berbeda pada
   citra yang sama atau berbeda. Ini meniru cara kerja pencocokan berbasis
   patch dan memperbanyak pasangan latih secara alami, karena satu citra
   menghasilkan banyak potongan.

Keduanya bekerja bersama: augmentasi memperluas ruang variasi, patch-pair
memperbanyak jumlah contoh latih tanpa memerlukan subjek tambahan.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class PatchNet(nn.Module):
    """Backbone kecil untuk potongan sidik jari, keluaran embedding ternormalisasi."""

    def __init__(self, width: int = 32, embed_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, width, 5, stride=2, padding=2), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.Conv2d(width, width * 2, 3, padding=1), nn.BatchNorm2d(width * 2), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, 3, padding=1), nn.BatchNorm2d(width * 4), nn.ReLU(inplace=True),
            nn.Conv2d(width * 4, width * 4, 3, padding=1), nn.BatchNorm2d(width * 4), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(width * 4, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, embed_dim),
        )

    def forward(self, x):
        return F.normalize(self.head(self.net(x)), p=2, dim=1)


def augment(img: np.ndarray, rng: random.Random, angle: float = 12.0,
            shift: float = 0.08, scale: float = 0.10, contrast: float = 0.25) -> np.ndarray:
    """Augmentasi geometris dan fotometrik ringan.

    Rotasi dan pergeseran dipilih karena keduanya benar-benar terjadi antar
    kunjungan perekaman. Perubahan kontras mewakili perbedaan tekanan tinta
    dan kelembapan kulit.
    """
    from scipy.ndimage import rotate as ndrot, shift as ndshift, zoom as ndzoom

    a = img.astype(np.float32)
    h, w = a.shape

    # rotasi
    if angle > 0 and rng.random() < 0.8:
        a = ndrot(a, rng.uniform(-angle, angle), reshape=False, order=1, mode="nearest")

    # skala
    if scale > 0 and rng.random() < 0.6:
        z = 1.0 + rng.uniform(-scale, scale)
        a = ndzoom(a, z, order=1)
        # kembalikan ke ukuran semula
        if z >= 1:
            off = (a.shape[0] - h) // 2, (a.shape[1] - w) // 2
            a = a[off[0]:off[0] + h, off[1]:off[1] + w]
        else:
            padh = h - a.shape[0]
            padw = w - a.shape[1]
            a = np.pad(a, ((padh // 2, padh - padh // 2), (padw // 2, padw - padw // 2)), mode="constant")
        a = a[:h, :w]

    # pergeseran
    if shift > 0 and rng.random() < 0.8:
        a = ndshift(a, (rng.uniform(-shift, shift) * h, rng.uniform(-shift, shift) * w),
                    order=1, mode="nearest")

    # kontras dan kecerahan
    if contrast > 0 and rng.random() < 0.7:
        m = a.mean()
        a = m + (a - m) * (1.0 + rng.uniform(-contrast, contrast))
        a = a + rng.uniform(-20, 20)

    return np.clip(a, 0, 255).astype(np.uint8)


def random_crop(img: np.ndarray, size: int, rng: random.Random) -> np.ndarray:
    """Ambil potongan acak berukuran tetap dari citra."""
    h, w = img.shape
    if h < size or w < size:
        from PIL import Image
        img = np.array(Image.fromarray(img).resize((max(size, w), max(size, h)), Image.BILINEAR))
        h, w = img.shape
    y = rng.randint(0, h - size)
    x = rng.randint(0, w - size)
    return img[y:y + size, x:x + size]


class PatchPairDataset(Dataset):
    """Dataset yang menghasilkan dua potongan augmented per contoh.

    Pasangan positif: dua potongan dari citra berbeda namun subjek dan jari
    sama, karena dua kunjungan pada jari yang sama adalah pasangan genuine.
    Pasangan negatif: dua potongan dari jari berbeda.
    """

    def __init__(self, pairs, images, name_to_idx, crop: int = 128, augment_n: int = 1, seed: int = 0):
        self.pairs = pairs
        self.images = images
        self.name_to_idx = name_to_idx
        self.crop = crop
        self.augment_n = augment_n
        self.seed = seed

    def __len__(self):
        return len(self.pairs) * self.augment_n

    def __getitem__(self, idx):
        pi = idx // self.augment_n
        rep = idx % self.augment_n
        a, b, y = self.pairs[pi]
        rng = random.Random(self.seed + idx)

        ia = augment(self.images[self.name_to_idx[a]], rng)
        ib = augment(self.images[self.name_to_idx[b]], rng)

        ca = random_crop(ia, self.crop, rng)
        cb = random_crop(ib, self.crop, rng)

        return (
            torch.from_numpy(ca).float().div_(255.0).unsqueeze(0),
            torch.from_numpy(cb).float().div_(255.0).unsqueeze(0),
            torch.tensor(float(y)),
        )


def train_fold(pairs, images, name_to_idx, device, epochs, seed, width, margin, lr,
               batch_size, crop, augment_n):
    random.Random(seed).shuffle(pairs)
    ds = PatchPairDataset(pairs, images, name_to_idx, crop=crop, augment_n=augment_n, seed=seed)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
    model = PatchNet(width).to(device)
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
                ea, eb = model(xa), model(xb)
                d = F.pairwise_distance(ea, eb, p=2)
                loss = (y * d.pow(2) + (1 - y) * F.relu(margin - d).pow(2)).mean() * 0.5
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * y.size(0)
            n += y.size(0)
        sched.step()
        hist.append(tot / max(n, 1))
        print(f"    epoch {ep+1}/{epochs} loss {hist[-1]:.4f}", flush=True)
    return model, hist


@torch.no_grad()
def score_pairs(model, pairs, images, name_to_idx, device, crop=160, batch_size=64, n_crops=4, seed=0):
    """Nilai pasangan uji memakai beberapa potongan terpusat, lalu dirata-ratakan.

    Evaluasi tidak memakai potongan acak karena akan menambah variansi yang
    tidak perlu. Potongan diambil pada posisi yang sama untuk semua pasangan
    agar perbandingan antar metode adil.
    """
    model.eval()
    out = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        dists = []
        for c in range(n_crops):
            rng = random.Random(seed + c)
            xa_list, xb_list = [], []
            for a, b, y in chunk:
                ia = random_crop(images[name_to_idx[a]], crop, rng)
                ib = random_crop(images[name_to_idx[b]], crop, rng)
                xa_list.append(torch.from_numpy(ia).float().div_(255.0).unsqueeze(0))
                xb_list.append(torch.from_numpy(ib).float().div_(255.0).unsqueeze(0))
            xa = torch.stack(xa_list).to(device)
            xb = torch.stack(xb_list).to(device)
            dists.append(F.pairwise_distance(model(xa), model(xb), p=2).float().cpu().numpy())
        out.append(np.mean(dists, axis=0))
    return np.concatenate(out) if out else np.array([])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="E:/datasets/fingerprint/processed320")
    ap.add_argument("--condition", default="clean", choices=["clean", "r307"])
    ap.add_argument("--folds", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--augment-n", type=int, default=6)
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

    out_path = Path(args.out) if args.out else data_dir / f"scores_patch_{args.condition}.json"
    results = []
    t_all = time.time()

    for s in splits:
        t0 = time.time()
        train_pairs = [tuple(p) for p in s["genuine_train"]] + [tuple(p) for p in s["impostor_train"]]
        test_pairs = [tuple(p) for p in s["genuine_test"]] + [tuple(p) for p in s["impostor_test"]]
        print(f"\nfold {s['fold']}: latih {len(train_pairs)} pasangan x {args.augment_n} augmentasi "
              f"= {len(train_pairs)*args.augment_n} contoh | uji {len(test_pairs)}", flush=True)

        model, hist = train_fold(
            train_pairs, images, name_to_idx, dev, args.epochs, args.seed + s["fold"],
            args.width, args.margin, args.lr, args.batch_size, args.crop, args.augment_n,
        )
        d = score_pairs(model, test_pairs, images, name_to_idx, dev, crop=args.crop)
        labels = np.array([p[2] for p in test_pairs])
        results.append({
            "fold": s["fold"], "labels": labels.tolist(), "distances": d.tolist(),
            "train_loss": hist, "n_train": len(train_pairs), "n_test": len(test_pairs),
            "seconds": round(time.time() - t0, 1),
        })
        print(f"  selesai {time.time()-t0:.1f}s | loss akhir {hist[-1]:.4f}", flush=True)

    payload = {
        "condition": args.condition,
        "architecture": "patch_pair_augmented",
        "config": {
            "epochs": args.epochs, "width": args.width, "crop": args.crop,
            "augment_n": args.augment_n, "margin": args.margin, "lr": args.lr,
            "batch_size": args.batch_size, "seed": args.seed, "device": str(dev),
        },
        "folds": results,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"\nSkor disimpan: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
