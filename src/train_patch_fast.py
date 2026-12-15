#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Siamese patch-pair dengan augmentasi yang dihitung di muka.

Versi sebelumnya menghitung augmentasi scipy di dalam loop pelatihan, sehingga
GPU menganggur menunggu CPU. Versi ini membangkitkan seluruh varian augmentasi
sekali di awal, menyimpannya di memori, lalu pelatihan berjalan penuh di GPU.

Diagnosis yang mendasari: dengan hanya 317 pasangan genuine per lipatan, model
tidak dapat mempelajari invariansi. Augmentasi memperluas ruang variasi dan
patch-pair memperbanyak contoh latih tanpa menambah subjek.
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
from torch.utils.data import DataLoader, Dataset


class PatchNet(nn.Module):
    def __init__(self, width: int = 32, embed_dim: int = 128, in_size: int = 128):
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


def augment_batch(imgs: np.ndarray, rng: random.Random, angle=12.0, shift=0.08, scale=0.10, contrast=0.25):
    """Augmentasi seluruh tumpukan citra sekaligus, satu kali di muka."""
    from scipy.ndimage import rotate as ndrot, shift as ndshift, zoom as ndzoom

    out = np.empty_like(imgs)
    for i in range(len(imgs)):
        a = imgs[i].astype(np.float32)
        h, w = a.shape
        if rng.random() < 0.85:
            a = ndrot(a, rng.uniform(-angle, angle), reshape=False, order=1, mode="nearest")
        if rng.random() < 0.6:
            z = 1.0 + rng.uniform(-scale, scale)
            b = ndzoom(a, z, order=1)
            if z >= 1:
                oy, ox = (b.shape[0] - h) // 2, (b.shape[1] - w) // 2
                b = b[oy:oy + h, ox:ox + w]
            else:
                py, px = h - b.shape[0], w - b.shape[1]
                b = np.pad(b, ((py // 2, py - py // 2), (px // 2, px - px // 2)), mode="constant")
            a = b[:h, :w]
        if rng.random() < 0.85:
            a = ndshift(a, (rng.uniform(-shift, shift) * h, rng.uniform(-shift, shift) * w), order=1, mode="nearest")
        if rng.random() < 0.7:
            m = a.mean()
            a = m + (a - m) * (1.0 + rng.uniform(-contrast, contrast)) + rng.uniform(-20, 20)
        out[i] = np.clip(a, 0, 255).astype(np.uint8)
    return out


def center_crops(imgs: np.ndarray, size: int) -> np.ndarray:
    """Ambil potongan tengah berukuran tetap dari seluruh tumpukan."""
    h, w = imgs.shape[1:]
    y = max(0, (h - size) // 2)
    x = max(0, (w - size) // 2)
    return imgs[:, y:y + size, x:x + size]


class TensorPairDataset(Dataset):
    """Dataset dari tumpukan tensor yang sudah diproses.

    Setiap pasangan diulang sebanyak jumlah varian augmentasi, dan setiap
    salinan memakai indeks varian yang BERBEDA untuk kedua sisi pasangan.
    Memakai varian yang sama di kedua sisi akan mengubah tugas menjadi
    membandingkan citra dengan dirinya sendiri, yang melatih model untuk
    selalu menyatakan cocok.
    """

    def __init__(self, pairs, stack, name_to_idx, n_aug):
        self.pairs = pairs
        self.stack = stack          # (citra, aug, 1, H, W)
        self.name_to_idx = name_to_idx
        self.n_aug = n_aug

    def __len__(self):
        return len(self.pairs) * self.n_aug

    def __getitem__(self, idx):
        pi = idx // self.n_aug
        k = idx % self.n_aug
        a, b, y = self.pairs[pi]
        ia, ib = self.name_to_idx[a], self.name_to_idx[b]
        # sisi pertama memakai varian k, sisi kedua varian k+1 (berputar)
        ka = k
        kb = (k + 1) % self.n_aug
        return self.stack[ia, ka], self.stack[ib, kb], torch.tensor(float(y))


def train_fold(pairs, stack, name_to_idx, device, epochs, seed, width, margin, lr, batch_size):
    random.Random(seed).shuffle(pairs)
    n_aug = stack.shape[1]
    ds = TensorPairDataset(pairs, stack, name_to_idx, n_aug)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True, pin_memory=True)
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
            xa = xa.to(device, non_blocking=True)
            xb = xb.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                d = F.pairwise_distance(model(xa), model(xb), p=2)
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
def score_pairs(model, pairs, stack, name_to_idx, device, batch_size=128):
    model.eval()
    out = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        xa = torch.stack([stack[name_to_idx[a], 0] for a, b, y in chunk]).to(device)
        xb = torch.stack([stack[name_to_idx[b], 0] for a, b, y in chunk]).to(device)
        out.append(F.pairwise_distance(model(xa), model(xb), p=2).float().cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="E:/datasets/fingerprint/processed320")
    ap.add_argument("--condition", default="clean", choices=["clean", "r307"])
    ap.add_argument("--split-suffix", default="", help="misal _hard untuk split hard-negative")
    ap.add_argument("--folds", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--augment-n", type=int, default=5)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dev = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    data_dir = Path(args.data)
    npz = np.load(data_dir / f"images_{args.condition}.npz", allow_pickle=True)
    names = list(npz["names"])
    images = npz["data"]
    splits = json.loads((data_dir / f"splits_{args.condition}{args.split_suffix}.json").read_text())
    if args.folds is not None:
        splits = [s for s in splits if s["fold"] == int(args.folds)]

    out_path = Path(args.out) if args.out else data_dir / f"scores_patch_{args.condition}.json"
    results = []
    t_all = time.time()

    for s in splits:
        fold_file = out_path.with_name(out_path.stem + f"_fold{s['fold']}.json")
        if fold_file.exists():
            data = json.loads(fold_file.read_text())
            results.append({
                "fold": data["fold"], "labels": data["labels"], "distances": data["distances"],
                "train_loss": data.get("train_loss", []), "n_train": 0, "n_test": len(data["labels"]),
                "seconds": 0,
            })
            print(f"fold {s['fold']}: checkpoint ditemukan, dilewati", flush=True)
            continue
        t0 = time.time()
        train_pairs = [tuple(p) for p in s["genuine_train"]] + [tuple(p) for p in s["impostor_train"]]
        test_pairs = [tuple(p) for p in s["genuine_test"]] + [tuple(p) for p in s["impostor_test"]]

        # kumpulkan nama citra yang dipakai latih dan uji
        used = sorted({n for a, b, y in train_pairs + test_pairs for n in (a, b)})
        used_idx = {n: i for i, n in enumerate(used)}
        base = np.stack([images[names.index(n)] for n in used])

        print(f"\nfold {s['fold']}: {len(used)} citra, {len(train_pairs)} pasangan latih "
              f"x {args.augment_n} augmentasi", flush=True)

        # bangkitkan varian augmentasi sekali di muka
        rng = random.Random(args.seed + s["fold"])
        stacks = [center_crops(base, args.crop)]
        for k in range(1, args.augment_n):
            print(f"  augmentasi {k}/{args.augment_n-1}...", flush=True)
            stacks.append(center_crops(augment_batch(base, rng), args.crop))
        # stacks: daftar array (n_citra, H, W) -> tensor (n_citra, n_aug, 1, H, W)
        arr = np.stack(stacks, axis=1)          # (n_citra, n_aug, H, W)
        stack = torch.from_numpy(arr).float().div_(255.0).unsqueeze(2)  # (n, aug, 1, H, W)
        stack = stack.contiguous()
        # bentuk: (citra, augmentasi, 1, H, W) -> ratakan augmentasi ke dimensi batch saat sampling
        print(f"  tensor siap: {tuple(stack.shape)}", flush=True)

        model, hist = train_fold(
            train_pairs, stack, used_idx, dev, args.epochs, args.seed + s["fold"],
            args.width, args.margin, args.lr, args.batch_size,
        )
        d = score_pairs(model, test_pairs, stack, used_idx, dev)
        labels = np.array([p[2] for p in test_pairs])
        results.append({
            "fold": s["fold"], "labels": labels.tolist(), "distances": d.tolist(),
            "train_loss": hist, "n_train": len(train_pairs), "n_test": len(test_pairs),
            "seconds": round(time.time() - t0, 1),
        })
        print(f"  selesai {time.time()-t0:.1f}s | loss akhir {hist[-1]:.4f}", flush=True)
        # simpan hasil lipatan ini segera, agar tidak hilang bila proses terhenti
        fold_file = out_path.with_name(out_path.stem + f"_fold{s['fold']}.json")
        fold_file.write_text(json.dumps({
            "condition": args.condition, "fold": s["fold"],
            "labels": labels.tolist(), "distances": d.tolist(),
            "config": {"epochs": args.epochs, "width": args.width, "crop": args.crop,
                       "augment_n": args.augment_n, "margin": args.margin, "lr": args.lr},
            "train_loss": hist,
        }), encoding="utf-8")
        print(f"  checkpoint: {fold_file.name}", flush=True)

    payload = {
        "condition": args.condition,
        "architecture": "patch_pair_precomputed_aug",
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
