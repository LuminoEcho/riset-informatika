# -*- coding: utf-8 -*-
"""Latih patch-pair memakai data FVC sebagai tambahan latih.

Perbedaan penting dibanding skrip sebelumnya:
  - Data latih = pasangan MINEX III milik lipatan + pasangan FVC (120 subjek).
  - Data uji TETAP hanya MINEX III, sehingga evaluasi masih subject-independent
    terhadap subjek uji. Subjek FVC tidak pernah muncul di data uji.

Ini menjawab pertanyaan penelitian secara langsung: apakah kekurangan kinerja
disebabkan oleh jumlah data latih, atau oleh keterbatasan arsitektur.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from train_patch_fast import PatchNet, augment_batch, center_crops


class MixedPairDataset(Dataset):
    """Pasangan dari dua sumber data, dengan varian augmentasi berbeda per sisi."""

    def __init__(self, pairs, stack, name_to_idx, n_aug):
        self.pairs = pairs
        self.stack = stack
        self.name_to_idx = name_to_idx
        self.n_aug = n_aug

    def __len__(self):
        return len(self.pairs) * self.n_aug

    def __getitem__(self, idx):
        pi = idx // self.n_aug
        k = idx % self.n_aug
        a, b, y = self.pairs[pi]
        return (
            self.stack[self.name_to_idx[a], k],
            self.stack[self.name_to_idx[b], (k + 1) % self.n_aug],
            torch.tensor(float(y)),
        )


def train(pairs, stack, name_to_idx, dev, epochs, seed, width, lr, batch_size):
    random.Random(seed).shuffle(pairs)
    ds = MixedPairDataset(pairs, stack, name_to_idx, stack.shape[1])
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0,
                    drop_last=True, pin_memory=True)
    model = PatchNet(width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    hist = []
    model.train()
    for ep in range(epochs):
        tot, n = 0.0, 0
        for xa, xb, y in dl:
            xa, xb, y = xa.to(dev, non_blocking=True), xb.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=dev.type == "cuda"):
                d = F.pairwise_distance(model(xa), model(xb), p=2)
                loss = (y * d.pow(2) + (1 - y) * F.relu(1.0 - d).pow(2)).mean() * 0.5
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
def score(model, pairs, stack, name_to_idx, dev, batch_size=128):
    model.eval()
    out = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        xa = torch.stack([stack[name_to_idx[a], 0] for a, b, y in chunk]).to(dev)
        xb = torch.stack([stack[name_to_idx[b], 0] for a, b, y in chunk]).to(dev)
        out.append(F.pairwise_distance(model(xa), model(xb), p=2).float().cpu().numpy())
    return np.concatenate(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minex", default="E:/datasets/fingerprint/processed320")
    ap.add_argument("--fvc", default="E:/datasets/fingerprint/combined")
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--augment-n", type=int, default=6)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fvc-fraction", type=float, default=1.0,
                    help="bagian pasangan FVC yang dipakai, untuk uji skala data")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mp, fp = Path(args.minex), Path(args.fvc)

    # data MINEX: latih milik lipatan + uji seluruh lipatan
    mn = np.load(mp / "images_clean.npz", allow_pickle=True)
    m_names = list(mn["names"])
    m_imgs = mn["data"]
    splits = json.loads((mp / "splits_clean.json").read_text())
    s = [x for x in splits if x["fold"] == args.folds][0]

    # data FVC: seluruhnya latih
    fn = np.load(fp / "fvc_images.npz", allow_pickle=True)
    f_names = list(fn["names"])
    f_imgs = fn["data"]
    f_pairs_all = json.loads((fp / "fvc_pairs.json").read_text())["pairs"]
    rng = random.Random(args.seed)
    f_pairs = list(f_pairs_all)
    if args.fvc_fraction < 1.0:
        rng.shuffle(f_pairs)
        f_pairs = f_pairs[: int(len(f_pairs) * args.fvc_fraction)]

    # gabungkan nama dan citra; pastikan tidak ada nama bertabrakan
    assert not (set(m_names) & set(f_names)), "nama citra bertabrakan antar korpus"
    names = m_names + f_names
    imgs = np.concatenate([m_imgs, f_imgs], axis=0)
    idx = {n: i for i, n in enumerate(names)}

    gen_tr = [tuple(p) for p in s["genuine_train"]]
    imp_tr = [tuple(p) for p in s["impostor_train"]]
    test_pairs = [tuple(p) for p in s["genuine_test"]] + [tuple(p) for p in s["impostor_test"]]

    # pasangan impostor FVC: antar subjek berbeda, jumlah disamakan
    subs = np.array([n.split("_s")[0] + "_s" + n.split("_s")[1].split("_i")[0] for n in f_names])
    by_sub = {}
    for n, sb in zip(f_names, subs):
        by_sub.setdefault(sb, []).append(n)
    sub_keys = sorted(by_sub)
    f_imp = []
    target_imp = len(gen_tr) + len(f_pairs)
    while len(f_imp) < target_imp:
        a, b = rng.sample(sub_keys, 2)
        f_imp.append((rng.choice(by_sub[a]), rng.choice(by_sub[b]), 0))

    pairs = gen_tr + imp_tr + [(a, b, 1) for a, b, y in f_pairs] + f_imp
    print(f"lipatan {args.folds}: MINEX genuine {len(gen_tr)} + FVC genuine {len(f_pairs)} "
          f"= {len(gen_tr)+len(f_pairs)} genuine", flush=True)
    print(f"  impostor: MINEX {len(imp_tr)} + FVC {len(f_imp)} = {len(imp_tr)+len(f_imp)}", flush=True)
    print(f"  total pasangan latih {len(pairs)} | uji {len(test_pairs)}", flush=True)

    # siapkan tensor dengan augmentasi di muka
    used = sorted({n for a, b, y in pairs + test_pairs for n in (a, b)})
    used_idx = {n: i for i, n in enumerate(used)}
    base = np.stack([imgs[idx[n]] for n in used])
    print(f"  {len(used)} citra dipakai", flush=True)

    rng2 = random.Random(args.seed + args.folds)
    stacks = [center_crops(base, args.crop)]
    for k in range(1, args.augment_n):
        print(f"  augmentasi {k}/{args.augment_n-1}...", flush=True)
        stacks.append(center_crops(augment_batch(base, rng2), args.crop))
    arr = np.stack(stacks, axis=1)
    tensor = torch.from_numpy(arr).float().div_(255.0).unsqueeze(2).contiguous()
    print(f"  tensor {tuple(tensor.shape)}", flush=True)

    t0 = time.time()
    model, hist = train(pairs, tensor, used_idx, dev, args.epochs, args.seed, args.width,
                        args.lr, args.batch_size)
    d = score(model, test_pairs, tensor, used_idx, dev)
    labels = np.array([p[2] for p in test_pairs])

    out_path = Path(args.out) if args.out else fp / f"mixed_fold{args.folds}.json"
    out_path.write_text(json.dumps({
        "architecture": "patch_pair_fvc_augmented",
        "fold": args.folds,
        "labels": labels.tolist(),
        "distances": d.tolist(),
        "config": {
            "epochs": args.epochs, "augment_n": args.augment_n, "crop": args.crop,
            "width": args.width, "lr": args.lr, "batch_size": args.batch_size,
            "fvc_fraction": args.fvc_fraction, "seed": args.seed,
        },
        "n_train_pairs": len(pairs), "n_train_genuine": len(gen_tr) + len(f_pairs),
        "n_test": len(test_pairs), "train_loss": hist,
        "seconds": round(time.time() - t0, 1),
    }), encoding="utf-8")
    print(f"  selesai {time.time()-t0:.0f}s | loss akhir {hist[-1]:.4f}", flush=True)
    print(f"  skor: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
