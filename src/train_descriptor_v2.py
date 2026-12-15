# -*- coding: utf-8 -*-
"""Verifikasi sidik jari: descriptor patch berjangkar minutiae, versi 2.

Perbaikan dibanding versi 1, semuanya ditemukan lewat tinjauan kode:

  1. model.eval() dipanggil sebelum evaluasi. Versi 1 lupa, sehingga Dropout
     aktif saat uji dan BatchNorm memakai statistik batch, bukan statistik
     latihan. Ini sendirian merusak skor secara acak.
  2. Rotasi benar-benar diterapkan saat menghitung inlier. Versi 1 menghitung
     dtheta lalu mengabaikannya, sehingga pada rotasi 10 derajat minutia yang
     berjarak 120 piksel dari jangkar meleset 21 piksel dan ditolak.
  3. Pencocokan inlier 1-ke-1 lewat penugasan optimal. Versi 1 membiarkan satu
     minutia dipakai berkali-kali, sehingga skor tidak simetris dan impostor
     pada daerah padat mendapat skor tinggi.
  4. Ambang kemiripan minimum pada inlier, agar kecocokan lemah yang kebetulan
     tidak ikut menumpuk.
  5. Hipotesis transformasi diperbanyak dari 8 menjadi 64.
  6. Normalisasi memakai min(n_a, n_b) + c, bukan akar(n_a * n_b). Versi 1
     menghukum pasangan dengan tumpang tindih sebagian: 18 dari 18 cocok
     sempurna hanya bernilai 0,52 bila citra B punya 65 minutiae.
  7. Latihan memakai InfoNCE simetris pada batch yang seluruhnya positif, tanpa
     margin negatif yang praktis mati pada bola satuan.
  8. Embedding per citra di-cache, sehingga evaluasi tidak menghitung ulang
     CLAHE dan forward pass berkali-kali untuk citra yang sama.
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
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset

P = Path("E:/datasets/fingerprint/processed")
ROOT = Path("E:/datasets/fingerprint/minexiii")
PATCH = 64


# ---------------------------------------------------------------- citra

_img_cache: dict[str, np.ndarray] = {}


def load_enhanced(name: str) -> np.ndarray:
    """Muat citra pada resolusi asli lalu samakan kontrasnya, dengan cache."""
    if name in _img_cache:
        return _img_cache[name]
    import cv2
    import minex_loader as ml

    idx = ml.build_index(ROOT)
    by = {im.name: im for im in idx["images"]}
    im = by[name]
    arr = ml.load_image(ROOT / "img" / name, im.width, im.height)
    arr = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(arr.astype(np.uint8))
    _img_cache[name] = arr
    return arr


def take_patch(img: np.ndarray, x: float, y: float, theta: float, size: int = PATCH):
    """Potong patch di sekitar (x, y) dan putar sebesar -theta."""
    import cv2

    h, w = img.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return None
    M = cv2.getRotationMatrix2D((float(x), float(y)), -math.degrees(float(theta)), 1.0)
    M[0, 2] += size / 2.0 - x
    M[1, 2] += size / 2.0 - y
    patch = cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
    if patch.std() < 6.0:
        return None
    return patch


# ---------------------------------------------------------------- model

class PatchNet(nn.Module):
    def __init__(self, width: int = 24, dim: int = 64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, width, 5, stride=2, padding=2), nn.BatchNorm2d(width), nn.ReLU(True),
            nn.Conv2d(width, width * 2, 3, padding=1), nn.BatchNorm2d(width * 2), nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, 3, padding=1), nn.BatchNorm2d(width * 4), nn.ReLU(True),
            nn.Conv2d(width * 4, width * 4, 3, padding=1), nn.BatchNorm2d(width * 4), nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(width * 4, 128), nn.ReLU(True), nn.Dropout(0.15),
            nn.Linear(128, dim),
        )

    def forward(self, x):
        return F.normalize(self.head(self.body(x)), p=2, dim=1)


# ---------------------------------------------------------------- dataset

class PositivePairDataset(Dataset):
    """Hanya pasangan positif, dengan jitter acak per pemanggilan.

    Batch yang seluruhnya positif membuat setiap pasangan lain di dalam batch
    otomatis menjadi negatif bagi InfoNCE, sehingga tidak perlu sampel negatif
    eksplisit dan tidak ada slot batch yang terbuang.
    """

    def __init__(self, pos, ms, seed=0, jitter=True):
        self.pos = pos
        self.ms = ms
        self.jitter = jitter
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, e: int):
        self.epoch = e

    def __len__(self):
        return len(self.pos)

    def __getitem__(self, idx):
        p = self.pos[idx]
        # benih bergantung epoch dan indeks, sehingga jitter berbeda tiap epoch
        rng = random.Random(self.seed * 100003 + self.epoch * 7919 + idx)

        def grab(name, i):
            img = load_enhanced(name)
            x, y, th = self.ms[name][i]
            if self.jitter:
                x += rng.uniform(-3.0, 3.0)
                y += rng.uniform(-3.0, 3.0)
                th += rng.uniform(-0.09, 0.09)
            pa = take_patch(img, x, y, th)
            if pa is None:
                # jangan pernah mengembalikan kotak hitam: ulangi tanpa jitter
                x0, y0, t0 = self.ms[name][i]
                pa = take_patch(img, x0, y0, t0)
            if pa is None:
                pa = np.zeros((PATCH, PATCH), np.uint8)
            return pa

        a = grab(p["img_a"], p["i"])
        b = grab(p["img_b"], p["j"])
        return (torch.from_numpy(a).float().div_(255.0).unsqueeze(0),
                torch.from_numpy(b).float().div_(255.0).unsqueeze(0))


def symmetric_info_nce(ea, eb, tau=0.07):
    """InfoNCE dua arah; setiap pasangan lain di batch menjadi negatif."""
    n = ea.shape[0]
    tgt = torch.arange(n, device=ea.device)
    logits = ea @ eb.t() / tau
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.t(), tgt))


def train(model, pos, ms, device, epochs, lr, bs, seed):
    ds = PositivePairDataset(pos, ms, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    hist = []
    for ep in range(epochs):
        ds.set_epoch(ep)
        dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=0, drop_last=True)
        model.train()
        tot, n = 0.0, 0
        for xa, xb in dl:
            xa, xb = xa.to(device, non_blocking=True), xb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                loss = symmetric_info_nce(model(xa), model(xb))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss) * xa.shape[0]
            n += xa.shape[0]
        sched.step()
        hist.append(tot / max(n, 1))
        print(f"    epoch {ep+1}/{epochs} loss {hist[-1]:.4f}", flush=True)
    return hist


# ---------------------------------------------------------------- evaluasi

@torch.no_grad()
def embed_image(model, name, ms, device):
    """Embed seluruh minutia satu citra; hasilnya di-cache per citra.

    Sebagian citra tidak menghasilkan minutiae sama sekali, sehingga tidak
    muncul di cache. Citra seperti itu tidak boleh menghentikan evaluasi:
    tanpa minutiae, pasangan tidak punya bukti dan skornya nol.
    """
    pts = ms.get(name)
    if pts is None or len(pts) == 0:
        return torch.zeros((0, 64), device=device), np.zeros(0, dtype=int)
    img = load_enhanced(name)
    batch, keep = [], []
    for i, (x, y, th) in enumerate(pts):
        pa = take_patch(img, x, y, th)
        if pa is None:
            continue
        batch.append(torch.from_numpy(pa).float().div_(255.0).unsqueeze(0))
        keep.append(i)
    if not batch:
        return torch.zeros((0, 64), device=device), np.zeros(0, dtype=int)
    x = torch.stack(batch).to(device)
    return model(x), np.asarray(keep)


@torch.no_grad()
def score_pair(ea, pa, ta, eb, pb, tb, max_dist=16.0, max_dtheta=30.0,
               min_sim=0.15, n_hyp=64, c=8.0):
    """Skor satu pasangan citra dari embedding minutiae yang sudah dihitung.

    Skor = jumlah kemiripan inlier 1-ke-1 / (min(n_a, n_b) + c).
    Penyebut min ditambah konstanta mencegah pasangan dengan sedikit minutia
    memperoleh skor tinggi karena kebetulan, tanpa menghukum tumpang tindih
    sebagian seperti penyebut akar(n_a * n_b).
    """
    na, nb = ea.shape[0], eb.shape[0]
    if na == 0 or nb == 0:
        return 0.0

    sim = (ea @ eb.t()).cpu().numpy()
    pa, pb = pa, pb
    ta, tb = ta, tb

    # hipotesis dari pasangan paling mirip
    k = min(n_hyp, sim.size)
    flat = np.argsort(sim, axis=None)[::-1][:k]

    best = 0.0
    for f in flat:
        i, j = np.unravel_index(f, sim.shape)
        dth = float(tb[j] - ta[i])
        c_, s_ = math.cos(dth), math.sin(dth)
        rel = pa - pa[i]
        moved = np.column_stack([rel[:, 0] * c_ + rel[:, 1] * s_,
                                 -rel[:, 0] * s_ + rel[:, 1] * c_]) + pb[j]

        d = np.hypot(pb[None, :, 0] - moved[:, None, 0], pb[None, :, 1] - moved[:, None, 1])
        ang = np.abs(((tb[None, :] - (ta[:, None] + dth) + np.pi) % (2 * np.pi)) - np.pi)
        ok = (d < max_dist) & (ang < np.radians(max_dtheta)) & (sim > min_sim)
        if not ok.any():
            continue

        cost = np.where(ok, -sim, 1e6)   # penugasan memaksimalkan kemiripan
        ri, ci = linear_sum_assignment(cost)
        sel = [(a_, b_) for a_, b_ in zip(ri, ci) if cost[a_, b_] < 1e6]
        if not sel:
            continue
        s = float(sum(sim[a_, b_] for a_, b_ in sel))
        s /= (min(na, nb) + c)
        best = max(best, s)
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(P / "mp2_fold0.json"))
    ap.add_argument("--cache", default=None, help="cache minutiae; default otomatis")
    ap.add_argument("--splits", default=str(P / "splits_clean.json"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--impostor-limit", type=int, default=2880,
                    help="pakai SEMUA impostor agar FMR presisi; 800 bawaan lama")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out", default=str(P / "scores_descriptor2.json"))
    args = ap.parse_args()

    dev = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    mp = json.loads(Path(args.pairs).read_text())

    from mine_minutiae_pairs_v2 import load_minutiae
    cache = Path(args.cache) if args.cache else None
    if cache is None:
        v2 = P / "minutiae_cache_v2.json"
        cache = v2 if v2.exists() else (P / "minutiae_cache.json")
    print(f"cache minutiae: {cache.name}", flush=True)
    ms = load_minutiae(cache)
    th = np.array([t for v in ms.values() for (_, _, t) in v])
    print(f"theta std {th.std():.3f}", flush=True)
    if th.std() < 0.01:
        print("PERINGATAN: orientasi seluruh minutia seragam. Kemungkinan cache lama",
              flush=True)
        print("yang menyimpan theta nol. Patch tidak akan terselaraskan arah, dan hasil",
              flush=True)
        print("tidak mewakili rancangan yang dimaksud. Pakai cache v2 atau perbaiki",
              flush=True)
        print("ekstraksi sebelum menafsirkan angka apa pun.", flush=True)

    splits = json.loads(Path(args.splits).read_text())
    s = [x for x in splits if x["fold"] == mp["fold"]][0]

    pos = mp["positives"]
    print(f"pasangan positif latih: {len(pos)}", flush=True)

    t0 = time.time()
    model = PatchNet(args.width, args.dim).to(dev)
    print(f"parameter: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    hist = train(model, pos, ms, dev, args.epochs, args.lr, args.batch_size, args.seed)
    print(f"latih selesai {time.time()-t0:.0f}s", flush=True)

    # KUNCI: matikan Dropout dan pakai statistik BatchNorm latihan
    model.eval()

    test = [(a, b, int(y)) for a, b, y in s["genuine_test"]]
    test += [(a, b, int(y)) for a, b, y in s["impostor_test"][: args.impostor_limit]]

    # Jaga-jaga sebelum menilai: pasangan yang citranya tidak ada di cache akan
    # memperoleh skor nol, dan skor nol pada kelas genuine merusak EER secara
    # diam-diam. Lebih baik berhenti daripada melaporkan angka yang salah.
    missing = [(a, b, y) for a, b, y in test
               if a not in ms or b not in ms or len(ms[a]) == 0 or len(ms[b]) == 0]
    n_g_missing = sum(1 for _, _, y in missing if y == 1)
    n_g_total = sum(1 for _, _, y in test if y == 1)
    if missing:
        frac = 100.0 * n_g_missing / max(n_g_total, 1)
        print(f"PERINGATAN: {len(missing)} pasangan uji tidak lengkap di cache "
              f"({n_g_missing}/{n_g_total} genuine = {frac:.1f}%)", flush=True)
        if frac > 5.0:
            print("BERHENTI: terlalu banyak genuine tanpa data. Angka EER akan "
                  "tampak baik padahal hanya mengukur pasangan yang kebetulan ada.",
                  flush=True)
            raise SystemExit(2)
        # sebagian kecil hilang: buang pasangan itu, jangan diberi skor nol
        test = [t for t in test if t not in set(missing)]

    print(f"evaluasi {len(test)} pasangan", flush=True)

    emb: dict[str, tuple] = {}

    def get(name):
        if name not in emb:
            e, keep = embed_image(model, name, ms, dev)
            if len(keep) == 0:
                emb[name] = (e, np.zeros((0, 2)), np.zeros(0))
            else:
                pts = ms[name]
                emb[name] = (e, pts[keep][:, :2], pts[keep][:, 2])
        return emb[name]

    scores, labels = [], []
    for n, (a, b, y) in enumerate(test):
        ea, pa, ta = get(a)
        eb, pb, tb = get(b)
        scores.append(score_pair(ea, pa, ta, eb, pb, tb))
        labels.append(y)
        if (n + 1) % 200 == 0:
            print(f"  {n+1}/{len(test)}", flush=True)

    out = {
        "method": "minutiae_descriptor_v2",
        "fold": mp["fold"],
        "labels": labels,
        "scores": scores,
        "n_genuine": int(sum(labels)),
        "n_impostor": int(len(labels) - sum(labels)),
        "config": {k: v for k, v in vars(args).items()},
        "cache_used": cache.name,
        "theta_std": float(th.std()),
        "train_loss": hist,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"\nSkor disimpan: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
