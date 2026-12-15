# -*- coding: utf-8 -*-
"""Penambangan pasangan patch berjangkar minutiae, versi 2.

Versi pertama salah secara mendasar: pergeseran antar dua citra diperkirakan
dari selisih centroid minutiae. Pada data MINEX III selisih itu meleset sekitar
41 piksel dari penyelarasan sebenarnya, jauh di atas ambang 14 piksel, sehingga
sebagian besar pasangan yang disebut "positif" sebenarnya tabrakan acak.

Versi ini memakai penyelarasan SE(2) sungguhan:
  - setiap pasangan minutiae diusulkan sebagai jangkar,
  - setiap usulan menghasilkan transformasi (dx, dy, dtheta),
  - jumlah inlier dihitung di bawah transformasi itu,
  - usulan dengan inlier terbanyak dipakai, lalu pencocokan 1-ke-1 dilakukan
    dengan optimizer penugasan, bukan greedy yang bergantung urutan.

Pasangan gambar hanya dipakai bila punya cukup inlier, sehingga label bersih.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

P = Path("E:/datasets/fingerprint/processed")


def load_minutiae(path: Path | None = None):
    """Muat cache minutiae (x, y, theta).

    Bila tidak ada berkas yang ditunjuk, dahulukan cache v2 yang memuat
    orientasi sungguhan. Memakai cache lama tanpa disadari akan mengembalikan
    theta nol untuk semua minutia, dan seluruh penyelarasan menjadi buta arah
    tanpa gejala apa pun.
    """
    if path is None:
        v2 = P / "minutiae_cache_v2.json"
        path = v2 if v2.exists() else (P / "minutiae_cache.json")
    src = Path(path)
    raw = json.loads(src.read_text())
    out = {}
    for name, ms in raw.items():
        arr = []
        for m in ms:
            if isinstance(m, dict):
                arr.append((float(m["x"]), float(m["y"]), float(m.get("theta", 0.0))))
            elif isinstance(m, (list, tuple)) and len(m) >= 3:
                arr.append((float(m[0]), float(m[1]), float(m[2])))
        if arr:
            out[name] = np.asarray(arr, dtype=np.float32)
    return out


def rotate_points(rel: np.ndarray, dth: float) -> np.ndarray:
    """Putar titik relatif sebesar dth pada koordinat layar (sumbu y ke bawah).

    pyfing menyimpan arah searah jarum jam pada koordinat gambar, sehingga
    rotasi standar [x c - y s, x s + y c] justru berputar ke arah yang salah
    dan menggandakan galat. Bentuk di bawah ini yang benar untuk koordinat
    layar dengan y ke bawah.
    """
    c, s = math.cos(dth), math.sin(dth)
    return np.column_stack([rel[:, 0] * c + rel[:, 1] * s,
                            -rel[:, 0] * s + rel[:, 1] * c])


def propose(ma: np.ndarray, mb: np.ndarray, i: int, j: int):
    """Transformasi yang membawa minutia i dari A tepat ke minutia j dari B."""
    dx = mb[j, 0] - ma[i, 0]
    dy = mb[j, 1] - ma[i, 1]
    dth = mb[j, 2] - ma[i, 2]
    return dx, dy, dth


def count_inliers(ma, mb, dx, dy, dth, max_dist, max_dtheta, pivot):
    """Hitung inlier di bawah satu transformasi, kembalikan pasangan 1-ke-1.

    Rotasi HARUS mengelilingi titik jangkar, bukan minutia pertama. Memakai
    ma[0] sebagai pusat rotasi baru tampak benar selama dth bernilai nol, tetapi
    begitu orientasi sungguhan dipakai, setiap hipotesis yang berputar akan
    meleset dari mb[j] dan seluruh inlier hilang.
    """
    rel = ma[:, :2] - np.asarray(pivot, dtype=ma.dtype)
    c_, s_ = math.cos(dth), math.sin(dth)
    moved = np.column_stack([rel[:, 0] * c_ + rel[:, 1] * s_,
                             -rel[:, 0] * s_ + rel[:, 1] * c_]) + np.asarray(pivot) + np.array([dx, dy])

    d = np.hypot(mb[None, :, 0] - moved[:, None, 0], mb[None, :, 1] - moved[:, None, 1])
    ang = np.abs(((mb[None, :, 2] - (ma[:, None, 2] + dth) + np.pi) % (2 * np.pi)) - np.pi)
    ok = (d < max_dist) & (ang < np.radians(max_dtheta))
    if not ok.any():
        return []

    cost = np.where(ok, d, 1e6)
    ri, ci = linear_sum_assignment(cost)
    return [(int(a), int(b)) for a, b in zip(ri, ci) if cost[a, b] < 1e6]


def align_and_match(ma, mb, max_dist=14.0, max_dtheta=30.0, min_inliers=6, max_hyp=400):
    """Cari transformasi terbaik lalu kembalikan pasangan minutiae 1-ke-1."""
    if len(ma) < min_inliers or len(mb) < min_inliers:
        return []

    # usulan jangkar: batasi jumlahnya agar tetap cepat
    rng = np.random.default_rng(0)
    pairs = [(i, j) for i in range(len(ma)) for j in range(len(mb))]
    if len(pairs) > max_hyp:
        idx = rng.choice(len(pairs), max_hyp, replace=False)
        pairs = [pairs[k] for k in idx]

    best, best_n = [], 0
    for i, j in pairs:
        dx, dy, dth = propose(ma, mb, i, j)
        m = count_inliers(ma, mb, dx, dy, dth, max_dist, max_dtheta, ma[i, :2])
        if len(m) > best_n:
            best_n, best = len(m), m

    return best if best_n >= min_inliers else []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=None, help="default: minutiae_cache_v2.json bila ada")
    ap.add_argument("--splits", default=str(P / "splits_clean.json"))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--max-dist", type=float, default=14.0)
    ap.add_argument("--max-dtheta", type=float, default=30.0)
    ap.add_argument("--min-inliers", type=int, default=6)
    ap.add_argument("--out", default=str(P / "minutiae_pairs_fold0.json"))
    args = ap.parse_args()

    ms = load_minutiae(args.cache)
    splits = json.loads(Path(args.splits).read_text())
    s = [x for x in splits if x["fold"] == args.fold][0]

    print(f"citra dengan minutiae: {len(ms)}")
    th = np.array([t for v in ms.values() for (_, _, t) in v])
    print(f"theta: std {th.std():.3f} (0 berarti cache lama yang cacat)")

    pos, neg = [], []
    n_pos_img = n_neg_img = 0
    per_pair = []

    print("\nmencari pasangan positif (genuine_train)...", flush=True)
    for a, b, _ in s["genuine_train"]:
        if a not in ms or b not in ms:
            continue
        m = align_and_match(ms[a], ms[b], args.max_dist, args.max_dtheta, args.min_inliers)
        if m:
            n_pos_img += 1
            per_pair.append(len(m))
            for i, j in m:
                pos.append({"img_a": a, "img_b": b, "i": i, "j": j})

    print("mencari pasangan negatif (impostor_train)...", flush=True)
    rng = np.random.default_rng(1)
    for a, b, _ in s["impostor_train"]:
        if a not in ms or b not in ms:
            continue
        m = align_and_match(ms[a], ms[b], args.max_dist, args.max_dtheta, args.min_inliers)
        # untuk negatif, pasangan yang secara geometri cocok tetap dipakai
        # sebagai "negatif sulit": patch-nya mirip tetapi identitas berbeda
        if m:
            n_neg_img += 1
            for i, j in m[:6]:
                neg.append({"img_a": a, "img_b": b, "i": i, "j": j})
        else:
            # negatif acak bila tidak ada kecocokan geometris
            for _ in range(2):
                i = int(rng.integers(0, len(ms[a])))
                j = int(rng.integers(0, len(ms[b])))
                neg.append({"img_a": a, "img_b": b, "i": i, "j": j})

    per = np.array(per_pair) if per_pair else np.zeros(1)
    print()
    print("=" * 62)
    print("PENAMBANGAN VERSI 2 (SE(2) + 1-ke-1 + konsensus)")
    print("=" * 62)
    print(f"pasangan gambar genuine latih : {len(s['genuine_train'])}")
    print(f"  yang lolos konsensus        : {n_pos_img}")
    print(f"  rata-rata minutiae cocok    : {per.mean():.1f} (median {np.median(per):.1f})")
    print(f"pasangan patch POSITIF        : {len(pos)}")
    print(f"  pengganda vs 317            : {len(pos)/max(len(s['genuine_train']),1):.1f}x")
    print(f"pasangan patch NEGATIF        : {len(neg)}")
    print(f"  impostor dgn kecocokan geom : {n_neg_img} (negatif sulit)")

    if per.mean() < 4:
        print("\nPERINGATAN: terlalu sedikit. Longgarkan --max-dist atau --min-inliers.")
    elif per.mean() > 45:
        print("\nPERINGATAN: terlalu banyak, kemungkinan label kotor.")

    out = {
        "fold": args.fold,
        "version": 2,
        "params": vars(args) | {"cache": str(args.cache)},
        "n_positives": len(pos),
        "n_negatives": len(neg),
        "n_image_pairs_total": len(s["genuine_train"]),
        "n_image_pairs_matched": n_pos_img,
        "mean_matches_per_pair": float(per.mean()),
        "positives": pos,
        "negatives": neg,
    }
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"\nDisimpan: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
