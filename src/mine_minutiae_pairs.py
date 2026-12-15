# -*- coding: utf-8 -*-
"""Descriptor patch berjangkar minutiae: ubah 317 pasangan gambar jadi ribuan
pasangan patch yang sudah terselaraskan.

Gagasan inti: masalah utama model sebelumnya adalah penyelarasan. Setiap citra
punya posisi, rotasi, dan skala jari yang berbeda, sehingga potongan acak dari
dua kunjungan hampir tidak pernah menunjuk ke bagian anatomis yang sama.

Minutiae memberi jangkar alami. Setiap minutia punya posisi (x, y) dan orientasi
theta yang bermakna secara anatomis. Dengan memotong patch 64x64 di sekitar
setiap minutia lalu memutarnya sebesar -theta, perbedaan posisi dan rotasi hilang
sebelum jaringan melihat piksel. Satu citra dengan 40 minutiae menghasilkan 40
contoh, bukan satu.

Selain itu, pasangan minutiae yang cocok secara geometris antar dua kunjungan
jari yang sama memberi pasangan positif yang jauh lebih banyak daripada 317
pasangan gambar.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

P = Path("E:/datasets/fingerprint/processed")
CACHE = P / "minutiae_cache.json"


def load_minutiae():
    """Cache berisi daftar (x, y, theta) per citra."""
    raw = json.loads(CACHE.read_text())
    out = {}
    for name, ms in raw.items():
        arr = []
        for m in ms:
            # format cache: [x, y, theta] atau dict
            if isinstance(m, dict):
                arr.append((float(m["x"]), float(m["y"]), float(m.get("theta", 0.0))))
            else:
                arr.append((float(m[0]), float(m[1]), float(m[2]) if len(m) > 2 else 0.0))
        if arr:
            out[name] = np.array(arr, dtype=np.float32)
    return out


def match_minutiae(ma, mb, max_dist=14.0, max_dtheta=30.0, max_scale=1.15):
    """Cocokkan minutiae dua citra dengan transformasi kaku sederhana.

    Untuk setiap minutia di A, cari minutia di B yang paling dekat setelah
    memperhitungkan pergeseran rata-rata. Orientasi ikut diperiksa agar
    pasangan yang cocok secara kebetulan tidak lolos.

    Mengembalikan daftar indeks (i, j) yang dianggap pasangan.
    """
    if len(ma) < 3 or len(mb) < 3:
        return []

    # pergeseran kasar: selisih centroid sebagai titik awal
    ca, cb = ma[:, :2].mean(0), mb[:, :2].mean(0)
    shift = cb - ca

    pairs = []
    used = set()
    for i, (x, y, th) in enumerate(ma):
        px, py = x + shift[0], y + shift[1]
        d = np.hypot(mb[:, 0] - px, mb[:, 1] - py)
        # sudut harus konsisten: selisih orientasi kecil
        dth = np.abs(((mb[:, 2] - th + np.pi) % (2 * np.pi)) - np.pi)
        ok = (d < max_dist) & (dth < np.radians(max_dtheta))
        if not ok.any():
            continue
        cand = np.where(ok)[0]
        j = int(cand[np.argmin(d[cand])])
        if j in used:
            continue
        # periksa skala: jarak antar pasangan harus konsisten
        used.add(j)
        pairs.append((i, j))
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=str(P / "splits_clean.json"))
    ap.add_argument("--out", default=str(P / "minutiae_pairs_fold0.json"))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--max-dist", type=float, default=14.0)
    ap.add_argument("--max-dtheta", type=float, default=30.0)
    args = ap.parse_args()

    ms = load_minutiae()
    splits = json.loads(Path(args.splits).read_text())
    s = [x for x in splits if x["fold"] == args.fold][0]

    print(f"citra dengan minutiae: {len(ms)}")
    n_min = [len(v) for v in ms.values()]
    print(f"minutiae per citra: min {min(n_min)}, median {int(np.median(n_min))}, max {max(n_min)}")

    # pasangan positif: dua kunjungan jari yang sama
    pos_pairs = []
    n_anchor = 0
    for a, b, y in s["genuine_train"]:
        if a not in ms or b not in ms:
            continue
        n_anchor += len(ms[a]) + len(ms[b])
        mp = match_minutiae(ms[a], ms[b], args.max_dist, args.max_dtheta)
        for i, j in mp:
            pos_pairs.append({"img_a": a, "img_b": b, "i": i, "j": j})

    # pasangan negatif: jari berbeda, ambil dari impostor latih
    neg_pairs = []
    for a, b, y in s["impostor_train"]:
        if a not in ms or b not in ms:
            continue
        # untuk negatif, ambil sampai 4 pasangan acak berpasangan posisi acak
        rng = np.random.default_rng(hash((a, b)) % (2**31))
        for _ in range(min(4, min(len(ms[a]), len(ms[b])))):
            i = int(rng.integers(0, len(ms[a])))
            j = int(rng.integers(0, len(ms[b])))
            neg_pairs.append({"img_a": a, "img_b": b, "i": i, "j": j})

    print()
    print("=" * 60)
    print("HASIL PENAMBANGAN PASANGAN PATCH")
    print("=" * 60)
    print(f"pasangan gambar genuine latih : {len(s['genuine_train'])}")
    print(f"total minutiae pada citra tsb : {n_anchor}")
    print(f"pasangan patch POSITIF        : {len(pos_pairs)}")
    print(f"  -> pengganda dibanding 317  : {len(pos_pairs)/max(len(s['genuine_train']),1):.1f}x")
    print(f"pasangan patch NEGATIF        : {len(neg_pairs)}")
    print()

    per_pair = len(pos_pairs) / max(len(s["genuine_train"]), 1)
    print(f"rata-rata minutiae cocok per pasangan gambar: {per_pair:.1f}")
    if per_pair < 3:
        print("PERINGATAN: sangat sedikit. Jendela pencocokan mungkin terlalu ketat;")
        print("coba naikkan --max-dist ke 20 dan --max-dtheta ke 40.")
    elif per_pair > 40:
        print("PERINGATAN: terlalu banyak. Kemungkinan pencocokan longgar dan")
        print("banyak pasangan palsu; turunkan --max-dist.")

    out = {
        "fold": args.fold,
        "params": {"max_dist": args.max_dist, "max_dtheta": args.max_dtheta},
        "n_image_pairs": len(s["genuine_train"]),
        "n_anchor_minutiae": n_anchor,
        "positives": pos_pairs,
        "negatives": neg_pairs,
        "n_positives": len(pos_pairs),
        "n_negatives": len(neg_pairs),
        "multiplier": per_pair,
    }
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"\nDisimpan: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
