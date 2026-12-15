#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pembaca MINEX III validation imagery.

Dataset ini berupa citra sidik jari mentah 8 bit tanpa header. Dimensi setiap
citra disimpan pada tabel metadata di minexiii_validation_data.h, bukan di
dalam berkas. Skrip ini membaca tabel tersebut lalu memasangkannya dengan
berkas .gray.

Struktur nama berkas: <encounter><subjek>_<jari>.gray
  encounter : 'a' atau 'b'  (dua kunjungan berbeda untuk orang yang sama)
  subjek    : tiga digit, mis. 001
  jari      : dua digit, mis. 02

PENTING: a001 dan b001 adalah ORANG YANG SAMA. Jumlah subjek sebenarnya 50,
bukan 100. Pasangan genuine adalah dua encounter pada (subjek, jari) yang sama.

Pemakaian:
    python minex_loader.py --root E:/datasets/fingerprint/minexiii --check
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NAME_RE = re.compile(r"^([a-z])(\d{3})_(\d{2})\.gray$")
# Entri metadata di minexiii_validation_data.h terbentang dua baris dan memakai
# konstanta simbolik, bukan bilangan:
#   {"a001_02.gray", {329, 503, MINEX_QUALITY_FAIR,
#       MINEX_FINGER_RIGHT_INDEX, MINEX_IMP_NONLIVESCAN_PLAIN}},
META_RE = re.compile(
    r'\{\s*"([a-z]\d{3}_\d{2}\.gray)"\s*,\s*\{\s*'
    r"(\d+)\s*,\s*(\d+)\s*,\s*(MINEX_QUALITY_\w+)\s*,\s*"
    r"(MINEX_FINGER_\w+)\s*,\s*(MINEX_IMP_\w+)\s*\}\s*\}",
    re.S,
)
# Pemetaan konstanta kualitas NIST ke skala numerik agar bisa diringkas.
QUALITY_SCALE = {
    "MINEX_QUALITY_FAIR": 1,
    "MINEX_QUALITY_GOOD": 2,
    "MINEX_QUALITY_VERYGOOD": 3,
    "MINEX_QUALITY_EXCELLENT": 4,
}


@dataclass(frozen=True)
class FingerprintImage:
    name: str
    encounter: str
    subject: str
    finger: str
    width: int
    height: int
    quality: int
    position: str
    impression: int

    @property
    def key(self) -> tuple[str, str]:
        """Identitas sebenarnya seorang jari: subjek dan jari."""
        return (self.subject, self.finger)


def parse_metadata(header_path: Path) -> dict[str, dict]:
    """Ambil tabel dimensi dari header C++ NIST.

    Hasil di-cache oleh build_index, sehingga parse berat ini tidak diulang
    untuk setiap citra.
    """
    text = header_path.read_text(encoding="utf-8", errors="replace")
    out: dict[str, dict] = {}
    for m in META_RE.finditer(text):
        name, w, h, q, finger, imp = m.groups()
        out[name] = {
            "width": int(w),
            "height": int(h),
            "quality": QUALITY_SCALE.get(q, 0),
            "quality_label": q,
            "position": finger,
            "impression": imp,
        }
    return out


def load_image(path: Path, width: int, height: int) -> np.ndarray:
    """Baca satu citra .gray menjadi array uint8 (height, width)."""
    raw = np.fromfile(path, dtype=np.uint8)
    expected = width * height
    if raw.size != expected:
        raise ValueError(
            f"{path.name}: ukuran {raw.size} tidak sama dengan {width}x{height}={expected}"
        )
    return raw.reshape(height, width)


_INDEX_CACHE: dict[str, dict] = {}


def build_index(root: Path) -> dict:
    """Bangun indeks citra, dengan cache per direktori akar.

    Dipanggil berulang kali selama ekstraksi; hasilnya sama setiap kali,
    sehingga penyimpanan sementara menghilangkan biaya parse header.
    """
    key = str(root)
    if key in _INDEX_CACHE:
        return _INDEX_CACHE[key]
    header = root / "minexiii_validation_data.h"
    img_dir = root / "img"
    if not header.exists():
        raise FileNotFoundError(f"header metadata tidak ditemukan: {header}")
    if not img_dir.is_dir():
        raise FileNotFoundError(f"folder citra tidak ditemukan: {img_dir}")

    meta = parse_metadata(header)
    images: list[FingerprintImage] = []
    missing_meta: list[str] = []
    missing_file: list[str] = []

    for path in sorted(img_dir.glob("*.gray")):
        m = NAME_RE.match(path.name)
        if not m:
            continue
        info = meta.get(path.name)
        if info is None:
            missing_meta.append(path.name)
            continue
        images.append(
            FingerprintImage(
                name=path.name,
                encounter=m.group(1),
                subject=m.group(2),
                finger=m.group(3),
                width=info["width"],
                height=info["height"],
                quality=info["quality"],
                position=info["position"],
                impression=info["impression"],
            )
        )

    by_finger: dict[tuple[str, str], dict[str, FingerprintImage]] = defaultdict(dict)
    for im in images:
        by_finger[im.key][im.encounter] = im

    genuine: list[tuple[str, str]] = []
    for key, per_enc in sorted(by_finger.items()):
        if "a" in per_enc and "b" in per_enc:
            genuine.append((per_enc["a"].name, per_enc["b"].name))

    result = {
        "root": str(root),
        "images": images,
        "by_finger": {k: dict(v) for k, v in by_finger.items()},
        "genuine_pairs": genuine,
        "missing_metadata": missing_meta,
        "missing_files": missing_file,
        "subjects": sorted({im.subject for im in images}),
    }
    _INDEX_CACHE[key] = result
    return result


def summarize(idx: dict) -> dict:
    images = idx["images"]
    by_finger = idx["by_finger"]
    encounters = defaultdict(int)
    for im in images:
        encounters[im.encounter] += 1
    sizes = defaultdict(int)
    for im in images:
        sizes[(im.width, im.height)] += 1
    n_imgs = len(images)
    total_pairs = n_imgs * (n_imgs - 1) // 2
    genuine = len(idx["genuine_pairs"])

    return {
        "images": n_imgs,
        "subjects": len(idx["subjects"]),
        "fingers": len(by_finger),
        "encounter_counts": dict(encounters),
        "genuine_pairs": genuine,
        "total_possible_pairs": total_pairs,
        "impostor_pairs": total_pairs - genuine,
        "distinct_sizes": len(sizes),
        "size_range": {
            "w_min": min(w for w, _ in sizes),
            "w_max": max(w for w, _ in sizes),
            "h_min": min(h for _, h in sizes),
            "h_max": max(h for _, h in sizes),
        },
        "missing_metadata": len(idx["missing_metadata"]),
        "quality_min": min(im.quality for im in images),
        "quality_max": max(im.quality for im in images),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="E:/datasets/fingerprint/minexiii")
    ap.add_argument("--check", action="store_true", help="baca semua citra untuk uji integritas")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    idx = build_index(Path(args.root))
    s = summarize(idx)

    print("=" * 64)
    print("MINEX III VALIDATION IMAGERY")
    print("=" * 64)
    print(f"Citra            : {s['images']}")
    print(f"Subjek           : {s['subjects']}  (a001 dan b001 orang yang sama)")
    print(f"Jari unik        : {s['fingers']}")
    print(f"Encounter        : {s['encounter_counts']}")
    print(f"Pasangan genuine : {s['genuine_pairs']}")
    print(f"Pasangan impostor: {s['impostor_pairs']}")
    print(f"Ukuran unik      : {s['distinct_sizes']}  rentang {s['size_range']}")
    print(f"Kualitas         : {s['quality_min']} sampai {s['quality_max']}")
    if s["missing_metadata"]:
        print(f"PERINGATAN: {s['missing_metadata']} berkas tanpa metadata")

    if args.check:
        print()
        print("Membaca ulang seluruh citra untuk verifikasi...")
        ok = 0
        bad = []
        for im in idx["images"]:
            p = Path(args.root) / "img" / im.name
            try:
                a = load_image(p, im.width, im.height)
                if a.dtype != np.uint8 or a.ndim != 2:
                    bad.append((im.name, "dtype/shape"))
                else:
                    ok += 1
            except Exception as e:
                bad.append((im.name, str(e)))
        print(f"  berhasil dibaca : {ok}/{s['images']}")
        print(f"  gagal           : {len(bad)}")
        for b in bad[:5]:
            print("   ", b)
        if bad:
            return 1

    if args.json:
        payload = dict(s)
        payload["genuine_pairs"] = idx["genuine_pairs"]
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nRingkasan disimpan: {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
