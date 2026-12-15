# -*- coding: utf-8 -*-
"""Bangun korpus latih gabungan dari dataset FVC yang baru diunduh.

Tujuan: menambah jumlah pasangan genuine secara nyata. Dataset sebelumnya hanya
memberi 317 pasangan genuine per lipatan dari 40 subjek. FVC menambah 120 subjek
dari empat sensor berbeda dengan 7 pasangan genuine per subjek.

Rancangan pembagian data:
  - Seluruh subjek FVC dipakai sebagai data LATIH saja.
  - Subjek MINEX III (50 subjek) tetap menjadi satu-satunya data UJI.
  - Dengan demikian tidak ada subjek FVC yang masuk ke pengujian, sehingga
    hasil uji tetap sepenuhnya subject-independent terhadap MINEX III.

Keluaran: satu berkas npz berisi citra gabungan dan satu berkas json berisi
daftar pasangan latih tambahan.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

EXTRACT = Path("E:/datasets/fingerprint/fvc_extracted")
OUT = Path("E:/datasets/fingerprint/combined")
TARGET = 320  # ukuran sisi, sama dengan korpus utama


def load_gray(p: Path) -> np.ndarray | None:
    try:
        im = Image.open(p).convert("L")
    except Exception:
        return None
    w, h = im.size
    if w == 0 or h == 0:
        return None
    # pertahankan rasio seperti prapemrosesan korpus utama: sisi terpanjang 320
    s = TARGET / max(w, h)
    if s < 1.0:
        im = im.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.LANCZOS)
    return np.array(im, dtype=np.uint8)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    names, arrays, subjects = [], [], []
    pair_list = []

    dbs = sorted([d for d in EXTRACT.iterdir() if d.is_dir()])
    if not dbs:
        print("tidak ada dataset FVC yang sudah diekstrak")
        return 1

    for db in dbs:
        imgs = [p for p in db.rglob("*")
                if p.suffix.lower() in (".tif", ".tiff", ".bmp", ".png", ".jpg") and p.is_file()]
        groups: dict[str, list[Path]] = {}
        for p in imgs:
            m = re.match(r"^(\d+)_(\d+)$", p.stem)
            key = m.group(1) if m else p.stem
            groups.setdefault(key, []).append(p)

        added = 0
        for subj, paths in sorted(groups.items()):
            paths = sorted(paths)
            arrs = []
            for p in paths:
                a = load_gray(p)
                if a is None:
                    continue
                tag = f"{db.name}_s{subj}_i{p.stem}"
                names.append(tag)
                arrays.append(a)
                subjects.append(f"{db.name}_s{subj}")
                arrs.append((tag, a.shape))
            # pasangan genuine: semua kombinasi dalam satu jari
            tags = [t for t, _ in arrs]
            for i in range(len(tags)):
                for j in range(i + 1, len(tags)):
                    pair_list.append([tags[i], tags[j], 1])
            added += 1
        print(f"{db.name}: {added} subjek, {len(pair_list)} pasangan genuine kumulatif")

    # semua citra harus memiliki bentuk sama agar dapat ditumpuk
    shapes = {a.shape for a in arrays}
    if len(shapes) > 1:
        h = max(s[0] for s in shapes)
        w = max(s[1] for s in shapes)
        print(f"menyamakan bentuk ke {h}x{w} (ditemukan {len(shapes)} bentuk berbeda)")
        padded = []
        for a in arrays:
            canvas = np.zeros((h, w), dtype=np.uint8)
            canvas[: a.shape[0], : a.shape[1]] = a
            padded.append(canvas)
        arrays = padded

    stack = np.stack(arrays)
    np.savez_compressed(OUT / "fvc_images.npz", data=stack, names=np.array(names, dtype=object))
    (OUT / "fvc_pairs.json").write_text(json.dumps({
        "n_images": len(names),
        "n_subjects": len(set(subjects)),
        "n_genuine_pairs": len(pair_list),
        "pairs": pair_list,
        "note": "Seluruh entri di sini adalah data LATIH. Data uji tetap MINEX III.",
    }), encoding="utf-8")

    print()
    print(f"citra   : {len(names)}  bentuk {stack.shape[1:]}")
    print(f"subjek  : {len(set(subjects))}")
    print(f"genuine : {len(pair_list)}")
    print(f"disimpan: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
