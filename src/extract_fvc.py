# -*- coding: utf-8 -*-
"""Ekstrak arsip FVC dan laporkan isinya.

Tujuan: memastikan setiap arsip benar-benar berisi citra sidik jari dan
menghitung berapa subjek serta pasangan genuine yang dapat dibentuk.

Struktur FVC standar: <db>/<subjek>_<jari>.tif, 8 citra per jari.
Nama berkas seperti 101_1.tif .. 101_8.tif berarti subjek 101, citra ke-1..8.
"""
from __future__ import annotations

import re
import zipfile
from collections import defaultdict
from pathlib import Path

FVC = Path("E:/datasets/fingerprint/fvc")
EXTRACT = Path("E:/datasets/fingerprint/fvc_extracted")


def main() -> int:
    EXTRACT.mkdir(parents=True, exist_ok=True)
    archives = sorted(FVC.glob("*.zip"))
    if not archives:
        print("tidak ada arsip")
        return 1

    print(f"{'arsip':<16}{'berkas':>8}{'subjek':>8}{'genuine':>9}{'impostor':>10}  keterangan")
    print("-" * 78)
    total_gen = total_imp = 0
    per_db = {}

    for z in archives:
        name = z.stem
        dest = EXTRACT / name
        if not dest.exists():
            with zipfile.ZipFile(z) as zf:
                zf.extractall(dest)

        # cari semua berkas citra
        imgs = [p for p in dest.rglob("*")
                if p.suffix.lower() in (".tif", ".tiff", ".bmp", ".png", ".jpg")
                and p.is_file()]
        if not imgs:
            print(f"{name:<16}{0:>8}  TIDAK ADA CITRA")
            continue

        # kelompokkan per subjek dan per jari
        # format nama: 101_1.tif .. (subjek 101, citra 1)
        groups = defaultdict(list)
        for p in imgs:
            m = re.match(r"^(\d+)_(\d+)$", p.stem)
            if m:
                groups[m.group(1)].append(p)
            else:
                groups[p.stem].append(p)

        n_subj = len(groups)
        genuine = sum(max(0, len(v) - 1) for v in groups.values())
        # impostor: satu pasangan antar subjek berurutan, cukup untuk gambaran
        subj_list = sorted(groups)
        impostor = 0
        for a, b in zip(subj_list, subj_list[1:]):
            impostor += len(groups[a]) * len(groups[b])

        per_db[name] = {"n_images": len(imgs), "n_subjects": n_subj,
                        "genuine": genuine, "impostor_adjacent": impostor,
                        "path": str(dest)}
        total_gen += genuine
        total_imp += impostor
        print(f"{name:<16}{len(imgs):>8}{n_subj:>8}{genuine:>9}{impostor:>10}  ok")

    print("-" * 78)
    print(f"{'TOTAL':<16}{sum(v['n_images'] for v in per_db.values()):>8}"
          f"{sum(v['n_subjects'] for v in per_db.values()):>8}"
          f"{total_gen:>9}{total_imp:>10}")
    print()
    print("Catatan: 'genuine' = pasangan yang mungkin dalam satu jari (n-1 per jari).")
    print("Untuk FVC, tiap subjek hanya satu jari, jadi genuine per jari = 7 (8 citra).")

    import json
    (EXTRACT / "manifest.json").write_text(json.dumps(per_db, indent=2), encoding="utf-8")
    print(f"\nManifest: {EXTRACT / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
