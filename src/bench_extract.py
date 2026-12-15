# -*- coding: utf-8 -*-
"""Uji laju ekstraksi minutiae pada beberapa jumlah proses.

Tujuan: cari jumlah proses yang benar-benar memberi percepatan. Ekstraksi
minutiae pyfing berat di CPU dan tampaknya tidak berskala linear; kalau begitu,
memakai 15 proses hanya memperlambat karena semua berebut inti.
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

P = Path("E:/datasets/fingerprint/processed")
ROOT = Path("E:/datasets/fingerprint/minexiii")


def init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def extract_one(name: str):
    import warnings
    warnings.filterwarnings("ignore")
    try:
        import pyfing as pf
        import minex_loader as ml

        idx = ml.build_index(ROOT)
        by = {im.name: im for im in idx["images"]}
        im = by[name]
        img = ml.load_image(ROOT / "img" / name, im.width, im.height)
        t0 = time.time()
        ms = pf.Leader().run(img)
        return name, len(ms), time.time() - t0
    except Exception as e:
        return name, -1, 0.0


def bench(names, n_workers):
    t0 = time.time()
    with Pool(n_workers, initializer=init_worker) as pool:
        res = list(pool.imap_unordered(extract_one, names, chunksize=1))
    el = time.time() - t0
    ok = [r for r in res if r[1] >= 0]
    per = [r[2] for r in ok]
    return el, len(ok), (sum(per) / len(per) if per else 0)


def main() -> int:
    # pakai citra yang belum ada di cache baru, supaya tidak mengulang pekerjaan
    parts = {p.stem.replace("part_", "") for p in (P / "minutiae_parts").glob("part_*.json")}
    old = json.loads((P / "minutiae_cache.json").read_text())
    todo = sorted(set(old) - parts)[:24]
    print(f"menguji {len(todo)} citra per konfigurasi")
    print()
    print(f"{'worker':>7} {'waktu':>8} {'ok':>4} {'rata2/citra':>13} {'citra/menit':>13}")
    print("-" * 50)
    results = {}
    for nw in [1, 2, 4, 8]:
        el, n, per = bench(todo, nw)
        rate = n / el * 60
        results[nw] = rate
        print(f"{nw:>7} {el:>7.1f}s {n:>4} {per:>12.1f}s {rate:>12.2f}")
    print()
    best = max(results, key=results.get)
    print(f"konfigurasi tercepat: {best} proses ({results[best]:.2f} citra/menit)")
    remaining = 797 - len(parts)
    print(f"sisa citra: {remaining}")
    print(f"perkiraan waktu pada {best} proses: {remaining/results[best]:.0f} menit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
