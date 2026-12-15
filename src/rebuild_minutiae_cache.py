# -*- coding: utf-8 -*-
"""Bangun ulang cache minutiae: tetap, hemat memori, dan dapat dilanjutkan.

Pelajaran dari percobaan sebelumnya:
  - 15 proses dengan imap_unordered membuat semua proses memuat TensorFlow
    sekaligus dan saling berebut, sehingga laju agregat justru turun.
  - Mengirim hasil lewat antrean multiproses membebani memori.
  - Menulis satu berkas bagian per citra aman dan memungkinkan melanjutkan.

Konfigurasi: sejumlah proses tetap, tiap proses mengambil nama citra dari
antrean bersama dan menulis sendiri berkas bagiannya. Proses induk tidak
menerima data apa pun, hanya memantau berkas.
"""
from __future__ import annotations

import json
import os
import time
from multiprocessing import Process, Queue
from pathlib import Path

P = Path("E:/datasets/fingerprint/processed")
ROOT = Path("E:/datasets/fingerprint/minexiii")
PARTS = P / "minutiae_parts"
N_WORKERS = 6


def worker(q, wid: int):
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"

    import warnings
    warnings.filterwarnings("ignore")
    import pyfing as pf
    import minex_loader as ml

    idx = ml.build_index(ROOT)
    by = {im.name: im for im in idx["images"]}

    while True:
        name = q.get()
        if name is None:
            break
        dest = PARTS / f"part_{name}.json"
        if dest.exists():
            continue
        try:
            im = by[name]
            img = ml.load_image(ROOT / "img" / name, im.width, im.height)
            out = []
            for m in pf.Leader().run(img):
                if hasattr(m, "x"):
                    out.append([float(m.x), float(m.y), float(m.direction)])
                elif isinstance(m, (tuple, list)) and len(m) >= 3:
                    out.append([float(m[0]), float(m[1]), float(m[2])])
            dest.write_text(json.dumps(out))
        except Exception as exc:
            # Tulis penanda galat, bukan senyap "[]". Daftar kosong yang
            # ditulis karena kegagalan tidak dapat dibedakan dari sidik jari
            # yang memang tidak berminutiae, dan perbedaan itu penting:
            # kegagalan harus dilaporkan, bukan dianggap hasil sah.
            dest.write_text(json.dumps({"error": str(exc)[:200]}))
            if i == 0:
                print(f"  GALAT {name}: {exc}", flush=True)


def main() -> int:
    PARTS.mkdir(exist_ok=True)
    old = json.loads((P / "minutiae_cache.json").read_text())
    names = sorted(old.keys())
    done = {p.stem.replace("part_", "") for p in PARTS.glob("part_*.json")}
    todo = [n for n in names if n not in done]

    print(f"target {len(names)} citra | selesai {len(done)} | sisa {len(todo)}", flush=True)
    if not todo:
        return finalize(names)

    q: Queue = Queue()
    W = N_WORKERS
    procs = [Process(target=worker, args=(q, i), daemon=False) for i in range(W)]

    # isi antrean lebih dulu, lalu kirim sisanya bertahap dari induk
    feed = todo[: W * 2]
    for n in feed:
        q.put(n)
    ptr = len(feed)

    for p in procs:
        p.start()

    t0 = time.time()
    base = len(done)
    total_sent = len(feed)
    while any(p.is_alive() for p in procs):
        time.sleep(15)
        # jaga antrean tetap terisi
        pending = q.qsize()
        while pending < W and ptr < len(todo):
            q.put(todo[ptr])
            ptr += 1
            pending += 1
            total_sent += 1
        cur = len(list(PARTS.glob("part_*.json"))) - base
        el = time.time() - t0
        rate = cur / el * 60 if el > 0 else 0
        remain = len(todo) - cur
        eta = remain / rate if rate > 0 else 0
        print(f"  {base+cur}/{len(names)}  {rate:.1f} citra/menit  sisa ~{eta:.0f} menit", flush=True)

    # tutup
    for _ in range(W):
        q.put(None)
    for p in procs:
        p.join()
    return finalize(names)


def finalize(names) -> int:
    import numpy as np

    merged = {}
    errors = {}
    for p in PARTS.glob("part_*.json"):
        name = p.stem.replace("part_", "")
        raw = json.loads(p.read_text())
        if isinstance(raw, dict) and "error" in raw:
            errors[name] = raw["error"]
            merged[name] = []
        else:
            merged[name] = raw

    thetas = [t for v in merged.values() for (_, _, t) in v]
    arr = np.array(thetas) if thetas else np.zeros(1)

    print()
    print("=" * 60)
    print("VERIFIKASI CACHE BARU")
    print("=" * 60)
    print(f"citra: {len(merged)} / {len(names)}")
    print(f"total minutiae: {len(arr)}")
    print(f"theta: min {arr.min():.3f} max {arr.max():.3f} std {arr.std():.3f}")
    print(f"theta unik: {len(np.unique(np.round(arr, 3)))}")
    print(f"citra kosong: {sum(1 for v in merged.values() if not v)}")
    if errors:
        print(f"GALAT pada {len(errors)} citra (bukan kosong sungguhan):")
        for k, v in list(errors.items())[:5]:
            print(f"  {k}: {v}")
        print("GAGAL: ada citra yang gagal diekstrak, jalankan ulang.")
        return 1
    if len(merged) < len(names):
        print(f"PERINGATAN: {len(names)-len(merged)} citra belum selesai. Jalankan ulang.")
        return 1
    if arr.std() < 0.01:
        print("GAGAL: theta seragam, perbaikan tidak berhasil.")
        return 1
    print("LULUS: orientasi beragam.")

    dest = P / "minutiae_cache_v2.json"
    dest.write_text(json.dumps(merged), encoding="utf-8")
    print(f"Disimpan: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
