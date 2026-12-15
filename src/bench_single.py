# -*- coding: utf-8 -*-
"""Ukur waktu ekstraksi minutiae pyfing secara jujur, termasuk pemanasan.

Pemanasan penting: panggilan pertama memuat TensorFlow dan menginisialisasi
kernel, sehingga angka pertama bukan ukuran laju sebenarnya.
"""
import os
import time
import warnings

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import pyfing as pf

import minex_loader as ml
from pathlib import Path

root = Path("E:/datasets/fingerprint/minexiii")
idx = ml.build_index(root)
by = {im.name: im for im in idx["images"]}

names = ["a006_02.gray", "a006_03.gray", "b006_02.gray"]
for n in names:
    im = by[n]
    a = ml.load_image(root / "img" / n, im.width, im.height)
    print(f"{n} shape={a.shape}", flush=True)

# pemanasan
im = by[names[0]]
a = ml.load_image(root / "img" / names[0], im.width, im.height)
t = time.time()
pf.Leader().run(a)
print(f"pemanasan: {time.time()-t:.1f}s", flush=True)

# pengukuran
times = []
for n in names:
    im = by[n]
    a = ml.load_image(root / "img" / n, im.width, im.height)
    t = time.time()
    ms = pf.Leader().run(a)
    el = time.time() - t
    times.append(el)
    print(f"  {n}: {el:.1f}s  minutiae={len(ms)}", flush=True)

avg = sum(times) / len(times)
print()
print(f"rata-rata setelah pemanasan: {avg:.1f}s per citra")
print(f"laju satu proses: {60/avg:.2f} citra/menit")
print(f"797 citra pada 1 proses: {797*avg/60:.0f} menit")
print(f"797 citra pada 4 proses: {797*avg/60/4:.0f} menit (jika skala linear)")
print(f"797 citra pada 15 proses: {797*avg/60/15:.0f} menit (jika skala linear)")
