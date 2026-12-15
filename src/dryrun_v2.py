# -*- coding: utf-8 -*-
"""Uji kering: pastikan setiap perintah pada run_v2_final.bat dapat dijalankan.

Menjalankan pipeline semalam hanya untuk menemukan salah nama argumen adalah
pemborosan. Skrip ini memanggil setiap skrip dengan --help untuk memastikan
argumen yang dipakai batch benar-benar diterima, lalu memastikan berkas cache
dan berkas masukan yang diharapkan memang ada.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PY = r"E:\Projects\magang\tdd-fingerprint-datasystem\.venv-gpu\Scripts\python.exe"
SRC = Path(r"C:\Users\FSOS\Documents\College\RisetInformatika\Repo\src")
OUT = Path(r"E:\datasets\fingerprint\processed")

# argumen yang dipakai batch, per skrip
CHECKS = {
    "mine_minutiae_pairs_v2.py": ["--cache", "--fold", "--out"],
    "train_descriptor_v2.py": ["--cache", "--pairs", "--epochs", "--batch-size",
                               "--lr", "--impostor-limit", "--out"],
    "baseline_fair.py": ["--cache", "--fold", "--max-dist", "--out"],
    "stats_pooled.py": ["--model", "--baseline", "--n-boot"],
    "ablation5.py": ["--cache", "--folds", "--out"],
    "audit_adversarial.py": ["--cache", "--fold"],
}


def main() -> int:
    ok = True
    print("=" * 66)
    print("UJI KERING ARGUMEN")
    print("=" * 66)
    for script, flags in CHECKS.items():
        path = SRC / script
        if not path.exists():
            print(f"  HILANG  {script}")
            ok = False
            continue
        r = subprocess.run([PY, str(path), "--help"], cwd=str(SRC),
                           capture_output=True, text=True, errors="replace")
        text = (r.stdout or "") + (r.stderr or "")
        missing = [f for f in flags if f not in text]
        if r.returncode != 0:
            print(f"  GAGAL   {script}: --help keluar {r.returncode}")
            ok = False
        elif missing:
            print(f"  KURANG  {script}: tidak menerima {missing}")
            ok = False
        else:
            print(f"  OK      {script} menerima semua argumen")

    print()
    print("=" * 66)
    print("BERKAS YANG DIBUTUHKAN")
    print("=" * 66)
    need = [
        (SRC / "splits_clean.json", False),
        (OUT / "splits_clean.json", False),
        (OUT / "minutiae_cache.json", False),
    ]
    for p, must in need:
        if p.exists():
            print(f"  ADA     {p}")
        else:
            print(f"  {'HILANG ' if must else 'belum  '} {p}")
            if must:
                ok = False
    for f in range(5):
        p = OUT / f"mp2_fold{f}.json"
        if not p.exists():
            print(f"  HILANG  {p} (diperlukan untuk latihan)")
            ok = False

    print()
    print("PUTUSAN:", "SIAP" if ok else "ADA MASALAH, perbaiki sebelum menjalankan")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
