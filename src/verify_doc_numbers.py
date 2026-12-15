# -*- coding: utf-8 -*-
"""Periksa bahwa setiap angka di dokumen cocok dengan berkas hasil mentah.

Angka yang ditulis di naskah mudah menyimpang dari data ketika eksperimen
dijalankan ulang. Skrip ini membaca naskah Word, mengambil angka penting, lalu
membandingkannya dengan yang dihitung langsung dari berkas skor. Dipakai
sebelum menyerahkan naskah agar tidak ada klaim yang tidak berdasar.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

P = Path("E:/datasets/fingerprint/processed")
DOC = Path("C:/Users/FSOS/Documents/College/RisetInformatika/Repo/docs/HASIL_AKHIR.md")


def metrics(pre: str):
    from metrics import metrics_from_distances
    eers, aucs = [], []
    for f in range(5):
        fn = P / f"{pre}_fold{f}.json"
        if not fn.exists():
            return None
        d = json.loads(fn.read_text())
        r = metrics_from_distances(-np.array(d["scores"], float), np.array(d["labels"]))
        eers.append(r["eer"] * 100)
        aucs.append(r["roc_auc"])
    return np.array(eers), np.array(aucs)


def main() -> int:
    if not DOC.exists():
        print(f"GAGAL: naskah tidak ada: {DOC}")
        return 1

    # Markdown dibaca langsung; DOCX dibaca lewat zipfile agar skrip ini bisa
    # jalan di venv mana pun, tanpa bergantung pada python-docx
    if DOC.suffix.lower() == ".md":
        text = DOC.read_text(encoding="utf-8")
        text = re.sub(r"[*`|]", " ", text)
        text = re.sub(r"\s+", " ", text)
    else:
        import zipfile
        with zipfile.ZipFile(DOC) as z:
            xml = z.read("word/document.xml").decode("utf-8")
        # ambil seluruh isi teks, buang tag
        text = re.sub(r"<[^>]+>", " ", xml)
        text = re.sub(r"\s+", " ", text)

    # Naskah kini memakai angka v2 (orientasi sungguhan). Berkas lama theta nol
    # diarsipkan di arsip_theta0/ dan tidak boleh dibaca lagi.
    m = metrics("desc2v2")
    b = metrics("bfairv2")
    if not all([m, b]):
        print("GAGAL: berkas skor v2 tidak lengkap")
        return 1

    em, am = m
    ef, af = b

    checks = [
        ("EER model v2", em.mean(), f"{em.mean():.2f}".replace(".", ",")),
        ("EER baseline v2", ef.mean(), f"{ef.mean():.2f}".replace(".", ",")),
        ("AUC model v2", am.mean(), f"{am.mean():.4f}".replace(".", ",")),
        ("AUC baseline v2", af.mean(), f"{af.mean():.4f}".replace(".", ",")),
        ("selisih v2", ef.mean() - em.mean(), f"{ef.mean()-em.mean():.2f}".replace(".", ",")),
        ("std model v2", em.std(ddof=1), f"{em.std(ddof=1):.2f}".replace(".", ",")),
    ]

    # angka ablasi dan audit juga harus muncul di naskah
    abl_path = P / "ablation5_v2.json"
    if abl_path.exists():
        abl = json.loads(abl_path.read_text())
        for key, label in [("geometri", "ablasi geometri"), ("zncc", "ablasi zncc"),
                           ("penuh", "ablasi penuh")]:
            v = abl[key]["eer_mean"]
            checks.append((label, v, f"{v:.2f}".replace(".", ",")))
        gap = abl["zncc"]["eer_mean"] - abl["penuh"]["eer_mean"]
        checks.append(("selisih ZNCC-penuh", gap, f"{gap:.2f}".replace(".", ",")))

    print("=" * 66)
    print("PEMERIKSAAN ANGKA NASKAH TERHADAP BERKAS MENTAH")
    print("=" * 66)
    ok = True
    for label, val, needle in checks:
        found = needle in text
        print(f"  {'OK    ' if found else 'HILANG'}  {label:<26} {val:>8.4f}  cari '{needle}'")
        if not found:
            ok = False

    print()
    print("PUTUSAN:", "SEMUA ANGKA COCOK" if ok else "ADA ANGKA TIDAK DITEMUKAN")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
