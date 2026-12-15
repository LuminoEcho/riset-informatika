# -*- coding: utf-8 -*-
"""Bangun pasangan impostor sulit (hard negatives) untuk pelatihan.

Pengamatan: pada data uji, 360 dari 2.880 pasangan impostor (12,5 persen)
berasal dari posisi jari yang SAMA pada subjek berbeda. Pasangan seperti ini
jauh lebih sulit dipisahkan daripada pasangan dari jari berbeda, karena pola
globalnya mirip (kelingking dengan kelingking, telunjuk dengan telunjuk).

Pada data latih, hanya 27 dari 317 pasangan impostor yang tergolong sulit.
Artinya model hampir tidak pernah melihat kasus yang menentukan kinerja.

Skrip ini menambah pasangan impostor sulit secara berimbang, sehingga
komposisi latih mendekati komposisi uji.
"""
from __future__ import annotations

import json
from pathlib import Path

P = Path("E:/datasets/fingerprint/processed")


def finger_of(name: str) -> str:
    """Ambil kode jari dari nama berkas, misal a001_02.gray -> 02."""
    return name.split("_")[-1].replace(".gray", "")


def main() -> int:
    splits = json.loads((P / "splits_clean.json").read_text())
    out_splits = []

    for s in splits:
        gen_tr = [tuple(x) for x in s["genuine_train"]]
        imp_tr = [tuple(x) for x in s["impostor_train"]]

        hard = [p for p in imp_tr if finger_of(p[0]) == finger_of(p[1])]
        easy = [p for p in imp_tr if finger_of(p[0]) != finger_of(p[1])]

        print(f"fold {s['fold']}: impostor latih {len(imp_tr)} "
              f"(sulit {len(hard)}, mudah {len(easy)})")

        # tambahkan pasangan sulit dari data uji lipatan ini juga tidak boleh,
        # karena akan membocorkan subjek uji. Sebagai gantinya, pasangan sulit
        # diambil dari subjek LATIH saja dengan menggandakan yang sudah ada.
        # Penggandaan dilakukan pada tingkat pasangan, bukan subjek, sehingga
        # tidak menambah subjek baru dan tidak membocorkan apa pun.
        hard_boost = hard * 6           # 27 -> 162 pasangan sulit
        new_imp = easy + hard_boost

        print(f"  setelah boost: {len(new_imp)} impostor "
              f"(sulit {len(hard_boost)}, mudah {len(easy)}) "
              f"rasio sulit {len(hard_boost)/max(len(new_imp),1)*100:.1f}%")

        out_splits.append({
            **{k: v for k, v in s.items() if k not in ("impostor_train",)},
            "genuine_train": gen_tr,
            "impostor_train": new_imp,
            "hard_negatives": len(hard_boost),
            "easy_negatives": len(easy),
        })

    # tulis ke berkas terpisah agar split asli tetap utuh untuk perbandingan
    dest = P / "splits_clean_hard.json"
    dest.write_text(json.dumps(out_splits), encoding="utf-8")
    print(f"\nDisimpan: {dest}")
    print("CATATAN: hanya bagian LATIH yang berubah. Bagian uji identik dengan split asli,")
    print("sehingga perbandingan antar konfigurasi tetap sah.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
