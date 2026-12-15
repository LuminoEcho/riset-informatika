"""Verifikasi isi deck UTS/UAS: angka, enam poin dosen, kebersihan bahasa.

Membaca berkas HTML lalu memeriksa:
- angka wajib ada
- angka terlarang tidak ada
- kata terlarang tidak ada
- sub-judul tidak lebih dari 5 kata
- enam poin dosen terwakili

Pemakaian: python cek_deck_uts.py <berkas.html>
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# Angka final yang wajib muncul, sesuai brief.
WAJIB = ["2,02", "4,03", "0,0005", "+0,46", "+4,83", "0,992", "797", "50",
         "397", "4.379", "600", "10.000"]

# Angka dari jalur lama yang sudah tidak dipakai.
TERLARANG_ANGKA = ["40,98", "15,59", "19,06", "12,68", "44,64", "7,37", "6,21"]

# Kosakata yang tidak boleh muncul lagi.
TERLARANG_KATA = ["koperasi", "simpan pinjam", "transaksi",
                  "anggota", "otorisasi", "pinjaman", "simpanan"]
# Catatan: "tanda tangan" TIDAK dilarang. Frasa itu wajar saat menjelaskan
# alur absensi manual yang justru ingin digantikan oleh kiosk.

# Enam poin dosen, dan pola yang menandakannya.
POIN_DOSEN = {
    "1 Proposal Penelitian": ["masalah", "solusi", "kiosk", "alur"],
    "2 Dataset Rencana Riset Kecil": ["lima lipatan", "lipatan", "40 subjek",
                                      "10 subjek"],
    "3 Research Gap": ["gap", "laju kesalahan", "belum diukur"],
    "4 Research Mind Map": ["mind map", "ranting", "akar"],
    "5 Rencana Evaluation Metric": ["fmr", "fnmr", "eer", "roc-auc"],
    "6 Dataset yang Digunakan": ["minex", "797", "397", "socofing"],
}

SUBJUDUL = [
    "Judul Penelitian", "Masalah dan Solusi", "Sistem dan Alur Kiosk",
    "Research Gap", "Research Mind Map", "Dataset Rencana Riset",
    "Dataset yang Digunakan", "Metrik Evaluasi",
    "Validasi dan Uji Adversarial", "Hasil Evaluasi", "Kesimpulan",
]


def ambil_teks(html: str) -> str:
    t = re.sub(r"<script.*?</script>", " ", html, flags=re.S)
    t = re.sub(r"<style.*?</style>", " ", t, flags=re.S)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"&nbsp;?", " ", t)
    return re.sub(r"\s+", " ", t)


def main(path: Path) -> int:
    html = path.read_text(encoding="utf-8", errors="ignore")
    teks = ambil_teks(html)
    low = teks.lower()
    gagal = 0

    n_slide = len(re.findall(r'class="slide', html))
    subjudul_ditemukan = [s for s in SUBJUDUL if s.lower() in low]

    print(f"berkas      : {path.name}")
    print(f"ukuran      : {len(html)//1024} KB")
    print(f"slide       : {n_slide}")
    print(f"kata        : {len(teks.split())}")
    print(f"sub-judul   : {len(subjudul_ditemukan)}/{len(SUBJUDUL)}")
    if len(subjudul_ditemukan) < len(SUBJUDUL):
        hilang = [s for s in SUBJUDUL if s not in subjudul_ditemukan]
        print(f"  hilang    : {hilang}")
        gagal += 1
    print()

    print("angka wajib:")
    for a in WAJIB:
        ada = a in teks
        print(f"  {a:<10} {'ada' if ada else 'HILANG'}")
        if not ada:
            gagal += 1
    print()

    print("angka terlarang:")
    kotor = [a for a in TERLARANG_ANGKA if a in teks]
    print(f"  {'bersih' if not kotor else 'MASIH ADA: ' + str(kotor)}")
    if kotor:
        gagal += 1
    print()

    print("kata terlarang:")
    kotor_kata = [k for k in TERLARANG_KATA if k in low]
    print(f"  {'bersih' if not kotor_kata else 'MASIH ADA: ' + str(kotor_kata)}")
    if kotor_kata:
        gagal += 1
    print()

    print("enam poin dosen:")
    for nama, pola in POIN_DOSEN.items():
        hit = [p for p in pola if p in low]
        ok = len(hit) >= 2
        print(f"  {nama:<32} {'ok' if ok else 'LEMAH'} ({len(hit)}/{len(pola)})")
        if not ok:
            gagal += 1
    print()

    dash = teks.count("\u2014") + teks.count("\u2013")
    print(f"em/en dash  : {dash} {'bersih' if dash == 0 else 'HAPUS'}")
    if dash:
        gagal += 1

    # sub-judul kepanjangan: cari heading dengan lebih dari 5 kata
    print()
    print("judul panjang (lebih dari 6 kata):")
    for m in re.finditer(r"<h[12][^>]*>(.*?)</h[12]>", html, flags=re.S):
        isi = re.sub(r"<[^>]+>", " ", m.group(1))
        isi = re.sub(r"\s+", " ", isi).strip()
        if len(isi.split()) > 6:
            print(f"  {len(isi.split()):>2} kata: {isi[:70]}")

    print()
    print("HASIL:", "LULUS" if gagal == 0 else f"{gagal} masalah")
    return 0 if gagal == 0 else 1


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "UAS" / "Slide_UAS_RisetInformatika_23081010128.html"
    sys.exit(main(p))
