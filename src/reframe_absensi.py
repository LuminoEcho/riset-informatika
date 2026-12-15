"""Mengganti kerangka koperasi/simpan pinjam menjadi absensi kehadiran.

Word memecah teks menjadi banyak run, sehingga penggantian sederhana pada
document.xml gagal ketika satu frasa terbelah. Skrip ini menyatukan teks per
paragraf lebih dulu, mencocokkan pada tingkat paragraf, lalu menulis ulang
paragraf yang berubah ke run pertama dan mengosongkan run lainnya.

Pemakaian:
    python reframe_absensi.py --cek        # hanya melaporkan temuan
    python reframe_absensi.py --terapkan   # menulis berkas baru
"""

from __future__ import annotations

import re
import shutil
import sys
import zipfile
from pathlib import Path

BASE = Path("C:/Users/FSOS/Documents/College/RisetInformatika")
DOCS = {
    "UAS": BASE / "Repo/UAS/Paper_UAS_RisetInformatika_23081010128.docx",
    "ETS": BASE / "Repo/ETS/Proposal_ETS_RisetInformatika_23081010128.docx",
}

# Penggantian kalimat utuh, bukan kata lepas, supaya hasilnya tetap wajar.
GANTI = [
    # judul dan rumusan masalah
    ("Otorisasi transaksi keanggotaan koperasi simpan pinjam masih bergantung",
     "Pencatatan kehadiran karyawan secara manual masih bergantung"),
    ("Otorisasi Transaksi Keanggotaan Koperasi",
     "Absensi Kehadiran Karyawan"),
    ("otorisasi transaksi keanggotaan koperasi",
     "absensi kehadiran karyawan"),
    ("Otorisasi transaksi keanggotaan koperasi",
     "Absensi kehadiran karyawan"),

    # latar belakang
    ("Koperasi simpan pinjam mengelola dana anggota melalui penerimaan simpanan, "
     "penyaluran pinjaman, dan pembagian Sisa Hasil Usaha. Setiap layanan menuntut "
     "persetujuan anggota yang dapat dibuktikan di kemudian hari.",
     "Absensi kehadiran menentukan perhitungan gaji, penilaian kinerja, dan pemenuhan "
     "jam kerja. Setiap catatan kehadiran menuntut bukti yang dapat diperiksa ulang."),
    ("Koperasi simpan pinjam mengelola dana anggota melalui penerimaan simpanan, "
     "penyaluran pinjaman, dan pembagian Sisa Hasil Usaha.",
     "Absensi kehadiran menentukan perhitungan gaji dan penilaian kinerja karyawan."),
    ("Praktik yang berlangsung menempatkan tanda tangan basah pada lembar formulir "
     "sebagai satu-satunya bukti persetujuan, sementara identitas pemohon diperiksa "
     "petugas loket melalui kartu anggota atau pengenalan visual.",
     "Praktik yang berlangsung menempatkan tanda tangan pada lembar absen sebagai "
     "satu-satunya bukti kehadiran, sementara identitas karyawan diperiksa lewat kartu "
     "atau pengenalan visual."),
    ("Kartu anggota dapat dipinjamkan atau dipalsukan, sehingga kehadiran fisik pemilik "
     "hak tidak pernah benar-benar diverifikasi.",
     "Kartu dapat dititipkan atau dipalsukan, sehingga kehadiran fisik pemiliknya tidak "
     "pernah benar-benar diverifikasi."),
    ("Pemeriksaan visual juga bergantung pada ketelitian petugas, yang menurun pada jam "
     "sibuk dan tidak dapat diaudit ketika terjadi sengketa.",
     "Pemeriksaan visual juga bergantung pada ketelitian petugas, yang menurun pada jam "
     "sibuk dan tidak dapat diaudit ketika rekap dipertanyakan."),
    ("Akibatnya transaksi yang diajukan pihak lain atas nama anggota baru terungkap "
     "setelah konsekuensi finansialnya muncul.",
     "Akibatnya kehadiran yang dicatatkan orang lain baru terungkap setelah gaji atau "
     "penilaian kinerja sudah dihitung."),
    ("transaksi yang diajukan pihak lain atas nama anggota baru terungkap setelah "
     "konsekuensi finansialnya muncul",
     "kehadiran yang dicatatkan orang lain baru terungkap setelah gaji sudah dihitung"),

    # istilah berulang
    ("koperasi simpan pinjam", "instansi"),
    ("Koperasi simpan pinjam", "Instansi"),
    ("petugas loket", "petugas absensi"),
    ("tanda tangan basah", "tanda tangan manual"),
    ("anggota", "karyawan"),
    ("Anggota", "Karyawan"),
    ("transaksi keanggotaan", "pencatatan kehadiran"),
    ("transaksi", "pencatatan kehadiran"),
    ("pinjaman", "lembur"),
    ("simpanan", "jam kerja"),
    # rapikan bentukan ganda yang muncul dari urutan penggantian
    ("nomor induk karyawan melalui keypad", "nomor induk melalui keypad"),
    ("nomor induk karyawan karyawan", "nomor induk karyawan"),
]

# Frasa yang harus tetap utuh karena bagian dari judul rujukan.
LEWATI = [
    "Koperasi PKBM GM",
    "koperasi PKBM GM",
]


def teks_paragraf(p_xml: str) -> str:
    return "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", p_xml, flags=re.S))


def ganti_paragraf(p_xml: str, teks_baru: str) -> str:
    """Tulis teks_baru ke run pertama, kosongkan sisanya, simpan format run 1."""
    runs = re.findall(r"(<w:r(?:\s[^>]*)?>.*?</w:r>)", p_xml, flags=re.S)
    if not runs:
        return p_xml
    run_pertama = runs[0]

    def bangun(isi: str) -> str:
        rpr = re.search(r"<w:rPr>.*?</w:rPr>", run_pertama, flags=re.S)
        rpr = rpr.group(0) if rpr else ""
        aman = (isi.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
        return f"<w:r>{rpr}<w:t xml:space=\"preserve\">{aman}</w:t></w:r>"

    baru = bangun(teks_baru)
    # buang semua run, sisipkan satu run baru di posisi run pertama
    sisa = p_xml
    for r in runs:
        sisa = sisa.replace(r, "", 1)
    return sisa.replace(runs[0], baru, 1)


def proses(path: Path, terapkan: bool) -> list[tuple[str, str]]:
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8")
        lain = {n: z.read(n) for n in z.namelist() if n != "word/document.xml"}

    temuan: list[tuple[str, str]] = []
    paras = re.findall(r"<w:p(?:\s[^>]*)?>.*?</w:p>", xml, flags=re.S)
    ubah = 0

    for p in paras:
        asli = teks_paragraf(p)
        if not asli.strip():
            continue
        if any(l in asli for l in LEWATI):
            continue
        baru = asli
        for cari, ganti in GANTI:
            if cari in baru:
                baru = baru.replace(cari, ganti)
        if baru != asli:
            ubah += 1
            temuan.append((asli, baru))
            if terapkan:
                xml = xml.replace(p, ganti_paragraf(p, baru), 1)

    if terapkan and ubah:
        cadangan = path.with_suffix(".docx.bak")
        if not cadangan.exists():
            shutil.copy2(path, cadangan)
        tmp = path.with_suffix(".tmp.docx")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("word/document.xml", xml.encode("utf-8"))
            for n, b in lain.items():
                z.writestr(n, b)
        tmp.replace(path)

    return temuan


if __name__ == "__main__":
    terapkan = "--terapkan" in sys.argv
    for label, path in DOCS.items():
        if not path.exists():
            print(f"{label}: berkas tidak ada")
            continue
        temuan = proses(path, terapkan)
        print(f"\n=== {label} ({path.name}) ===")
        print(f"paragraf berubah: {len(temuan)}")
        for asli, baru in temuan[:4]:
            print(f"  DARI : {asli[:105]}")
            print(f"  JADI : {baru[:105]}")
    print("\nMODE:", "DITERAPKAN" if terapkan else "HANYA CEK (tidak menulis)")
