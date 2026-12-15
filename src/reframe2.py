"""Mengubah kerangka koperasi/simpan pinjam menjadi absensi kehadiran karyawan.

Tiga bug pada percobaan sebelumnya diperbaiki di sini:
1. Penggantian menyeberangi batas paragraf. Kini setiap paragraf diproses
   sendiri, dan frasa panjang hanya dipakai bila cocok utuh di dalam paragraf.
2. `tulis_ulang` menghapus semua run lalu mencoba mengganti runs[0] yang sudah
   tidak ada, sehingga paragraf bisa kosong. Kini run pertama diganti di tempat,
   sisanya dibuang.
3. Judul terpecah tiga paragraf, sehingga frasa judul tidak pernah cocok.
   Pencocokan dilakukan per paragraf.

Pemakaian:
    python reframe2.py --cek
    python reframe2.py --terapkan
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

# Urutan penting: frasa panjang lebih dulu, baru istilah tunggal.
GANTI = [
    # --- judul (satu paragraf per baris)
    ("UNTUK OTORISASI TRANSAKSI KEANGGOTAAN KOPERASI",
     "UNTUK ABSENSI KEHADIRAN KARYAWAN"),
    ("untuk otorisasi transaksi keanggotaan koperasi",
     "untuk absensi kehadiran karyawan"),

    # --- kalimat pembuka abstrak, diganti utuh
    ("Otorisasi transaksi keanggotaan koperasi simpan pinjam masih bergantung pada "
     "tanda tangan basah dan pemeriksaan identitas secara visual, sehingga identitas "
     "pemohon dapat diklaim secara keliru dan kehadiran fisik pemilik hak tidak pernah "
     "diverifikasi.",
     "Pencatatan kehadiran karyawan secara manual masih bergantung pada tanda tangan "
     "dan pemeriksaan identitas secara visual, sehingga kehadiran yang dicatatkan "
     "orang lain sulit terdeteksi dan tidak ada bukti yang dapat diperiksa ulang."),

    # --- latar belakang
    ("Koperasi simpan pinjam mengelola dana anggota melalui penerimaan simpanan, "
     "penyaluran pinjaman, dan pembagian Sisa Hasil Usaha. Setiap layanan menuntut "
     "persetujuan anggota yang dapat dibuktikan di kemudian hari.",
     "Absensi kehadiran menentukan perhitungan gaji, penilaian kinerja, dan pemenuhan "
     "jam kerja. Setiap catatan kehadiran menuntut bukti yang dapat diperiksa ulang."),
    ("Koperasi simpan pinjam di lingkungan kedinasan mengelola simpanan dan pinjaman "
     "anggota dalam jumlah besar, namun otorisasi transaksi masih bergantung pada tanda "
     "tangan basah dan pemeriksaan identitas secara visual oleh petugas loket.",
     "Instansi di lingkungan kedinasan mengelola kehadiran dan jam kerja karyawan dalam "
     "jumlah besar, namun pencatatan kehadiran masih bergantung pada tanda tangan manual "
     "dan pemeriksaan identitas secara visual oleh petugas absensi."),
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

    # --- latar belakang ETS (versi lengkap, satu paragraf utuh)
    ("Koperasi simpan pinjam mengelola dana anggota melalui tiga layanan utama: "
     "penerimaan simpanan, penyaluran pinjaman, dan pembagian Sisa Hasil Usaha. Setiap "
     "layanan menuntut persetujuan anggota yang dapat dibuktikan di kemudian hari.",
     "Instansi mengelola kehadiran karyawan melalui tiga kebutuhan utama: pencatatan "
     "jam masuk, pencatatan jam pulang, dan rekap kehadiran bulanan. Setiap catatan "
     "menuntut bukti yang dapat diperiksa di kemudian hari."),
    ("Koperasi simpan pinjam mengelola dana anggota melalui tiga layanan utama: "
     "penerimaan simpanan, penyaluran pinjaman, dan pembagian Sisa Hasil Usaha.",
     "Instansi mengelola kehadiran karyawan melalui pencatatan jam masuk, jam pulang, "
     "dan rekap bulanan."),
    ("pencatatan kehadiran koperasi", "absensi kehadiran karyawan"),
    ("kehadiran koperasi", "kehadiran karyawan"),
    ("mengpencatatan kehadiran instansi", "mencatat kehadiran"),
    ("lalu mengpencatatan kehadiran", "lalu mencatat kehadiran"),
    ("mengpencatatan kehadiran", "mencatat kehadiran"),
    ("dan mengpencatatan", "dan mencatat"),
    ("metadata kekaryawanan", "metadata karyawan"),
    ("Pencatatan Transaksi Kekaryawanan", "Absensi Kehadiran Karyawan"),
    ("Pencatatan Transaksi", "Absensi Kehadiran"),
    ("Karyawan koperasi", "Karyawan"),
    ("karyawan koperasi", "karyawan"),
    ("pengurus koperasi", "manajemen instansi"),
    ("Koperasi", "Instansi"),
    ("koperasi", "instansi"),
    ("Pencatatan Transaksi Kekaryawanan Koperasi", "Absensi Kehadiran Karyawan"),
    ("Pencatatan Transaksi Kekaryawanan", "Absensi Kehadiran Karyawan"),
    ("metadata kekaryawanan", "metadata karyawan"),
    ("Transaksi Kekaryawanan", "Absensi Kehadiran"),
    ("lalu mengpencatatan kehadiran", "lalu mencatat kehadiran"),
    ("dan mengpencatatan kehadiran karyawan", "dan mencatat kehadiran karyawan"),
    ("mengpencatatan kehadiran", "mencatat kehadiran"),
    ("mengpencatatan kehadiran koperasi", "mencatat kehadiran karyawan"),
    ("Manfaat bagi pengurus koperasi", "Manfaat bagi manajemen instansi"),
    ("Manfaat bagi karyawan koperasi", "Manfaat bagi karyawan"),
    ("basis data karyawan koperasi", "basis data karyawan"),
    ("pengisian nominal pencatatan kehadiran", "pencatatan jam masuk dan pulang"),
    ("penelitian pencatatan kehadiran berbasis biometrik di koperasi",
     "penelitian absensi berbasis biometrik di instansi"),
    ("Penelitian pencatatan kehadiran berbasis biometrik di koperasi",
     "Penelitian absensi berbasis biometrik di instansi"),
    ("saldo jam kerjanya", "catatan kehadirannya"),
    ("persetujuan karyawan", "persetujuan karyawan"),
    ("otorisasi pencatatan kehadiran koperasi", "pencatatan kehadiran karyawan"),
    ("penerimaan jam kerja", "pencatatan jam masuk"),
    ("penyaluran lembur", "pencatatan jam pulang"),
    ("Sisa Hasil Usaha", "rekap kehadiran bulanan"),
    ("presetujuan", "persetujuan"),
    # --- istilah tunggal
    ("koperasi simpan pinjam", "instansi"),
    ("Koperasi simpan pinjam", "Instansi"),
    ("otorisasi transaksi keanggotaan", "pencatatan kehadiran"),
    ("Otorisasi transaksi keanggotaan", "Pencatatan kehadiran"),
    ("otorisasi transaksi", "pencatatan kehadiran"),
    ("otorisasi", "pencatatan"),
    ("Otorisasi", "Pencatatan"),
    ("transaksi keanggotaan", "kehadiran karyawan"),
    ("petugas loket", "petugas absensi"),
    ("tanda tangan basah", "tanda tangan manual"),
    ("nomor induk yang diklaim", "nomor induk yang diklaim"),
    ("Anggota", "Karyawan"),
    ("anggota", "karyawan"),
    ("pinjaman", "lembur"),
    ("simpanan", "jam kerja"),
    ("transaksi", "pencatatan kehadiran"),
]

# Jangan sentuh judul rujukan.
LEWATI = ["Koperasi PKBM GM", "koperasi PKBM GM"]


def teks_para(p: str) -> str:
    return "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", p, flags=re.S))


def tulis_ulang(p: str, baru: str) -> str:
    """Ganti isi paragraf, pertahankan format run pertama."""
    runs = re.findall(r"(<w:r(?:\s[^>]*)?>.*?</w:r>)", p, flags=re.S)
    if not runs:
        return p
    rpr = re.search(r"<w:rPr>.*?</w:rPr>", runs[0], flags=re.S)
    rpr = rpr.group(0) if rpr else ""
    aman = baru.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    baru_xml = f'<w:r>{rpr}<w:t xml:space="preserve">{aman}</w:t></w:r>'
    # ganti run pertama DI TEMPAT, lalu buang run sisanya
    hasil = p.replace(runs[0], baru_xml, 1)
    for r in runs[1:]:
        hasil = hasil.replace(r, "", 1)
    return hasil


def proses(label: str, path: Path, terapkan: bool) -> list[tuple[str, str]]:
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8")
        lain = {n: z.read(n) for n in z.namelist() if n != "word/document.xml"}

    temuan: list[tuple[str, str]] = []
    for p in re.findall(r"<w:p(?:\s[^>]*)?>.*?</w:p>", xml, flags=re.S):
        asli = teks_para(p)
        if not asli.strip():
            continue
        if any(l in asli for l in LEWATI):
            continue
        baru = asli
        for cari, ganti in GANTI:
            if cari in baru:
                baru = baru.replace(cari, ganti)
        if baru != asli:
            temuan.append((asli, baru))
            if terapkan:
                xml = xml.replace(p, tulis_ulang(p, baru), 1)

    if terapkan and temuan:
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
            print(f"{label}: tidak ada")
            continue
        temuan = proses(label, path, terapkan)
        print(f"\n=== {label} | paragraf berubah: {len(temuan)} ===")
        for asli, baru in temuan:
            print(f"  DARI : {asli[:100]}")
            print(f"  JADI : {baru[:100]}")
    print("\nMODE:", "DITERAPKAN" if terapkan else "HANYA CEK")
