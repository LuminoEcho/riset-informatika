"""Perbaikan lanjutan: judul tiga baris dan kalimat pembuka abstrak.

Dua kerusakan muncul dari penggantian tingkat paragraf sebelumnya:
1. Judul terpecah menjadi tiga paragraf, sehingga frasa yang dicari tidak pernah
   cocok dan judul masih memuat "koperasi".
2. Kalimat pembuka abstrak hilang karena penggantian pertama menelan awal
   paragraf berikutnya.
Skrip ini menambal keduanya secara idempoten.
"""

from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

BASE = Path("C:/Users/FSOS/Documents/College/RisetInformatika")
DOCS = {
    "UAS": BASE / "Repo/UAS/Paper_UAS_RisetInformatika_23081010128.docx",
    "ETS": BASE / "Repo/ETS/Proposal_ETS_RisetInformatika_23081010128.docx",
}

JUDUL_BARU = "UNTUK ABSENSI KEHADIRAN KARYAWAN"

PEMBUKA_ABSTRAK = {
    "UAS": (
        "Pencatatan kehadiran karyawan secara manual masih bergantung pada tanda "
        "tangan dan pemeriksaan identitas secara visual, sehingga kehadiran yang "
        "dicatatkan orang lain sulit terdeteksi dan tidak ada bukti yang dapat "
        "diperiksa ulang. Penelitian ini merancang kiosk biometrik berbasis Internet "
        "of Things yang memverifikasi karyawan melalui sidik jari secara satu lawan "
        "satu, kemudian mengukur kinerja verifikasi itu secara jujur memakai metrik "
        "biometrik. Perangkat keras memakai ESP32 WROOM-32, modul sensor sidik jari "
        "optik GROW R307 yang melakukan pencocokan pada prosesornya sendiri, layar "
        "OLED, keypad untuk klaim nomor induk, dan buzzer. Evaluasi dilakukan pada "
        "korpus publik MINEX III validation imagery dari NIST yang memuat 797 citra "
        "dari 50 subjek, dengan pembagian data bebas subjek lima lipatan. "
    ),
    "ETS": (
        "Pencatatan kehadiran karyawan di lingkungan kedinasan masih bergantung pada "
        "tanda tangan dan pemeriksaan identitas secara visual, sehingga kehadiran yang "
        "dicatatkan orang lain sulit terdeteksi. "
    ),
}


def teks(p: str) -> str:
    return "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", p, flags=re.S))


def tulis_ulang(p: str, baru: str) -> str:
    runs = re.findall(r"(<w:r(?:\s[^>]*)?>.*?</w:r>)", p, flags=re.S)
    if not runs:
        return p
    rpr = re.search(r"<w:rPr>.*?</w:rPr>", runs[0], flags=re.S)
    rpr = rpr.group(0) if rpr else ""
    aman = baru.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    baru_xml = f'<w:r>{rpr}<w:t xml:space="preserve">{aman}</w:t></w:r>'
    sisa = p
    for r in runs:
        sisa = sisa.replace(r, "", 1)
    return sisa.replace(runs[0], baru_xml, 1)


def proses(label: str, path: Path) -> list[str]:
    laporan: list[str] = []
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8")
        lain = {n: z.read(n) for n in z.namelist() if n != "word/document.xml"}

    paras = re.findall(r"<w:p(?:\s[^>]*)?>.*?</w:p>", xml, flags=re.S)
    teks_para = [teks(p) for p in paras]

    # ---- 1. judul: ganti paragraf yang memuat "OTORISASI TRANSAKSI KEANGGOTAAN"
    for i, t in enumerate(teks_para):
        if "OTORISASI TRANSAKSI KEANGGOTAAN" in t.upper():
            lama = t
            xml = xml.replace(paras[i], tulis_ulang(paras[i], JUDUL_BARU), 1)
            teks_para[i] = JUDUL_BARU
            laporan.append(f"judul: {lama!r} -> {JUDUL_BARU!r}")

    # ---- 2. abstrak: sisipkan kalimat pembuka bila hilang
    for i, t in enumerate(teks_para):
        if t.strip() == "ABSTRAK":
            # paragraf isi abstrak adalah paragraf non-kosong berikutnya
            j = i + 1
            while j < len(teks_para) and not teks_para[j].strip():
                j += 1
            if j < len(teks_para):
                isi = teks_para[j]
                if not isi.lstrip().lower().startswith("pencatatan kehadiran"):
                    baru = PEMBUKA_ABSTRAK[label] + isi.lstrip()
                    xml = xml.replace(paras[j], tulis_ulang(paras[j], baru), 1)
                    teks_para[j] = baru
                    laporan.append("abstrak: kalimat pembuka disisipkan kembali")
            break

    if laporan:
        cadangan = path.with_suffix(".docx.bak2")
        if not cadangan.exists():
            shutil.copy2(path, cadangan)
        tmp = path.with_suffix(".tmp.docx")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("word/document.xml", xml.encode("utf-8"))
            for n, b in lain.items():
                z.writestr(n, b)
        tmp.replace(path)

    return laporan


if __name__ == "__main__":
    for label, path in DOCS.items():
        if not path.exists():
            print(f"{label}: tidak ada")
            continue
        print(f"=== {label} ===")
        for b in proses(label, path):
            print("  " + b)
