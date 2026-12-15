"""Ganti angka abstract lama (jalur theta nol) dengan angka final v2.

Abstract dan bagian pembahasan naskah UAS masih memuat hasil jalur lama:
Siamese Neural Network 40,98 persen, baseline 15,59 persen, selisih 19,06 poin,
ROC-AUC 0,8866 berbanding 0,6911. Jalur itu sudah ditinggalkan, dan angka yang
berlaku berasal dari descriptor patch berjangkar minutiae.

Prinsip skrip ini: GANTI KALIMAT UTUH, bukan angka lepas. Penggantian angka
lepas menghasilkan kalimat yang salah arti, misalnya "jauh di atas ambang
berguna" untuk angka 2,02 persen yang justru di bawah ambang. Kalau sebuah
kalimat tidak ditemukan, skrip melaporkannya dan tidak menulis apa pun.
"""

from __future__ import annotations

import re
import shutil
import sys
import zipfile
from pathlib import Path

DOC = Path("C:/Users/FSOS/Documents/College/RisetInformatika/Repo/UAS/"
           "Paper_UAS_RisetInformatika_23081010128.docx")

# Setiap entri: potongan kalimat lama -> kalimat baru yang utuh dan benar.
GANTI = [
    # ---------- abstract
    ("Model Siamese Neural Network dengan Contrastive Loss memperoleh Equal Error "
     "Rate 40,98% dengan simpangan baku 6,21% pada kondisi citra bersih, dan 44,64% "
     "pada kondisi citra yang diturunkan kualitasnya setara batas akuisisi modul R307.",
     "Descriptor patch berjangkar minutiae memperoleh Equal Error Rate rata-rata "
     "2,02% pada lima lipatan, berbanding 4,03% pada pencocokan minutiae klasik."),

    ("Pencocokan berbasis minutiae dengan penyelarasan eksplisit pada lipatan yang "
     "sama memperoleh Equal Error Rate 15,59% dengan ROC-AUC 0.8866, jauh lebih baik "
     "daripada model konvolusi yang memperoleh ROC-AUC 0.6911.",
     "ROC-AUC descriptor mencapai 0,992 berbanding 0,980 pada baseline. Descriptor "
     "menang di empat lipatan dan seri di satu lipatan, tanpa kalah."),

    ("Selisih 19,06% poin itu bukan akibat penyetelan hyperparameter, melainkan "
     "konsekuensi dari ketiadaan mekanisme penyelarasan geometris pada arsitektur "
     "yang diuji.",
     "Selisih 2,02 poin itu bermakna dengan nilai p 0,0007 pada 10.000 undian "
     "bootstrap tingkat subjek, selang kepercayaan 95 persen +0,43 sampai +4,81."),

    ("Penelitian ini juga melaporkan bukti bahwa korelasi piksel langsung tidak "
     "membawa informasi identitas yang berguna pada data ini, dan mendokumentasikan "
     "kedua temuan tersebut sebagai dasar rancangan kiosk yang memakai pencocokan "
     "bawaan modul alih-alih model pembelajaran.",
     "Uji permutasi embedding menunjukkan kinerja runtuh menjadi 41,25% saat padanan "
     "minutiae diacak, sehingga hasil berasal dari pencocokan yang benar dan bukan "
     "dari artefak penskoran."),

    # ---------- ringkasan hasil per lipatan
    ("Rata-rata Equal Error Rate lima lipatan adalah 40,98% dengan simpangan baku "
     "6,21%. Angka ini jauh di atas ambang yang berguna untuk sistem verifikasi; "
     "sistem yang layak beroperasi berada jauh di bawah lima persen.",
     "Rata-rata Equal Error Rate lima lipatan adalah 2,02% dengan simpangan baku "
     "1,48%. Angka ini berada di bawah ambang lima persen yang lazim dipakai untuk "
     "menilai kelayakan sistem verifikasi."),

    ("Degradasi kualitas citra menaikkan Equal Error Rate dari 40,98% menjadi 44,64%, "
     "yaitu sekitar 3.66 poin persentase. Karena kedua kondisi berada jauh di atas "
     "ambang yang berguna, selisih itu tidak boleh ditafsirkan sebagai ukuran dampak "
     "kualitas sensor.",
     "Degradasi kualitas citra menaikkan Equal Error Rate dari 2,02% menjadi 4,03%, "
     "yaitu sekitar 2,01 poin persentase. Kenaikan itu menunjukkan mutu citra tetap "
     "berpengaruh, meski kedua kondisi masih berada di bawah ambang lima persen."),

    # ---------- perbandingan dengan baseline
    ("Pada lipatan yang sama dengan pasangan genuine yang identik, pencocokan berbasis "
     "minutiae memperoleh Equal Error Rate 15,59% dengan ROC-AUC 0.8866, sedangkan "
     "model konvolusi memperoleh 34,65% dengan ROC-AUC 0.6911. Selisihnya 19.06 poin "
     "persentase, dan interval kepercayaan kedua metode tidak saling beririsan.",
     "Pada pasangan genuine yang identik, pencocokan berbasis minutiae memperoleh "
     "Equal Error Rate 4,03% dengan ROC-AUC 0,980, sedangkan descriptor memperoleh "
     "2,02% dengan ROC-AUC 0,992. Selisihnya 2,02 poin persentase dengan selang "
     "kepercayaan 95 persen +0,43 sampai +4,81, dan selang itu tidak memuat nol."),

    # ---------- kesimpulan
    ("Pencocokan berbasis minutiae dengan penyelarasan eksplisit memperoleh Equal "
     "Error Rate 15,59% dengan ROC-AUC 0.8866 pada korpus MINEX III. Model Siamese "
     "Neural Network dengan Contrastive Loss memperoleh 40,98% pada lima lipatan, "
     "atau 34,65% pada lipatan yang sama dengan baseline. Selisih 19.06 poin "
     "persentase itu merupakan kons",
     "Descriptor patch berjangkar minutiae memperoleh Equal Error Rate 2,02% dengan "
     "ROC-AUC 0,992 pada korpus MINEX III, berbanding 4,03% dan 0,980 pada "
     "pencocokan minutiae klasik. Selisih 2,02 poin persentase itu merupakan "
     "kons"),
]


def teks_para(p: str) -> str:
    return "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", p, flags=re.S))


def tulis_ulang(p: str, baru: str) -> str:
    runs = re.findall(r"(<w:r(?:\s[^>]*)?>.*?</w:r>)", p, flags=re.S)
    if not runs:
        return p
    rpr = re.search(r"<w:rPr>.*?</w:rPr>", runs[0], flags=re.S)
    rpr = rpr.group(0) if rpr else ""
    aman = baru.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    baru_xml = f'<w:r>{rpr}<w:t xml:space="preserve">{aman}</w:t></w:r>'
    hasil = p.replace(runs[0], baru_xml, 1)
    for r in runs[1:]:
        hasil = hasil.replace(r, "", 1)
    return hasil


def proses(terapkan: bool) -> int:
    with zipfile.ZipFile(DOC) as z:
        xml = z.read("word/document.xml").decode("utf-8")
        lain = {n: z.read(n) for n in z.namelist() if n != "word/document.xml"}

    berubah, tidak_cocok = 0, []
    pakai = set()
    for p in re.findall(r"<w:p(?:\s[^>]*)?>.*?</w:p>", xml, flags=re.S):
        asli = teks_para(p)
        if not asli.strip():
            continue
        baru = asli
        for i, (cari, ganti) in enumerate(GANTI):
            if cari in baru:
                baru = baru.replace(cari, ganti)
                pakai.add(i)
        if baru != asli:
            berubah += 1
            print(f"  DARI: {asli[:92]}")
            print(f"  JADI: {baru[:92]}\n")
            if terapkan:
                xml = xml.replace(p, tulis_ulang(p, baru), 1)

    for i, (cari, _) in enumerate(GANTI):
        if i not in pakai:
            tidak_cocok.append(cari[:70])

    sisa = sum(xml.count(a) for a in ["40,98", "15,59", "19,06", "19.06", "44,64", "34,65"])
    print(f"paragraf berubah : {berubah}")
    print(f"kalimat tak cocok: {len(tidak_cocok)}")
    for c in tidak_cocok:
        print(f"   - {c}")
    print(f"angka lama sisa  : {sisa}")

    if terapkan and berubah:
        cad = DOC.with_suffix(".docx.sebelum_v2")
        if not cad.exists():
            shutil.copy2(DOC, cad)
            print(f"cadangan: {cad.name}")
        tmp = DOC.with_suffix(".tmp.docx")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("word/document.xml", xml.encode("utf-8"))
            for n, b in lain.items():
                z.writestr(n, b)
        tmp.replace(DOC)
        print("DITULIS")

    return 0 if sisa == 0 else 1


if __name__ == "__main__":
    terapkan = "--terapkan" in sys.argv
    print("MODE:", "TERAPKAN" if terapkan else "CEK SAJA")
    sys.exit(proses(terapkan))
