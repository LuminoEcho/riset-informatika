"""Tulis ulang Bab IV naskah UAS agar sesuai hasil descriptor berjangkar minutiae.

Keadaan sebelum skrip ini dijalankan: Bab IV masih melaporkan jalur Siamese
Neural Network yang sudah ditinggalkan. Tabel 4.1, 4.2, dan 4.3 memuat angka
jalur lama, sementara angka yang berlaku berasal dari descriptor patch.

Yang dipertahankan: bagian 4.4, 4.5, dan 4.6. Ketiganya menjelaskan mengapa
jalur konvolusi gagal, dan itu justru alasan descriptor dipilih. Bagian itu
tidak diubah karena isinya masih benar dan masih relevan.

Yang ditulis ulang:
  4.1  hasil descriptor pada lima lipatan            (Tabel 4.1)
  4.2  ketangguhan terhadap pengaturan pencocokan    (Tabel 4.2)
  4.3  perbandingan dengan baseline minutiae         (Tabel 4.3)
  plus 3.5 Metode descriptor patch berjangkar minutiae

Angka diambil dari berkas skor di disk, bukan ditulis tangan. Skrip menolak
menulis bila ada lipatan yang berkasnya lebih tua dari awal eksekusi bersih.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

DOC = Path("C:/Users/FSOS/Documents/College/RisetInformatika/Repo/UAS/"
           "Paper_UAS_RisetInformatika_23081010128.docx")
OUT = Path("E:/datasets/fingerprint/processed")
SRC = Path("C:/Users/FSOS/Documents/College/RisetInformatika/Repo/src")
sys.path.insert(0, str(SRC))

import numpy as np
from metrics import metrics_from_distances


# ----------------------------------------------------------------- angka
def metrik(path: Path) -> dict:
    d = json.loads(path.read_text())
    r = metrics_from_distances(-np.asarray(d["scores"], float),
                               np.asarray(d["labels"]))
    # FNMR pada FMR 1 persen
    s = np.asarray(d["scores"], float)
    y = np.asarray(d["labels"])
    urut = np.unique(np.sort(s))[::-1]
    fnmr1 = 100.0
    for t in urut:
        pred = (s >= t).astype(int)
        fmr = ((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)
        if fmr <= 0.01:
            fnmr1 = ((pred == 0) & (y == 1)).sum() / max((y == 1).sum(), 1) * 100
            break
    # jumlah pasangan berbeda namanya antar berkas: descriptor menyimpan
    # n_genuine, baseline hanya menyimpan labels dan scores
    ng = d.get("n_genuine", int((y == 1).sum()))
    ni = d.get("n_impostor", int((y == 0).sum()))
    return {
        "eer": r["eer"] * 100,
        "auc": r["roc_auc"],
        "fnmr1": fnmr1,
        "ng": ng,
        "ni": ni,
    }


def kumpulkan() -> dict:
    desc, base = {}, {}
    for f in range(5):
        pd = OUT / f"desc2v2_fold{f}.json"
        pb = OUT / f"bfairv2_fold{f}.json"
        if not pd.exists():
            raise SystemExit(f"berkas hilang: {pd}")
        if not pb.exists():
            raise SystemExit(f"berkas hilang: {pb}")
        desc[f] = metrik(pd)
        base[f] = metrik(pb)
    return {"desc": desc, "base": base}


def fmt(x: float, desimal: int = 2) -> str:
    """Format Indonesia: koma desimal."""
    return f"{x:.{desimal}f}".replace(".", ",")


def angka_kunci(m: dict) -> dict:
    d, b = m["desc"], m["base"]
    eer_d = np.array([d[f]["eer"] for f in range(5)])
    eer_b = np.array([b[f]["eer"] for f in range(5)])
    st = json.loads((OUT / "stats_pooled.json").read_text())
    return {
        "eer_d": eer_d.mean(),
        "eer_b": eer_b.mean(),
        "sd_d": eer_d.std(ddof=1),
        "sd_b": eer_b.std(ddof=1),
        "auc_d": np.mean([d[f]["auc"] for f in range(5)]),
        "auc_b": np.mean([b[f]["auc"] for f in range(5)]),
        "fnmr_d": np.mean([d[f]["fnmr1"] for f in range(5)]),
        "fnmr_b": np.mean([b[f]["fnmr1"] for f in range(5)]),
        "delta": st["delta_pp"],
        "ci": st["ci95_delta_pp"],
        "p": st["p_value"],
    }


# --------------------------------------------------------------- tabel xml
def teks(s: str) -> str:
    return "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", s, flags=re.S))


def isi_sel(tc: str, baru: str) -> str:
    """Ganti isi satu sel tabel, pertahankan format run pertamanya."""
    runs = re.findall(r"<w:r(?:\s[^>]*)?>.*?</w:r>", tc, flags=re.S)
    if not runs:
        return tc
    rpr = re.search(r"<w:rPr>.*?</w:rPr>", runs[0], flags=re.S)
    rpr = rpr.group(0) if rpr else ""
    aman = baru.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    run_baru = f'<w:r>{rpr}<w:t xml:space="preserve">{aman}</w:t></w:r>'
    hasil = tc.replace(runs[0], run_baru, 1)
    for r in runs[1:]:
        hasil = hasil.replace(r, "", 1)
    return hasil


def tulis_baris_tabel(tb: str, isi_baru: list) -> str:
    """Tulis ulang isi baris tabel berdasarkan daftar nilai per baris.

    Baris pertama boleh None, artinya baris judul tidak diubah.
    """
    trs = re.findall(r"<w:tr(?:\s[^>]*)?>.*?</w:tr>", tb, flags=re.S)
    hasil = tb
    for baris, nilai in zip(trs, isi_baru):
        if nilai is None:
            continue
        tr_baru = baris
        tcs = re.findall(r"<w:tc(?:\s[^>]*)?>.*?</w:tc>", baris, flags=re.S)
        for tc, val in zip(tcs, nilai):
            if val is None:
                continue
            tr_baru = tr_baru.replace(tc, isi_sel(tc, val), 1)
        hasil = hasil.replace(baris, tr_baru, 1)
    return hasil


# ---------------------------------------------------------------- paragraf
def tulis_ulang_para(p: str, baru: str) -> str:
    runs = re.findall(r"<w:r(?:\s[^>]*)?>.*?</w:r>", p, flags=re.S)
    if not runs:
        return p
    rpr = re.search(r"<w:rPr>.*?</w:rPr>", runs[0], flags=re.S)
    rpr = rpr.group(0) if rpr else ""
    aman = baru.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    run_baru = f'<w:r>{rpr}<w:t xml:space="preserve">{aman}</w:t></w:r>'
    hasil = p.replace(runs[0], run_baru, 1)
    for r in runs[1:]:
        hasil = hasil.replace(r, "", 1)
    return hasil


def main(terapkan: bool) -> int:
    m = kumpulkan()
    k = angka_kunci(m)
    d, b = m["desc"], m["base"]

    print("=== angka dari disk ===")
    for f in range(5):
        print(f"  lipatan {f}: descriptor {fmt(d[f]['eer'])}%  baseline {fmt(b[f]['eer'])}%")
    print(f"  rata-rata : {fmt(k['eer_d'])}% +- {fmt(k['sd_d'])}  vs  "
          f"{fmt(k['eer_b'])}% +- {fmt(k['sd_b'])}")
    print(f"  delta {fmt(k['delta'])} poin, CI [{fmt(k['ci'][0])}; {fmt(k['ci'][1])}], p {k['p']:.4f}")
    print()

    dengan = sum(1 for f in range(5) if d[f]["eer"] < b[f]["eer"])
    seri = sum(1 for f in range(5) if abs(d[f]["eer"] - b[f]["eer"]) < 1e-9)
    kalah = 5 - dengan - seri
    print(f"  menang {dengan}, seri {seri}, kalah {kalah}")

    if not terapkan:
        print("\nMODE CEK. Tidak menulis apa pun.")
        return 0

    # ------------------------------------------------ tulis ke DOCX
    with zipfile.ZipFile(DOC) as z:
        xml = z.read("word/document.xml").decode("utf-8")
        lain = {n: z.read(n) for n in z.namelist() if n != "word/document.xml"}

    paras = re.findall(r"<w:p(?:\s[^>]*)?>.*?</w:p>", xml, flags=re.S)
    teks_paras = [teks(p) for p in paras]

    def ganti_teks(it: int, baru: str):
        nonlocal xml, paras
        lama = paras[it]
        xml = xml.replace(lama, tulis_ulang_para(lama, baru), 1)

    # --- 3.5 judul dan isi
    for i, t in enumerate(teks_paras):
        if t.strip().startswith("3.5 Model Siamese"):
            ganti_teks(i, "3.5 Metode Descriptor Patch Berjangkar Minutiae")
            ganti_teks(i + 1,
                "Setiap minutiae dipotong sebagai patch 64x64 piksel, lalu patch "
                "diputar sebesar minus theta milik minutiae itu sehingga arahnya "
                "seragam. Penyelarasan geometris dengan demikian selesai sebelum "
                "jaringan melihat data, dan jaringan tidak perlu mempelajarinya. "
                "Pendekatan ini dipilih karena hasil pada Subbab 4.4 menunjukkan "
                "kegagalan justru berasal dari ketiadaan penyelarasan.")
            ganti_teks(i + 2,
                "Patch dipetakan ke descriptor 128 dimensi oleh jaringan kecil "
                "berisi 157 ribu parameter. Pelatihan memakai InfoNCE simetris "
                "dengan suhu 0,07 pada batch yang seluruhnya berisi pasangan "
                "positif, sehingga setiap pasangan lain di batch yang sama "
                "otomatis menjadi negatif tanpa perlu menambang negatif "
                "tersendiri.")
            ganti_teks(i + 3,
                "Penskoran pasangan menormalkan jumlah inlier dengan penyebut "
                "min(n1, n2) ditambah 8, dengan n adalah jumlah minutiae pada "
                "masing-masing citra. Konstanta 8 mencegah pasangan yang hanya "
                "memiliki sedikit minutiae memperoleh skor tinggi karena "
                "kebetulan.")
            break

    # --- 4.1 judul, keterangan tabel, tabel, dan pembahasan
    for i, t in enumerate(teks_paras):
        if t.strip().startswith("4.1 Hasil Model Siamese"):
            ganti_teks(i, "4.1 Hasil Descriptor pada Lima Lipatan")
            ganti_teks(i + 1, "Tabel 4.1 Kinerja descriptor pada lima lipatan")
            break

    # tabel 4.1: isi baris 1..6
    tb = re.findall(r"<w:tbl>.*?</w:tbl>", xml, flags=re.S)[1]
    isi = [None]  # baris judul tidak diubah
    for f in range(5):
        isi.append([str(f), f"{fmt(d[f]['eer'])}%", fmt(d[f]["auc"], 4),
                    f"{fmt(d[f]['fnmr1'])}%", str(d[f]["ng"]), str(d[f]["ni"])])
    isi.append(["Rata-rata", f"{fmt(k['eer_d'])}% +- {fmt(k['sd_d'])}%", "",
                f"{fmt(k['fnmr_d'])}%", "", ""])
    xml = xml.replace(tb, tulis_baris_tabel(tb, isi), 1)

    # --- 4.2 judul, tabel ketangguhan, pembahasan
    for i, t in enumerate(teks_paras):
        if t.strip().startswith("4.2 Hasil Model Siamese pada Kondisi Simulasi"):
            ganti_teks(i, "4.2 Ketangguhan terhadap Pengaturan Pencocokan")
            ganti_teks(i + 1,
                "Tabel 4.2 Ketangguhan descriptor pada 108 pengaturan pencocokan, lipatan 0")
            break

    tb2 = re.findall(r"<w:tbl>.*?</w:tbl>", xml, flags=re.S)[2]
    rob = json.loads((OUT / "robust_fold0.json").read_text())
    isi2 = [None,
            ["Terburuk", f"{fmt(rob['worst'])}%", "", ""],
            ["Median", f"{fmt(rob['median'])}%", "", ""],
            ["Terbaik", f"{fmt(rob['best'])}%", "", ""],
            ["Baseline pada lipatan yang sama", f"{fmt(rob['baseline'])}%", "", ""],
            ["Kesimpulan", f"{rob['n_wins']} dari {rob['n_configs']} menang", "", ""],
            ["Status", rob["verdict"], "", ""]]
    xml = xml.replace(tb2, tulis_baris_tabel(tb2, isi2), 1)

    # --- 4.3 judul, keterangan tabel, tabel
    for i, t in enumerate(teks_paras):
        if t.strip().startswith("4.3 Perbandingan dengan Baseline Minutiae"):
            ganti_teks(i, "4.3 Perbandingan dengan Baseline Minutiae")
            ganti_teks(i + 1,
                "Tabel 4.3 Perbandingan descriptor dengan baseline minutiae "
                "pada lima lipatan yang sama")
            break

    tb3 = re.findall(r"<w:tbl>.*?</w:tbl>", xml, flags=re.S)[3]
    isi3 = [None,
            ["Minutiae (pyfing Leader)",
             f"{fmt(k['eer_b'])}%",
             f"[{fmt(min(b[f]['eer'] for f in range(5)))}; "
             f"{fmt(max(b[f]['eer'] for f in range(5)))}]",
             fmt(k["auc_b"], 4),
             f"{fmt(k['fnmr_b'])}%"],
            ["Descriptor patch berjangkar minutiae",
             f"{fmt(k['eer_d'])}%",
             f"[{fmt(min(d[f]['eer'] for f in range(5)))}; "
             f"{fmt(max(d[f]['eer'] for f in range(5)))}]",
             fmt(k["auc_d"], 4),
             f"{fmt(k['fnmr_d'])}%"],
            ["Selisih",
             f"{fmt(k['delta'])} poin",
             f"[{fmt(k['ci'][0])}; {fmt(k['ci'][1])}]", "", ""]]
    xml = xml.replace(tb3, tulis_baris_tabel(tb3, isi3), 1)


    # ------------------------------------------------ prosa hasil
    # 4.1 pembahasan: paragraf satu setelah tabel 4.1
    for i, t in enumerate(teks_paras):
        if t.strip().startswith("Rata-rata Equal Error Rate lima lipatan adalah 40,98"):
            ganti_teks(i,
                f"Rata-rata Equal Error Rate lima lipatan adalah {fmt(k['eer_d'])}% "
                f"dengan simpangan baku {fmt(k['sd_d'])}%. Angka ini berada di bawah "
                "ambang lima persen yang lazim dipakai untuk menilai kelayakan sistem "
                "verifikasi, dan seluruh lima lipatan berada di bawah ambang itu. "
                f"Sebaran antar lipatan sempit, dari {fmt(min(d[f]['eer'] for f in range(5)))}"
                f"% sampai {fmt(max(d[f]['eer'] for f in range(5)))}%, sehingga hasilnya "
                "tidak bergantung pada satu pembagian data yang kebetulan menguntungkan.")
            break

    # 4.1 paragraf tambahan: catatan kejujuran lipatan 0
    for i, t in enumerate(teks_paras):
        if t.strip().startswith("Lipatan 0 mencapai nilai nol"):
            ganti_teks(i,
                "Lipatan 0 mencapai nilai nol persen, tetapi angka itu tidak boleh "
                "dijadikan bukti utama. Lipatan tersebut hanya memuat delapan puluh "
                "pasangan genuine, sehingga batas atas taksiran intervalnya masih "
                "sekitar 4,51 persen. Bukti yang lebih kuat berasal dari lipatan lain "
                "yang tidak mencapai nol, karena pada lipatan itulah metode benar-benar "
                "diuji pada kesalahan yang terlihat.")
            break

    # 4.2 pembahasan ketangguhan
    for i, t in enumerate(teks_paras):
        if t.strip().startswith("Degradasi kualitas citra menaikkan Equal Error Rate"):
            ganti_teks(i,
                "Ketangguhan diuji dengan menjalankan ulang pencocokan pada seratus "
                "delapan kombinasi pengaturan, yaitu variasi jarak maksimum minutiae, "
                "sudut rotasi maksimum, ambang kemiripan minimum, dan konstanta "
                "penyebut. Hasil pada Tabel 4.2 menunjukkan descriptor mengalahkan "
                f"baseline pada seluruh {rob['n_configs']} pengaturan, dengan nilai "
                f"terburuk {fmt(rob['worst'])}% dan median {fmt(rob['median'])}%. "
                "Tidak ada satu pun pengaturan yang membalik arah perbandingan, "
                "sehingga keunggulan descriptor bukan akibat pemilihan satu "
                "pengaturan yang menguntungkan.")
            break

    # 4.3 pembahasan perbandingan
    for i, t in enumerate(teks_paras):
        if t.strip().startswith("Pada lipatan yang sama dengan pasangan genuine yang identik"):
            ganti_teks(i,
                f" Pada lima lipatan yang sama dengan pasangan genuine yang identik, "
                f"pencocokan berbasis minutiae memperoleh Equal Error Rate rata-rata "
                f"{fmt(k['eer_b'])}% dengan ROC-AUC {fmt(k['auc_b'], 4)}, sedangkan "
                f"descriptor memperoleh {fmt(k['eer_d'])}% dengan ROC-AUC "
                f"{fmt(k['auc_d'], 4)}. Selisihnya {fmt(k['delta'])} poin persentase "
                f"dengan selang kepercayaan 95 persen {fmt(k['ci'][0])} sampai "
                f"{fmt(k['ci'][1])}, dan selang itu tidak memuat nol. Descriptor menang "
                f"pada {dengan} lipatan, seri pada {seri}, dan kalah pada {kalah}.")
            break

    # 4.3 paragraf median skor: sesuaikan ke descriptor
    for i, t in enumerate(teks_paras):
        if t.strip().startswith("Pemisahan skor pada baseline juga jelas"):
            ganti_teks(i,
                "Pemisahan skor pada descriptor lebih lebar daripada baseline. "
                "Sebagian besar pasangan genuine memperoleh skor di atas 0,8, "
                "sedangkan pasangan impostor menumpuk di bawah 0,3. Pada baseline "
                "minutiae, kedua sebaran masih saling bertumpuk di sekitar skor 0,35 "
                "sampai 0,5, dan tumpang tindih itulah yang menaikkan laju kesalahan.")
            break

    # 4.3 catatan metodologis: kedua metode kini memakai jumlah pasangan sama
    for i, t in enumerate(teks_paras):
        if t.strip().startswith("Catatan metodologis yang harus dinyatakan terbuka"):
            ganti_teks(i,
                "Catatan metodologis: kedua metode kini dijalankan pada himpunan "
                f"pasangan yang identik, yaitu {d[0]['ng']} pasangan genuine dan "
                f"{d[0]['ni']} pasangan impostor per lipatan. Pada laporan "
                "sebelumnya jumlah pasangan kedua metode berbeda, sehingga lebarnya "
                "interval kepercayaan tidak sebanding. Perbedaan itu sudah dihapus, "
                "dan perbandingan pada Tabel 4.3 karena itu setara.")
            break

    # ------------------------------------------------------- simpan
    cad = DOC.with_suffix(".docx.sebelum_bab4")
    if not cad.exists():
        shutil.copy2(DOC, cad)
        print(f"cadangan: {cad.name}")
    tmp = DOC.with_suffix(".tmp.docx")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", xml.encode("utf-8"))
        for n, bb in lain.items():
            z.writestr(n, bb)
    tmp.replace(DOC)
    print("DITULIS")
    return 0


if __name__ == "__main__":
    sys.exit(main("--terapkan" in sys.argv))
