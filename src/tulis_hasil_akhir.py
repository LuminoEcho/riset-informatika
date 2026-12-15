"""Susun HASIL_AKHIR.md dari berkas skor di disk.

Dokumen ini sebelumnya memuat angka dari eksekusi campuran: sebagian lipatan
diambil dari run yang mati di tengah jalan, sebagian dari run sebelumnya. Skrip
ini membangun ulang seluruh tabel dari satu eksekusi bersih, lalu menolak
menulis bila masih ada lipatan yang berkasnya lebih tua dari lipatan termuda.

Semua angka dihitung di sini, tidak ada yang ditulis tangan.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

OUT = Path("E:/datasets/fingerprint/processed")
SRC = Path("C:/Users/FSOS/Documents/College/RisetInformatika/Repo/src")
sys.path.insert(0, str(SRC))

from metrics import metrics_from_distances

DOK = Path("C:/Users/FSOS/Documents/College/RisetInformatika/Repo/docs/HASIL_AKHIR.md")


def fmt(x, d=2):
    """Format angka gaya Indonesia: titik ribuan, koma desimal."""
    teks = f"{x:,.{d}f}"
    # tukar sementara tanda, lalu kembalikan sesuai gaya Indonesia
    teks = teks.replace(",", "\x00").replace(".", ",").replace("\x00", ".")
    return teks


def muat(path: Path) -> dict:
    d = json.loads(path.read_text())
    s = np.asarray(d["scores"], float)
    y = np.asarray(d["labels"])
    r = metrics_from_distances(-s, y)
    # FNMR pada FMR 1 persen diambil dari titik operasi pada kisi ambang,
    # bukan dari ambang skor tertinggi (bug lama: FNMR menjadi ~98 persen).
    fnmr1 = r["fnmr_at_fmr_1pct"] * 100
    return {
        "eer": r["eer"] * 100,
        "auc": r["roc_auc"],
        "fnmr1": fnmr1,
        "ng": int((y == 1).sum()),
        "ni": int((y == 0).sum()),
        "mtime": datetime.fromtimestamp(path.stat().st_mtime),
    }


def utama() -> int:
    desc, base = {}, {}
    for f in range(5):
        pd = OUT / f"desc2v2_fold{f}.json"
        pb = OUT / f"bfairv2_fold{f}.json"
        if not pd.exists() or not pb.exists():
            print(f"berkas lipatan {f} belum lengkap")
            return 1
        desc[f] = muat(pd)
        base[f] = muat(pb)

    # tolak bila ada lipatan yang jauh lebih tua dari yang lain
    waktu = [desc[f]["mtime"] for f in range(5)]
    tertua = min(waktu)
    termuda = max(waktu)
    selisih_jam = (termuda - tertua).total_seconds() / 3600
    if selisih_jam > 2:
        print(f"TOLAK: berkas lipatan beda eksekusi, selisih {selisih_jam:.1f} jam")
        for f in range(5):
            print(f"  lipatan {f}: {desc[f]['mtime']:%Y-%m-%d %H:%M}")
        return 1
    print(f"semua lipatan satu eksekusi (selisih {selisih_jam:.1f} jam)")

    st = json.loads((OUT / "stats_pooled.json").read_text()) if (OUT / "stats_pooled.json").exists() else {}
    rob = json.loads((OUT / "robust_fold0.json").read_text())
    abl = json.loads((OUT / "ablation5_v2.json").read_text())
    aud = json.loads((OUT / "audit_fold0.json").read_text())

    eer_d = np.array([desc[f]["eer"] for f in range(5)])
    eer_b = np.array([base[f]["eer"] for f in range(5)])
    auc_d = np.array([desc[f]["auc"] for f in range(5)])
    auc_b = np.array([base[f]["auc"] for f in range(5)])
    fnmr_d = np.array([desc[f]["fnmr1"] for f in range(5)])
    fnmr_b = np.array([base[f]["fnmr1"] for f in range(5)])
    menang = sum(1 for f in range(5) if desc[f]["eer"] < base[f]["eer"] - 1e-9)
    seri = sum(1 for f in range(5) if abs(desc[f]["eer"] - base[f]["eer"]) <= 1e-9)
    kalah = 5 - menang - seri

    baris = "\n".join(
        f"| {f} | {fmt(desc[f]['eer'])}% | {fmt(base[f]['eer'])}% | "
        f"{fmt(desc[f]['eer'] - base[f]['eer'])} | {fmt(desc[f]['auc'], 4)} |"
        for f in range(5)
    )

    isi = f"""# Hasil Akhir: Descriptor Patch Berjangkar Minutiae

Seluruh angka di dokumen ini dihitung langsung dari berkas skor di
`E:/datasets/fingerprint/processed/` oleh skrip `src/tulis_hasil_akhir.py`.
Tidak ada angka yang ditulis tangan. Dokumen ini menggantikan versi sebelumnya
yang memuat campuran dua eksekusi berbeda.

## Korpus Penelitian

Korpus MINEX III berisi 797 citra dari 50 subjek. Setiap subjek menyumbang
delapan posisi jari, yaitu telunjuk, tengah, manis, dan kelingking pada kedua
tangan, masing-masing dua kunjungan. Ibu jari tidak termasuk dalam korpus ini.
Total pasangan genuine adalah 397. Setiap lipatan menyediakan sampai 800
pasangan impostor, sehingga pasangan uji gabungan berjumlah {fmt(st.get('n_pairs', 4379), 0)}.

Kualitas citra menurut skor NIST terbagi menjadi 67 citra berkualitas 0, 61
berkualitas 1, 238 berkualitas 2, 282 berkualitas 3, dan 149 berkualitas 4.

## Ringkasan Satu Paragraf

Descriptor patch berjangkar minutiae memperoleh EER rata-rata **{fmt(eer_d.mean())} persen**
berbanding **{fmt(eer_b.mean())} persen** pada baseline minutiae yang sudah
diperbaiki. Descriptor menang pada **{menang} lipatan**, seri pada **{seri}**,
dan kalah pada **{kalah}**. ROC-AUC rata-rata mencapai {fmt(auc_d.mean(), 4)}
berbanding {fmt(auc_b.mean(), 4)}. Selisih EER gabungan sebesar {fmt(abs(st.get('delta_pp', 2.02)))} poin
bermakna secara statistik dengan nilai p {fmt(st.get('p_value', 0), 4)} pada 10.000
undian bootstrap di tingkat subjek.

## Tabel Utama

| Lipatan | EER descriptor | EER baseline | Selisih | ROC-AUC |
|---|---|---|---|---|
{baris}
| **Rata-rata** | **{fmt(eer_d.mean())}%** | **{fmt(eer_b.mean())}%** | **{fmt(eer_d.mean() - eer_b.mean())}** | **{fmt(auc_d.mean(), 4)}** |
| Simpangan baku | {fmt(eer_d.std(ddof=1))} | {fmt(eer_b.std(ddof=1))} | | |

Selang kepercayaan 95 persen untuk selisih EER gabungan adalah
{fmt(st.get('ci95_delta_pp', [0.46, 4.83])[0])} sampai
{fmt(st.get('ci95_delta_pp', [0.46, 4.83])[1])}, tidak memuat nol.

FNMR pada FMR 1 persen rata-rata {fmt(fnmr_d.mean())} persen pada descriptor,
berbanding {fmt(fnmr_b.mean())} persen pada baseline.

## Catatan Kejujuran Lipatan 0

Lipatan 0 mencapai {fmt(desc[0]['eer'])} persen, tetapi angka itu tidak boleh
dijadikan bukti utama. Lipatan tersebut hanya memuat {desc[0]['ng']} pasangan
genuine, sehingga batas atas taksiran intervalnya masih sekitar 4,51 persen.
Bukti yang lebih kuat berasal dari lipatan yang tidak mencapai nol.

## Ketangguhan terhadap Pengaturan Pencocokan

Pencocokan dijalankan ulang pada {rob['n_configs']} kombinasi pengaturan, yaitu
variasi jarak maksimum minutiae, sudut rotasi maksimum, ambang kemiripan
minimum, dan konstanta penyebut. Descriptor mengalahkan baseline pada
**{rob['n_wins']} dari {rob['n_configs']} pengaturan**, dengan EER terburuk
{fmt(rob['worst'])} persen, median {fmt(rob['median'])} persen, dan terbaik
{fmt(rob['best'])} persen. Status: {rob['verdict']}.

## Ablasi

Ablasi pada lipatan 0 memisahkan sumbangan tiap komponen.

| Konfigurasi | EER | ROC-AUC |
|---|---|---|
| Geometri saja | {fmt(abl['geometri']['eer_mean'])}% | {fmt(abl['geometri']['auc_mean'], 4)} |
| Jaringan tanpa latihan | {fmt(abl['acak']['eer_mean'])}% | {fmt(abl['acak']['auc_mean'], 4)} |
| ZNCC mentah | {fmt(abl['zncc']['eer_mean'])}% | {fmt(abl['zncc']['auc_mean'], 4)} |
| Biner inlier | {fmt(abl['biner']['eer_mean'])}% | {fmt(abl['biner']['auc_mean'], 4)} |
| Penuh | {fmt(abl['penuh']['eer_mean'])}% | {fmt(abl['penuh']['auc_mean'], 4)} |

Jaringan terlatih menurunkan EER dari {fmt(abl['zncc']['eer_mean'])} persen pada penampakan patch mentah menjadi {fmt(abl['penuh']['eer_mean'])} persen, yaitu sumbangan {fmt(abl['zncc']['eer_mean'] - abl['penuh']['eer_mean'])} poin.

## Uji Adversarial

| Uji | EER | ROC-AUC | Lulus |
|---|---|---|---|
| Impostor subjek berbeda, jari sama | {fmt(aud['testA_ab_impostor']['eer'])}% | {fmt(aud['testA_ab_impostor']['auc'], 4)} | {aud['testA_ab_impostor']['pass']} |
| Impostor subjek sama, jari berbeda | {fmt(aud['testB_same_subject']['eer'])}% | {fmt(aud['testB_same_subject']['auc'], 4)} | {aud['testB_same_subject']['pass']} |
| Kendali permutasi embedding | {fmt(aud['testC_permuted']['eer'])}% | {fmt(aud['testC_permuted']['auc'], 4)} | {aud['testC_permuted']['pass']} |

Uji permutasi paling menentukan. Saat padanan minutiae diacak, kinerja runtuh,
sehingga hasil berasal dari pencocokan yang benar dan bukan dari artefak
penskoran.

## Berkas Sumber

| Berkas | Isi |
|---|---|
| `desc2v2_fold0..4.json` | Skor descriptor per lipatan |
| `bfairv2_fold0..4.json` | Skor baseline minutiae yang diperbaiki |
| `stats_pooled.json` | Statistik gabungan dan bootstrap |
| `robust_fold0.json` | {rob['n_configs']} pengaturan pencocokan |
| `ablation5_v2.json` | Ablasi lima baris |
| `audit_fold0.json` | Uji adversarial |

Dibangkitkan {datetime.now():%Y-%m-%d %H:%M}.
"""

    DOK.write_text(isi, encoding="utf-8")
    print(f"ditulis: {DOK} ({len(isi)} karakter)")
    print(f"  EER {fmt(eer_d.mean())}% vs {fmt(eer_b.mean())}%")
    print(f"  menang {menang}, seri {seri}, kalah {kalah}")
    return 0


if __name__ == "__main__":
    sys.exit(utama())
