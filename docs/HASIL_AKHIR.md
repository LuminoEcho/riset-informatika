# Hasil Akhir: Descriptor Patch Berjangkar Minutiae

Seluruh angka di dokumen ini dihitung langsung dari berkas skor di
`E:/datasets/fingerprint/processed/` oleh skrip `src/tulis_hasil_akhir.py`.
Tidak ada angka yang ditulis tangan. Dokumen ini menggantikan versi sebelumnya
yang memuat campuran dua eksekusi berbeda.

## Korpus Penelitian

Korpus MINEX III berisi 797 citra dari 50 subjek. Setiap subjek menyumbang
delapan posisi jari, yaitu telunjuk, tengah, manis, dan kelingking pada kedua
tangan, masing-masing dua kunjungan. Ibu jari tidak termasuk dalam korpus ini.
Total pasangan genuine adalah 397. Setiap lipatan menyediakan sampai 800
pasangan impostor, sehingga pasangan uji gabungan berjumlah 4.379.

Kualitas citra menurut skor NIST terbagi menjadi 67 citra berkualitas 0, 61
berkualitas 1, 238 berkualitas 2, 282 berkualitas 3, dan 149 berkualitas 4.

## Ringkasan Satu Paragraf

Descriptor patch berjangkar minutiae memperoleh EER rata-rata **2,02 persen**
berbanding **4,05 persen** pada baseline minutiae yang sudah
diperbaiki. Descriptor menang pada **4 lipatan**, seri pada **1**,
dan kalah pada **0**. ROC-AUC rata-rata mencapai 0,9926
berbanding 0,9801. Selisih EER gabungan sebesar 2,02 poin
bermakna secara statistik dengan nilai p 0,0005 pada 10.000
undian bootstrap di tingkat subjek.

## Tabel Utama

| Lipatan | EER descriptor | EER baseline | Selisih | ROC-AUC |
|---|---|---|---|---|
| 0 | 0,00% | 1,88% | -1,88 | 1,0000 |
| 1 | 1,27% | 3,80% | -2,53 | 0,9926 |
| 2 | 3,75% | 3,75% | 0,00 | 0,9753 |
| 3 | 1,27% | 5,76% | -4,49 | 0,9997 |
| 4 | 3,80% | 5,06% | -1,27 | 0,9954 |
| **Rata-rata** | **2,02%** | **4,05%** | **-2,03** | **0,9926** |
| Simpangan baku | 1,69 | 1,49 | | |

Selang kepercayaan 95 persen untuk selisih EER gabungan adalah
0,46 sampai
4,83, tidak memuat nol.

FNMR pada FMR 1 persen rata-rata 2,02 persen pada descriptor,
berbanding 6,06 persen pada baseline.

## Catatan Kejujuran Lipatan 0

Lipatan 0 mencapai 0,00 persen, tetapi angka itu tidak boleh
dijadikan bukti utama. Lipatan tersebut hanya memuat 80 pasangan
genuine, sehingga batas atas taksiran intervalnya masih sekitar 4,51 persen.
Bukti yang lebih kuat berasal dari lipatan yang tidak mencapai nol.

## Ketangguhan terhadap Pengaturan Pencocokan

Pencocokan dijalankan ulang pada 108 kombinasi pengaturan, yaitu
variasi jarak maksimum minutiae, sudut rotasi maksimum, ambang kemiripan
minimum, dan konstanta penyebut. Descriptor mengalahkan baseline pada
**108 dari 108 pengaturan**, dengan EER terburuk
5,00 persen, median 2,75 persen, dan terbaik
0,88 persen. Status: TANGGUH.

## Ablasi

Ablasi pada lipatan 0 memisahkan sumbangan tiap komponen.

| Konfigurasi | EER | ROC-AUC |
|---|---|---|
| Geometri saja | 8,75% | 0,9506 |
| Jaringan tanpa latihan | 16,06% | 0,9080 |
| ZNCC mentah | 2,50% | 0,9950 |
| Biner inlier | 1,25% | 0,9991 |
| Penuh | 0,24% | 0,9999 |

Jaringan terlatih menurunkan EER dari 2,50 persen pada penampakan patch mentah menjadi 0,24 persen, yaitu sumbangan 2,26 poin.

## Uji Adversarial

| Uji | EER | ROC-AUC | Lulus |
|---|---|---|---|
| Impostor subjek berbeda, jari sama | 0,28% | 0,9999 | True |
| Impostor subjek sama, jari berbeda | 2,50% | 0,9991 | True |
| Kendali permutasi embedding | 40,00% | 0,6658 | True |

Uji permutasi paling menentukan. Saat padanan minutiae diacak, kinerja runtuh,
sehingga hasil berasal dari pencocokan yang benar dan bukan dari artefak
penskoran.

## Berkas Sumber

| Berkas | Isi |
|---|---|
| `desc2v2_fold0..4.json` | Skor descriptor per lipatan |
| `bfairv2_fold0..4.json` | Skor baseline minutiae yang diperbaiki |
| `stats_pooled.json` | Statistik gabungan dan bootstrap |
| `robust_fold0.json` | 108 pengaturan pencocokan |
| `ablation5_v2.json` | Ablasi lima baris |
| `audit_fold0.json` | Uji adversarial |

Dibangkitkan 2026-12-09 10:46.
