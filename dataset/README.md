# Dataset

Dokumen ini mencatat asal, lisensi, jumlah, dan cara memperoleh setiap dataset
yang dipakai pada penelitian ini. Seluruh angka di bawah sudah diverifikasi
dengan membaca berkas dataset itu sendiri, bukan dikutip dari ringkasan pihak
ketiga.

## Ringkasan

| Dataset | Peran | Subjek | Jari | Citra | Pasangan genuine | Akses |
|---|---|---|---|---|---|---|
| MINEX III validation | Pelatihan dan evaluasi utama | 50 | 400 | 797 | 397 | Publik domain, GitHub |
| SOCOFing | Pembanding silang | 600 | 6.000 | 6.000 | tidak ada | Kaggle, gratis |
| Simulasi R307 | Uji ketahanan domain | 50 | 400 | 797 | 397 | Turunan MINEX III |

Catatan penting: SOCOFing memiliki satu impresi per jari sehingga **tidak dapat
membentuk pasangan genuine**. Dataset itu hanya bisa dipakai untuk klasifikasi
identitas atau pembanding kualitas citra, bukan untuk mengukur FMR dan FNMR
verifikasi 1:1.

## 1. MINEX III validation imagery

**Sumber.** National Institute of Standards and Technology (NIST), paket
validasi Minutia Exchange III. Karya Pemerintah Amerika Serikat, tidak berhak
cipta, domain publik menurut 17 U.S.C. Section 105.

Repositori: https://github.com/usnistgov/minex
Folder: `minexiii/validation/validation_imagery_raw`

**Struktur nama berkas.** `<encounter><subjek>_<jari>.gray`

- `encounter` bernilai `a` atau `b`, dua kunjungan berbeda untuk orang yang sama.
- `subjek` tiga digit, misalnya `001`.
- `jari` dua digit, misalnya `02`.

**Kesalahan yang sering terjadi pada sumber pihak ketiga.** Beberapa ringkasan
menyebut dataset ini memiliki 100 subjek. Itu keliru. `a001` dan `b001` adalah
**orang yang sama** pada dua kunjungan berbeda, sehingga subjek sebenarnya
berjumlah **50**, masing-masing dengan 8 jari dan 2 impresi per jari.

**Angka terverifikasi** (dihitung langsung dari 802 berkas yang diunduh):

| Properti | Nilai |
|---|---|
| Berkas total | 802 |
| Citra sidik jari nyata | 797 |
| Berkas pendukung bukan sidik jari | 5 (black, white, gradient, random_rects, make_pairs.py) |
| Subjek | 50 |
| Jari unik | 400 |
| Encounter | 397 pada `a`, 400 pada `b` |
| Pasangan genuine | 397 |
| Pasangan impostor yang mungkin | 316.809 |
| Format | 8 bit greyscale tanpa header, dimensi dicatat di header C++ |
| Ukuran | 167x191 sampai 571x663 piksel, 787 ukuran berbeda |
| Kualitas | 5 tingkat (skor 0-4): poor, fair, good, very good, excellent |
| Ukuran unduhan | 114.366.177 bita |

**Verifikasi silang.** NIST menyertakan daftar pasangan bawaan pada
`minexiii_validation_data.h`. Daftar pasangan genuine hasil pembacaan ulang
mandiri cocok **identik** dengan daftar NIST: 397 pasangan, nol selisih.
Verifikasi ini dijalankan oleh `src/minex_loader.py`.

**Cara memperoleh.** Unduh langsung, tanpa akun, tanpa perjanjian:

```
python src/fetch_minex.py --out E:/datasets/fingerprint/minexiii
```

**Kelebihan untuk penelitian ini.** Satu-satunya dataset sidik jari publik yang
menyediakan dua impresi per jari, sehingga pasangan genuine dan impostor dapat
dibentuk tanpa rekayasa. Kualitas citra tinggi, berasal dari pemindai forensik.

**Kelemahan.** Hanya 50 subjek. Citra berasal dari pemindai forensik, bukan
sensor optik murah, sehingga terdapat perbedaan domain terhadap kiosk.

## 2. SOCOFing

**Sumber.** Shehu, Y. I., Ruiz-Garcia, A., Palade, V., & James, A. (2018).
Sokoto Coventry Fingerprint Dataset. arXiv:1807.10609.
https://arxiv.org/abs/1807.10609

**Komposisi menurut paper.** 6.000 citra dari 600 subjek, masing-masing satu
impresi per jari. Tersedia versi asli dan tiga varian altered: central
rotation, Z-cut, dan obliteration.

**Cara memperoleh.** Kaggle, dataset `ruizgarcia/socofing`. Tidak ada Kaggle CLI
di mesin penelitian, sehingga unduhan dilakukan manual melalui peramban, lalu
diekstrak ke `E:/datasets/fingerprint/socofing/`.

**Peran dalam penelitian ini.** Pembanding silang untuk kualitas citra dan
ketahanan model terhadap variasi altered. **Bukan** sumber pasangan genuine,
karena hanya ada satu impresi per jari.

**Catatan verifikasi.** Paper menyebut 500 dpi, tetapi resolusi piksel asli yang
dilaporkan beberapa pengguna adalah 96x103. Angka ini **belum diverifikasi
langsung** karena berkas belum diunduh. Verifikasi dilakukan saat data
tersedia, dan angka yang dipakai di naskah adalah hasil pengukuran sendiri.

## 3. Simulasi kondisi R307

Bukan dataset terpisah, melainkan turunan dari MINEX III. Dua pembatas modul
R307 yang sudah diverifikasi dari manual GROW diterapkan pada citra bersih:

1. Penurunan resolusi ke ukuran buffer modul, 256x288 piksel.
2. Kuantisasi ke 4 bit per piksel atau 16 tingkat abu-abu, sesuai batas ekspor
   UART.

Fungsi `degrade_r307()` pada `src/prepare_data.py` menerapkan keduanya.
Kondisi ini **simulasi**, bukan data dari perangkat keras, dan harus dinyatakan
demikian di naskah. Tujuannya mengukur seberapa besar penurunan kinerja yang
disebabkan keterbatasan akuisisi, bukan mengklaim kinerja kiosk sebenarnya.

## Aturan repositori

- Data mentah tidak pernah di-commit. Berkas berada di `E:/datasets/`, di luar
  repositori.
- Yang dikomit hanya dokumentasi ini dan skrip yang dapat memverifikasi jumlah.
- Data biometrik responden, bila ada, tidak pernah masuk repositori publik.

## Verifikasi

```
# struktur dan jumlah
python src/minex_loader.py --check

# unduh ulang dari sumber
python src/fetch_minex.py --out E:/datasets/fingerprint/minexiii
```

Angka yang dipakai di naskah adalah keluaran skrip ini, bukan angka pada tabel
di atas, apabila keduanya berbeda.
