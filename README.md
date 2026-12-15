# Kiosk Absensi Biometrik Berbasis IoT dengan Verifikasi Sidik Jari 1:1

Naskah dan kode penelitian mata kuliah Riset Informatika, Program Studi S1
Informatika, Fakultas Ilmu Komputer, UPN "Veteran" Jawa Timur.

Penyusun: Jonathan Abimael Sutanto (23081010128)
Dosen pengampu: Dr. Basuki Rahmat, S.Si., M.T.
Tahun: 2026

## Masalah yang diselesaikan

Absensi manual tidak membuktikan siapa yang benar-benar hadir. Kehadiran
dicatatkan di kertas atau spreadsheet, lalu direkap manual. Satu orang dapat
mencatatkan kehadiran rekannya, dan ketika rekap dipertanyakan tidak ada data
yang dapat diperiksa ulang.

Sidik jari menawarkan jalan keluar karena ciri fisik tidak dapat dititipkan
seperti kartu. Kiosk berdiri sendiri di pintu masuk, karyawan menempelkan jari,
dan kiosk memverifikasi identitas secara satu lawan satu terhadap template yang
terikat pada nomor induk yang diklaim.

## Cara kerja sistem

Kiosk berdiri sendiri tanpa PC. Modul optik GROW R307 mencocokkan template 1:1
di prosesornya sendiri dan menyimpan sampai 1.000 template, sehingga verifikasi
tetap jalan walau jaringan sedang putus. Layar OLED menampilkan instruksi,
keypad matriks 4x4 dipakai memasukkan nomor induk, dan buzzer memberi umpan
balik berhasil atau gagal.

Sisi peladen berisi aplikasi FastAPI, basis data relasional, dan layanan
penerbitan berkas PDF. Keduanya terhubung melalui jaringan lokal.

Alur berjalan dalam enam langkah. Kiosk siaga meminta jari ditempelkan. Karyawan
memasukkan nomor induk. Kiosk mengambil nomor template yang terikat padanya.
Jari ditempelkan dan modul mencocokkan 1:1. Jika gagal tiga kali berturut-turut,
kiosk terkunci lima menit dan mengirim log peringatan. Jika berhasil, peladen
mencatat kehadiran dan menerbitkan berkas PDF.

## Inti metode

Yang diuji bukan perangkat kerasnya, melainkan mutu verifikasinya. Pendekatan
yang dipakai adalah descriptor patch berjangkar minutiae.

Setiap minutiae dipotong sebagai patch 64x64 piksel, lalu patch diputar sebesar
minus theta sehingga arahnya seragam. Penyelarasan geometris dilakukan di luar
jaringan, bukan dipelajari oleh jaringan. Konsekuensinya jaringan cukup
mempelajari rupa lokal, modelnya kecil (157 ribu parameter), dan butuh data
sedikit. Pelatihan memakai InfoNCE simetris pada batch yang seluruhnya positif,
sehingga setiap pasangan lain di batch otomatis menjadi negatif.

Penskoran pasangan menormalkan jumlah inlier dengan penyebut min(n1, n2) ditambah
8. Konstanta 8 mencegah pasangan dengan sedikit minutiae mendapat skor tinggi
karena kebetulan.

## Perangkat keras

| Komponen | Spesifikasi | Harga |
|---|---|---|
| ESP32 WROOM-32 | DevKit V1 38 pin, Wi-Fi 2.4 GHz | Rp 65.000 |
| Sensor sidik jari R307 | Optik 500 DPI, UART 57.600 bps, pencocokan onboard | Rp 165.000 |
| OLED 0.96 inci | 128x64, I2C SSD1306 | Rp 28.000 |
| Keypad matriks 4x4 | Sakelar taktil 12 mm | Rp 12.000 |
| Buzzer aktif | Umpan balik 5V | Rp 8.000 |
| Adaptor 5V 3A | Jack DC plus kabel pembagi daya | Rp 38.000 |
| Kabel dan PCB | Jumper, header, kapasitor 1000 uF | Rp 15.000 |
| Boks akrilik | 3 mm, potong laser | Rp 45.000 |

## Hasil

Empat lipatan menang dan satu lipatan seri, tanpa kalah. Angka di bawah berasal
dari berkas skor di `E:/datasets/fingerprint/processed/`.

| Metrik | Descriptor | Baseline minutiae |
|---|---|---|
| Equal Error Rate (gabungan lima lipatan) | 2,02 persen | 4,03 persen |
| ROC-AUC (gabungan lima lipatan) | 0,9924 | 0,9797 |

Selisih EER gabungan 2,02 poin (rata-rata lima lipatan 2,02 persen berbanding
4,05 persen) dengan selang kepercayaan 95 persen +0,46 sampai +4,83, dan
nilai p 0,0005 dari 10.000 undian bootstrap pada tingkat subjek.

Uji adversarial: impostor subjek berbeda pada jari sama 0,28 persen, impostor
subjek sama pada jari berbeda 2,50 persen, dan kendali permutasi embedding 40,00
persen. Uji permutasi paling menentukan, karena saat padanan minutiae diacak
kinerjanya runtuh, sehingga hasil berasal dari pencocokan yang benar.

## Sebaran berkas

| Berkas | Keterangan |
|---|---|
| `ETS/Proposal_ETS_RisetInformatika_23081010128.pdf` | Proposal ETS, sumber DOCX tersedia di sebelahnya |
| `UAS/Paper_UAS_RisetInformatika_23081010128.pdf` | Naskah UAS, sumber DOCX tersedia di sebelahnya |
| `UAS/Slide_UAS_RisetInformatika_23081010128.html` | Deck presentasi 11 slide, navigasi panah keyboard |
| `docs/HASIL_AKHIR.md` | Ringkasan hasil beserta tabel per lipatan |
| `docs/figures/` | Grafik dan diagram pendukung |
| `dataset/README.md` | Asal, lisensi, jumlah, dan cara memperoleh dataset |
| `src/` | Seluruh skrip eksperimen, dapat dijalankan ulang |

## Dataset

Evaluasi memakai korpus publik MINEX III validation imagery dari NIST yang
berstatus domain publik. Korpus memuat 797 citra dari 50 subjek, masing-masing
delapan jari dengan dua kunjungan terpisah, sehingga terbentuk 397 pasangan
genuine. Pembagian data dilakukan lima lipatan pada tingkat subjek, bukan tingkat
jari.

Rincian asal, lisensi, struktur nama berkas, dan kesalahan pembacaan yang sering
terjadi ada di `dataset/README.md`.

## Batasan

Rancangan kiosk sudah lengkap, tetapi perangkat keras belum dirakit dan belum
diuji. Evaluasi seluruhnya memakai korpus publik, bukan data responden lokal.
Penelitian tidak menguji serangan presentasi seperti jari palsu berbahan silikon,
sehingga tidak ada klaim mengenai anti-spoofing. Klaim dibatasi pada 50 subjek
yang tersedia.

## Sitasi

Daftar pustaka lengkap dalam format APA ada di bagian akhir naskah UAS. Rujukan
utama: Maltoni dkk. (2009) untuk tinjauan sistem biometrik, Mantech Electronics
(2024) untuk lembar data modul R307, serta NIST untuk korpus MINEX III.
