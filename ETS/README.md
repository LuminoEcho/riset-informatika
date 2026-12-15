# Proposal ETS: Kiosk Absensi Biometrik Berbasis IoT

Folder ini berisi naskah proposal Evaluasi Tengah Semester (ETS) mata kuliah
Riset Informatika, Program Studi S1 Informatika, Fakultas Ilmu Komputer,
UPN "Veteran" Jawa Timur.

Judul yang diajukan:

> Rancang Bangun Kiosk Biometrik Berbasis Internet of Things dengan Verifikasi
> Sidik Jari Satu Lawan Satu untuk Absensi Kehadiran Karyawan

Penyusun: Jonathan Abimael Sutanto (23081010128)
Dosen pengampu: Dr. Basuki Rahmat, S.Si., M.T.
Tahun: 2026

## Isi folder

| Berkas | Keterangan |
|---|---|
| `Proposal_ETS_RisetInformatika_23081010128.pdf` | Naskah proposal, margin 4-4-3-3 cm, Times New Roman 12 pt, spasi 1,5 |
| `Proposal_ETS_RisetInformatika_23081010128.docx` | Sumber Word yang masih bisa disunting |
| `README.md` | Berkas ini |

## Masalah yang mau diselesaikan

Absensi manual tidak membuktikan siapa yang benar-benar hadir. Kehadiran
dicatatkan di kertas atau spreadsheet, lalu direkap manual oleh petugas. Praktik
itu punya dua kelemahan. Kehadiran mudah dititipkan, karena satu orang dapat
mencatatkan kehadiran rekannya. Rekap juga tidak dapat diperiksa ulang, karena
tidak ada data yang membuktikan orang yang dicatat benar-benar hadir saat itu.

Akibatnya kehadiran yang dicatatkan orang lain baru terungkap setelah gaji atau
penilaian kinerja sudah dihitung.

## Cara kerja sistem

Kiosk berdiri sendiri tanpa PC. Karyawan menempelkan jari ke sensor optik R307,
dan modul itu mencocokkan template 1:1 di dalam prosesornya sendiri, jadi
verifikasi tetap jalan walau jaringan sedang putus. Modul menyimpan sampai 1.000
template. Layar OLED menampilkan instruksi, keypad matriks 4x4 dipakai
memasukkan nomor induk, dan buzzer memberi umpan balik berhasil atau gagal.

Kalau verifikasi lolos, peladen FastAPI mencatat kehadiran, menyimpan cap waktu,
dan menerbitkan berkas PDF sebagai bukti yang dapat diaudit. Kalau gagal tiga
kali berturut-turut, kiosk terkunci lima menit dan mengirim log peringatan.

## Inti metode

Proposal ini tidak berhenti pada merakit kiosk. Mutu verifikasinya diukur pada
korpus publik memakai FMR, FNMR, EER, dan ROC-AUC, dengan interval kepercayaan
bootstrap pada tingkat subjek. Simulasi degradasi citra dipakai untuk
memperkirakan pengaruh batas akuisisi modul R307, dan hasilnya ditafsirkan
sebagai batas bawah, bukan kinerja kiosk sebenarnya.

## Rencana pengujian

Evaluasi memakai korpus publik MINEX III validation imagery dari NIST yang
berstatus domain publik. Korpus memuat 797 citra dari 50 subjek, masing-masing
delapan jari dengan dua kunjungan terpisah, sehingga terbentuk 397 pasangan
genuine.

Pembagian data dilakukan lima lipatan pada tingkat subjek, bukan tingkat jari,
karena dua jari dari orang yang sama saling berkorelasi. Setiap lipatan memakai
sepuluh subjek sebagai data uji dan empat puluh subjek sebagai data latih.

Metrik yang dilaporkan:

- False Match Rate, peluang menerima orang lain pada satu ambang keputusan
- False Non-Match Rate, peluang menolak orang yang benar pada ambang yang sama
- Equal Error Rate, titik ketika kedua laju kesalahan itu bertemu
- ROC-AUC, kualitas pemisahan skor di seluruh ambang

Interval kepercayaan dihitung dengan bootstrap pada tingkat subjek, karena
pasangan dari subjek yang sama saling berkorelasi.

## Status pengerjaan

Rancangan kiosk sudah lengkap, tetapi perangkat keras belum dirakit dan belum
diuji. Seluruh angka kinerja pada proposal ini berstatus target rencana, bukan
hasil pengukuran. Penelitian ini tidak menguji serangan presentasi seperti jari
palsu berbahan silikon, sehingga tidak ada klaim anti-spoofing.
