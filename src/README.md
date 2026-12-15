# src

Skrip eksperimen untuk verifikasi sidik jari satu lawan satu dengan descriptor
patch berjangkar minutiae. Seluruh angka yang masuk ke naskah berasal dari
keluaran skrip di folder ini, bukan dari perkiraan.

## Pipeline utama

`run_v2_final.bat` menjalankan seluruh rantai pada korpus MINEX III:

1. `mine_minutiae_pairs_v2.py` menambang pasangan patch berjangkar minutiae untuk
   setiap lipatan.
2. `train_descriptor_v2.py` melatih descriptor patch dengan InfoNCE.
3. `baseline_fair.py` menghitung baseline minutiae dengan orientasi sungguhan.
4. `stats_pooled.py` menghitung statistik gabungan dengan bootstrap tingkat subjek.
5. `ablation5.py` menjalankan ablasi lima baris pada lipatan 0.
6. `audit_adversarial.py` menjalankan tiga uji adversarial.
7. `verify_doc_numbers.py` memeriksa angka naskah terhadap berkas hasil mentah.

## Modul pendukung

| Berkas | Isi |
|---|---|
| `minex_loader.py` | Pembaca korpus MINEX III |
| `metrics.py` | FAR, FRR, EER, ROC-AUC dari berkas skor |
| `rebuild_minutiae_cache.py` | Cache minutiae: posisi, sudut, skala |
| `robustness.py` | Uji ketahanan terhadap 108 pengaturan pencocokan |
| `theta_impact.py` | Pengaruh orientasi terhadap keunggulan model |
| `quality_strata.py` | Analisis per lapis kualitas citra NIST |
| `leak_test.py` | Uji kebocoran identitas |
| `compare_all.py`, `compare_baselines.py`, `baseline_all_folds.py` | Perbandingan metode pada himpunan pasangan yang sama |

## Grafik dan diagram

| Berkas | Keluaran |
|---|---|
| `make_slide_figs.py` | `docs/figures/roc.png`, `eer_per_fold.png`, `ablasi.png` |
| `make_charts_uts.py` | `docs/figures/kualitas_minex.png`, `lipatan_bagi.png` |
| `make_mindmap_v2.py` | `docs/figures/mindmap.png` |
| `make_kiosk_diagrams.py` | `docs/figures/kiosk.png`, `alur_kiosk.png` |

## Dokumen

| Berkas | Keluaran |
|---|---|
| `tulis_hasil_akhir.py` | `docs/HASIL_AKHIR.md` |
| `update_angka_v2.py`, `rewrite_bab4.py` | Bab IV naskah UAS |
| `reframe2.py`, `reframe_absensi.py`, `fix_titles_abstrak.py` | Kerangka dan judul naskah |
| `verify_doc_numbers.py` | Pemeriksaan angka dokumen |
| `cek_deck_uts.py` | Pemeriksaan isi deck presentasi |

## Lingkungan

Venv GPU terpisah karena torch global di sistem hanya versi CPU:

```
E:/Projects/magang/tdd-fingerprint-datasystem/.venv-gpu/Scripts/python.exe
```

Isi: Python 3.12, torch dan torchvision build CUDA 12.8, scikit-image, pandas,
matplotlib, tqdm.

## Jalur yang ditelusuri lebih dulu

Skrip berikut berasal dari percobaan sebelum descriptor patch berjangkar
minutiae dipakai. Hasilnya tidak dipakai untuk angka akhir, tetapi disimpan
sebagai catatan proses.

- Siamese dan patch-pair: `train_siamese.py`, `train_patch.py`,
  `train_patch_fast.py`, `train_aligned.py`, `evaluate.py`, `prepare_data.py`,
  `mine_minutiae_pairs.py`, `baseline_minutiae.py`, `run_aug14.bat`,
  `run_patch5.bat`, `run_mixed0.bat`.
- Data FVC dan lintas sensor: `build_fvc_corpus.py`, `extract_fvc.py`,
  `fetch_fvc.sh`, `train_fvc_mixed.py`, `cross_sensor.py`.
- Lain-lain: `fusion_paramfree.py`, `make_hard_negatives.py`, `seed_sweep.py`,
  `bench_extract.py`, `bench_single.py`, `dryrun_v2.py`, `run_baseline.bat`,
  `run_bench.bat`, `run_desc2.bat`, `run_folds234.bat`, `run_master.bat`,
  `run_rebuild_cache.bat`.

## Aturan

- Tidak ada angka yang ditulis manual ke naskah. Semua diambil dari berkas JSON
  hasil eksekusi.
- Pembagian data selalu subject-independent. Skrip menolak berjalan bila ada ID
  subjek yang muncul di dua partisi sekaligus.
