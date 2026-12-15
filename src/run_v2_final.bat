@echo off
REM ===========================================================================
REM Pipeline otomatis setelah cache orientasi selesai dibangun.
REM
REM Skrip ini menunggu minutiae_cache_v2.json muncul, lalu menjalankan ulang
REM seluruh rantai dengan orientasi sungguhan:
REM   1. tambang pasangan SE(2) untuk kelima lipatan
REM   2. latih dan evaluasi kelima lipatan
REM   3. baseline yang diperbaiki, kelima lipatan
REM   4. statistik gabungan dengan bootstrap dua arah
REM   5. ablasi lima baris pada lipatan 0
REM   6. uji adversarial pada lipatan 0
REM
REM Hasil lama disalin ke folder arsip_theta0 lebih dulu, sehingga angka
REM sebelumnya tetap tersedia untuk perbandingan dan tidak tertimpa.
REM ===========================================================================

set PY=E:\Projects\magang\tdd-fingerprint-datasystem\.venv-gpu\Scripts\python.exe
set SRC=C:\Users\FSOS\Documents\College\RisetInformatika\Repo\src
set OUT=E:\datasets\fingerprint\processed
set LOG=%OUT%\v2_final.log
set CACHE=%OUT%\minutiae_cache_v2.json

cd /d "%SRC%"

echo ================================================== >> "%LOG%"
echo MULAI MENUNGGU CACHE v2: %DATE% %TIME% >> "%LOG%"
echo ================================================== >> "%LOG%"

:waitloop
if exist "%CACHE%" goto ready
timeout /t 60 /nobreak >nul
goto waitloop

:ready
echo CACHE v2 DITEMUKAN: %DATE% %TIME% >> "%LOG%"

REM --- arsipkan hasil theta nol agar tidak tertimpa
if not exist "%OUT%\arsip_theta0" mkdir "%OUT%\arsip_theta0"
for %%F in (0 1 2 3 4) do (
  if exist "%OUT%\mp2_fold%%F.json"    copy /y "%OUT%\mp2_fold%%F.json"    "%OUT%\arsip_theta0\" >nul
  if exist "%OUT%\desc2_fold%%F.json"  copy /y "%OUT%\desc2_fold%%F.json"  "%OUT%\arsip_theta0\" >nul
  if exist "%OUT%\bfair_fold%%F.json"  copy /y "%OUT%\bfair_fold%%F.json"  "%OUT%\arsip_theta0\" >nul
)
echo Hasil theta nol diarsipkan ke arsip_theta0 >> "%LOG%"

REM --- 1 dan 2: tambang lalu latih setiap lipatan
for %%F in (0 1 2 3 4) do (
  echo ===== LIPATAN %%F: TAMBANG + LATIH ===== >> "%LOG%"
  "%PY%" -u mine_minutiae_pairs_v2.py --cache "%CACHE%" --fold %%F --out "%OUT%\mp2v2_fold%%F.json" >> "%LOG%" 2>&1
  if errorlevel 1 goto gagal_tambang
  "%PY%" -u train_descriptor_v2.py --cache "%CACHE%" --pairs "%OUT%\mp2v2_fold%%F.json" --epochs 40 --batch-size 128 --lr 2e-3 --impostor-limit 800 --out "%OUT%\desc2v2_fold%%F.json" >> "%LOG%" 2>&1
  if errorlevel 1 goto gagal_latih
)

REM --- 3: baseline diperbaiki dengan orientasi sungguhan
REM Parameter harus sama dengan run sebelumnya (max-dist 14, c 8, 800 impostor)
REM agar perbandingan hanya mengukur pengaruh orientasi. Mengubah jarak
REM sekaligus akan mencampur dua sebab menjadi satu angka.
for %%F in (0 1 2 3 4) do (
  echo ===== LIPATAN %%F: BASELINE ===== >> "%LOG%"
  "%PY%" -u baseline_fair.py --cache "%CACHE%" --fold %%F --max-dist 14 --max-dtheta 30 --c 8 --impostor-limit 800 --out "%OUT%\bfairv2_fold%%F.json" >> "%LOG%" 2>&1
  if errorlevel 1 goto gagal_baseline
)

REM --- 4: statistik gabungan
echo ===== STATISTIK GABUNGAN ===== >> "%LOG%"
"%PY%" -u stats_pooled.py --model desc2v2 --baseline bfairv2 --n-boot 10000 >> "%LOG%" 2>&1
if errorlevel 1 goto gagal_stats

REM --- 5: ablasi lima baris
echo ===== ABLASI LIMA BARIS ===== >> "%LOG%"
"%PY%" -u ablation5.py --folds 0 --out "%OUT%\ablation5_v2.json" >> "%LOG%" 2>&1
if errorlevel 1 goto gagal_ablasi

REM --- 6: uji adversarial
echo ===== UJI ADVERSARIAL ===== >> "%LOG%"
"%PY%" -u audit_adversarial.py --cache "%CACHE%" --fold 0 >> "%LOG%" 2>&1
if errorlevel 1 goto gagal_audit

REM --- 7: verifikasi angka dokumen
echo ===== VERIFIKASI ANGKA ===== >> "%LOG%"
"%PY%" -u verify_doc_numbers.py >> "%LOG%" 2>&1

echo ================================================== >> "%LOG%"
echo SELESAI BERSIH: %DATE% %TIME% >> "%LOG%"
echo V2FINAL_STATUS=SUKSES >> "%LOG%"
goto akhir

:gagal_tambang
echo GAGAL PENAMBANGAN LIPATAN: %DATE% %TIME% >> "%LOG%"
echo V2FINAL_STATUS=GAGAL_TAMBANG >> "%LOG%"
goto akhir

:gagal_latih
echo GAGAL PELATIHAN LIPATAN: %DATE% %TIME% >> "%LOG%"
echo V2FINAL_STATUS=GAGAL_LATIH >> "%LOG%"
goto akhir

:gagal_baseline
echo GAGAL BASELINE LIPATAN: %DATE% %TIME% >> "%LOG%"
echo V2FINAL_STATUS=GAGAL_BASELINE >> "%LOG%"
goto akhir

:gagal_stats
echo GAGAL STATISTIK GABUNGAN: %DATE% %TIME% >> "%LOG%"
echo V2FINAL_STATUS=GAGAL_STATS >> "%LOG%"
goto akhir

:gagal_ablasi
echo GAGAL ABLASI: %DATE% %TIME% >> "%LOG%"
echo V2FINAL_STATUS=GAGAL_ABLASI >> "%LOG%"
goto akhir

:gagal_audit
echo GAGAL UJI ADVERSARIAL: %DATE% %TIME% >> "%LOG%"
echo V2FINAL_STATUS=GAGAL_AUDIT >> "%LOG%"
goto akhir

:akhir
echo ================================================== >> "%LOG%"
