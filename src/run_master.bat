@echo off
REM ===========================================================================
REM Peluncur induk: bangun ulang cache lalu jalankan pipeline penuh.
REM
REM Dipakai agar seluruh pekerjaan dapat dilanjutkan setelah komputer mati.
REM Cache dibangun ulang secara bertahap: berkas bagian yang sudah ada dilewati,
REM sehingga melanjutkan dari 742/797 tidak mengulang pekerjaan sebelumnya.
REM
REM Bila cache sudah lengkap, langkah pertama langsung selesai dan pipeline
REM berjalan tanpa menunggu. Bila belum, langkah pertama melanjutkan sisanya.
REM ===========================================================================

set PY=E:\Projects\magang\tdd-fingerprint-datasystem\.venv-gpu\Scripts\python.exe
set SRC=C:\Users\FSOS\Documents\College\RisetInformatika\Repo\src
set OUT=E:\datasets\fingerprint\processed
set LOG=%OUT%\master.log

cd /d "%SRC%"

echo ==================================================>> "%LOG%"
echo MULAI INDUK: %DATE% %TIME%>> "%LOG%"

REM --- 1: cache. Dilewati bila cache v2 sudah ada.
if exist "%OUT%\minutiae_cache_v2.json" (
  echo Cache v2 sudah ada, lewati pembangunan>> "%LOG%"
  goto pipeline
)
echo ===== MEMBANGUN CACHE =====>> "%LOG%"
"%PY%" -u rebuild_minutiae_cache.py>> "%LOG%" 2>&1
if errorlevel 1 (
  echo GAGAL MEMBANGUN CACHE: %DATE% %TIME%>> "%LOG%"
  echo MASTER_STATUS=GAGAL_CACHE>> "%LOG%"
  goto akhir
)
echo Cache selesai: %DATE% %TIME%>> "%LOG%"

:pipeline
REM --- 2: pipeline penuh. Skrip ini sudah gagal-cepat dan menulis statusnya sendiri.
echo ===== PIPELINE =====>> "%LOG%"
call "%SRC%\run_v2_final.bat"

echo MASTER_STATUS=SELESAI: %DATE% %TIME%>> "%LOG%"

:akhir
echo ==================================================>> "%LOG%"
