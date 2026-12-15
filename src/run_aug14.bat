@echo off
REM Jalankan pelatihan patch-pair dengan augmentasi 14 varian.
REM Dipanggil sebagai berkas .bat agar tidak bergantung pada kutipan shell.
set PY=E:\Projects\magang\tdd-fingerprint-datasystem\.venv-gpu\Scripts\python.exe
set SRC=C:\Users\FSOS\Documents\College\RisetInformatika\Repo\src
set OUT=E:\datasets\fingerprint\processed320

cd /d "%SRC%"
"%PY%" -u train_patch_fast.py ^
  --data %OUT% ^
  --condition clean ^
  --folds 0 ^
  --epochs 40 ^
  --augment-n 14 ^
  --crop 128 ^
  --batch-size 64 ^
  --width 32 ^
  --lr 1e-3 ^
  --out %OUT%\aug14.json > %OUT%\aug14.log 2>&1

echo EXITCODE=%ERRORLEVEL% >> %OUT%\aug14.log
