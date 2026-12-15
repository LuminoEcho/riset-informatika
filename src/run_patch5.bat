@echo off
REM Jalankan konfigurasi terbaik (patch-pair, augmentasi 6) pada kelima lipatan.
REM Checkpoint per lipatan membuat proses ini dapat dilanjutkan bila terhenti.
set PY=E:\Projects\magang\tdd-fingerprint-datasystem\.venv-gpu\Scripts\python.exe
set SRC=C:\Users\FSOS\Documents\College\RisetInformatika\Repo\src
set OUT=E:\datasets\fingerprint\processed320

cd /d "%SRC%"
"%PY%" -u train_patch_fast.py ^
  --data %OUT% ^
  --condition clean ^
  --folds 0 ^
  --epochs 30 ^
  --augment-n 6 ^
  --crop 128 ^
  --batch-size 64 ^
  --width 32 ^
  --lr 1e-3 ^
  --out %OUT%\patch5.json > %OUT%\patch5.log 2>&1

"%PY%" -u train_patch_fast.py ^
  --data %OUT% ^
  --condition clean ^
  --folds 1 ^
  --epochs 30 ^
  --augment-n 6 ^
  --crop 128 ^
  --batch-size 64 ^
  --width 32 ^
  --lr 1e-3 ^
  --out %OUT%\patch5.json >> %OUT%\patch5.log 2>&1

"%PY%" -u train_patch_fast.py ^
  --data %OUT% ^
  --condition clean ^
  --folds 2 ^
  --epochs 30 ^
  --augment-n 6 ^
  --crop 128 ^
  --batch-size 64 ^
  --width 32 ^
  --lr 1e-3 ^
  --out %OUT%\patch5.json >> %OUT%\patch5.log 2>&1

"%PY%" -u train_patch_fast.py ^
  --data %OUT% ^
  --condition clean ^
  --folds 3 ^
  --epochs 30 ^
  --augment-n 6 ^
  --crop 128 ^
  --batch-size 64 ^
  --width 32 ^
  --lr 1e-3 ^
  --out %OUT%\patch5.json >> %OUT%\patch5.log 2>&1

"%PY%" -u train_patch_fast.py ^
  --data %OUT% ^
  --condition clean ^
  --folds 4 ^
  --epochs 30 ^
  --augment-n 6 ^
  --crop 128 ^
  --batch-size 64 ^
  --width 32 ^
  --lr 1e-3 ^
  --out %OUT%\patch5.json >> %OUT%\patch5.log 2>&1

echo PATCH5_EXITCODE=%ERRORLEVEL% >> %OUT%\patch5.log
