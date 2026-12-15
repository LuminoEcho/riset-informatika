@echo off
REM Jalankan pipeline lengkap descriptor v2 pada lipatan 1 sampai 4.
REM Tiap lipatan: tambang pasangan, latih, evaluasi. Dapat dilanjutkan.
set PY=E:\Projects\magang\tdd-fingerprint-datasystem\.venv-gpu\Scripts\python.exe
set SRC=C:\Users\FSOS\Documents\College\RisetInformatika\Repo\src
set OUT=E:\datasets\fingerprint\processed

cd /d "%SRC%"

for %%F in (2 3 4) do (
  echo ===== FOLD %%F ===== >> %OUT%\folds234.log
  "%PY%" -u mine_minutiae_pairs_v2.py --fold %%F --out %OUT%\mp2_fold%%F.json >> %OUT%\folds234.log 2>&1
  "%PY%" -u train_descriptor_v2.py --pairs %OUT%\mp2_fold%%F.json --epochs 40 --batch-size 128 --lr 2e-3 --out %OUT%\desc2_fold%%F.json >> %OUT%\folds234.log 2>&1
)

echo FOLDS234_EXITCODE=%ERRORLEVEL% >> %OUT%\folds234.log
