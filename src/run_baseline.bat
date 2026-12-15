@echo off
REM Jalankan baseline minutiae untuk seluruh lipatan yang belum selesai.
set PY=E:\Projects\magang\tdd-fingerprint-datasystem\.venv-gpu\Scripts\python.exe
set SRC=C:\Users\FSOS\Documents\College\RisetInformatika\Repo\src
set OUT=E:\datasets\fingerprint\processed

cd /d "%SRC%"
"%PY%" -u baseline_all_folds.py >> %OUT%\baseline_all.log 2>&1

echo BASELINE_EXITCODE=%ERRORLEVEL% >> %OUT%\baseline_all.log
