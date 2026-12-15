@echo off
REM Latih dengan data FVC sebagai tambahan, lalu evaluasi pada MINEX III.
set PY=E:\Projects\magang\tdd-fingerprint-datasystem\.venv-gpu\Scripts\python.exe
set SRC=C:\Users\FSOS\Documents\College\RisetInformatika\Repo\src
set OUT=E:\datasets\fingerprint\combined

cd /d "%SRC%"
"%PY%" -u train_fvc_mixed.py --folds 0 --epochs 30 --augment-n 6 --crop 128 --width 32 --lr 1e-3 --batch-size 64 --out %OUT%\mixed_fold0.json > %OUT%\mixed0.log 2>&1
echo MIXED0_EXIT=%ERRORLEVEL% >> %OUT%\mixed0.log
