@echo off
REM Latih descriptor v2 dengan pasangan hasil penambangan SE(2).
set PY=E:\Projects\magang\tdd-fingerprint-datasystem\.venv-gpu\Scripts\python.exe
set SRC=C:\Users\FSOS\Documents\College\RisetInformatika\Repo\src
set OUT=E:\datasets\fingerprint\processed

cd /d "%SRC%"
"%PY%" -u train_descriptor_v2.py ^
  --pairs %OUT%\mp2_fold0.json ^
  --epochs 40 ^
  --batch-size 128 ^
  --lr 2e-3 ^
  --out %OUT%\desc2_fold0.json > %OUT%\desc2.log 2>&1

echo DESC2_EXITCODE=%ERRORLEVEL% >> %OUT%\desc2.log
