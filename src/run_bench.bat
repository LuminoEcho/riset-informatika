@echo off
REM Uji laju ekstraksi; hasilnya menentukan jumlah proses terbaik.
set PY=E:\Projects\magang\tdd-fingerprint-datasystem\.venv-gpu\Scripts\python.exe
set SRC=C:\Users\FSOS\Documents\College\RisetInformatika\Repo\src
set OUT=E:\datasets\fingerprint\processed

cd /d "%SRC%"
"%PY%" -u bench_extract.py > %OUT%\bench_extract.log 2>&1

echo BENCH_EXITCODE=%ERRORLEVEL% >> %OUT%\bench_extract.log
