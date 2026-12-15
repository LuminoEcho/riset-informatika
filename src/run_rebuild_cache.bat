@echo off
REM Bangun ulang cache minutiae dengan orientasi yang benar, paralel.
set PY=E:\Projects\magang\tdd-fingerprint-datasystem\.venv-gpu\Scripts\python.exe
set SRC=C:\Users\FSOS\Documents\College\RisetInformatika\Repo\src
set OUT=E:\datasets\fingerprint\processed

cd /d "%SRC%"
"%PY%" -u rebuild_minutiae_cache.py > %OUT%\rebuild_cache.log 2>&1

echo REBUILD_EXITCODE=%ERRORLEVEL% >> %OUT%\rebuild_cache.log
