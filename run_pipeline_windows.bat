@echo off
REM ============================================================================================
REM run_pipeline_windows.bat - article 2 pipeline on a Windows PC, from the raw databases.
REM
REM   run_pipeline_windows.bat           clean run: prepare -> export -> R fits -> analysis
REM   run_pipeline_windows.bat resume    after an interruption: R fits (finished ones reused) -> analysis
REM
REM Needs Python 3 (python.org, "Add to PATH" or the py launcher) and R (CRAN) in C:\Program Files\R.
REM The raw data must sit in the same tree as on the Mac (see RUN_GUIDE.md, section Windows), or set
REM A2_WORK_ROOT to the folder that contains AKI_AORTA, MIMICIV, eICU, AMSTERDAM and SICdb.
REM ============================================================================================
setlocal
cd /d "%~dp0"

REM ---- Where R is installed: leave empty to search automatically, or write the folder of R
REM ---- (e.g. D:\Logiciels\R\R-4.5.2) or the full path of Rscript.exe between the = and the closing quote.
set "R_PATH="

set "PY="
where py >nul 2>&1 && set "PY=py -3"
if not defined PY where python >nul 2>&1 && set "PY=python"
if not defined PY (echo Python not found. Install it from https://www.python.org/downloads/ & pause & exit /b 1)

set "RSCRIPT="
if not defined R_PATH if defined A2_RSCRIPT set "R_PATH=%A2_RSCRIPT%"
if not defined R_PATH goto r_search
if exist "%R_PATH%\bin\Rscript.exe" set "RSCRIPT=%R_PATH%\bin\Rscript.exe"
if not defined RSCRIPT if exist "%R_PATH%\Rscript.exe" set "RSCRIPT=%R_PATH%\Rscript.exe"
if not defined RSCRIPT if /i "%R_PATH:~-11%"=="Rscript.exe" if exist "%R_PATH%" set "RSCRIPT=%R_PATH%"
if defined RSCRIPT goto r_found
echo Rscript.exe not found from R_PATH = "%R_PATH%"
echo Write the folder of R, e.g.  set "R_PATH=D:\Logiciels\R\R-4.5.2"
pause
exit /b 1
:r_search
for /f "delims=" %%i in ('where Rscript.exe 2^>nul') do if not defined RSCRIPT set "RSCRIPT=%%i"
for %%d in ("C:\Program Files\R" "%LOCALAPPDATA%\Programs\R" "D:\Program Files\R" "C:\R" "D:\R") do for /f "delims=" %%i in ('dir /b /ad /o-n "%%~d\R-*" 2^>nul') do if not defined RSCRIPT if exist "%%~d\%%i\bin\Rscript.exe" set "RSCRIPT=%%~d\%%i\bin\Rscript.exe"
if defined RSCRIPT goto r_found
echo R not found. Open run_pipeline_windows.bat in Notepad and, near the top, write the folder of R
echo on the line  set "R_PATH="   e.g.  set "R_PATH=D:\Logiciels\R\R-4.5.2"
pause
exit /b 1
:r_found
echo Python: %PY%
echo R:      "%RSCRIPT%"

echo.
echo === Packages ===
%PY% -m pip install --quiet pandas numpy scipy scikit-learn matplotlib openpyxl pyarrow pytest || goto fail
"%RSCRIPT%" -e "if (!requireNamespace('lcmm', quietly = TRUE)) install.packages('lcmm', repos = 'https://cloud.r-project.org')" || goto fail

if /i "%~1"=="resume" goto fits
if exist "exchange\r_out" (
  echo.
  echo exchange\r_out already exists: this would mix an older run with the new one.
  echo For a clean run, rename or delete the folder exchange, then launch again.
  echo To continue an interrupted run instead:  run_pipeline_windows.bat resume
  pause & exit /b 1
)

echo.
echo === 1. Preparation (raw databases, KDIGO 2026 categories, tests) ===
%PY% run_article2.py prepare || goto fail
echo.
echo === 2. Export ===
%PY% run_article2.py export || goto fail

:fits
echo.
echo === 3. Latent-class models (long; progress also in exchange\r_out\fit_log.txt) ===
"%RSCRIPT%" r\fit_models.R || goto fail
echo.
echo === 4. Analysis ===
%PY% run_article2.py analysis || goto fail
echo.
echo Done: results\ARTICLE2_REPORT.md
pause
exit /b 0

:fail
echo.
echo STOPPED: the step above failed. Send the messages above (or exchange\r_out\fit_log.txt).
pause
exit /b 1
