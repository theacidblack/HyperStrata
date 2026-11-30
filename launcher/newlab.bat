@echo off
setlocal
set "HERE=%~dp0newlab"
set "VENV=%LOCALAPPDATA%\HyperStrata\venv"
set "PY="
if not defined PY (
  where py >nul 2>&1
  if not errorlevel 1 (
    py -3.11 -c "import sys;raise SystemExit(sys.version_info<(3,11))" >nul 2>&1
    if not errorlevel 1 set "PY=py -3.11"
  )
)
if not defined PY (
  python -c "import sys;raise SystemExit(sys.version_info<(3,11))" >nul 2>&1
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  echo Python 3.11 or newer is required.
  exit /b 1
)
if not exist "%VENV%\Scripts\python.exe" (
  %PY% -m venv "%VENV%" || exit /b 1
  "%VENV%\Scripts\python.exe" -m pip install -q -r "%HERE%\requirements.txt" || exit /b 1
)
pushd "%HERE%"
"%VENV%\Scripts\python.exe" -m strata_lab %*
popd
endlocal
