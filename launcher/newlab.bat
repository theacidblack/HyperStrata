@echo off
rem HyperStrata lab - Windows entry. No PowerShell, no admin rights.
rem Creates a venv inside the extracted folder on first run, then starts the Textual app.
setlocal EnableExtensions
chcp 65001 >nul 2>&1
set "PYTHONUTF8=1"
set "HERE=%~dp0newlab"

rem The venv lives beside dev, inside the package: <lab home>\venv. LAB_HOME wins.
rem Nothing important stays on the system drive, and deleting the package deletes the venv.
set "LABHOME=%~dp0..\..\hyper-lab"
if defined LAB_HOME set "LABHOME=%LAB_HOME%"
for %%I in ("%LABHOME%") do set "LABHOME=%%~fI"
set "VENV=%LABHOME%\venv"
set "FALLBACK=%LOCALAPPDATA%\HyperStrata\venv"
set "PY="

py -3 -c "import sys; raise SystemExit(sys.version_info < (3, 11))" >nul 2>&1
if not errorlevel 1 set "PY=py -3"

if not defined PY (
  python -c "import sys; raise SystemExit(sys.version_info < (3, 11))" >nul 2>&1
  if not errorlevel 1 set "PY=python"
)

if not defined PY (
  echo hyper lab: Python 3.11 or newer is required.
  echo hyper lab: install it from https://www.python.org/downloads/windows/
  echo hyper lab: tick "Add python.exe to PATH" in the installer.
  if not defined LAB_NO_PAUSE pause
  exit /b 1
)

if not exist "%VENV%\Scripts\python.exe" (
  %PY% -m venv "%VENV%" 2>nul
  if not exist "%VENV%\Scripts\python.exe" (
    rem A read-only package folder: fall back to the profile, and say so once.
    set "VENV=%FALLBACK%"
    echo hyper lab: the package folder is read-only, so the Python environment goes to "%VENV%".
    if not exist "%VENV%\Scripts\python.exe" (
      %PY% -m venv "%VENV%"
      if errorlevel 1 (
        echo hyper lab: could not create the Python environment at "%VENV%".
        if not defined LAB_NO_PAUSE pause
        exit /b 1
      )
    )
  )
)

rem v2 adds the server requirements: the lab runs serve/server.py with this venv.
set "MARKER=%VENV%\.hyperstrata-lab-v2"

if not exist "%MARKER%" (
  "%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r "%~dp0..\requirements.txt"
  if errorlevel 1 (
    echo hyper lab: could not install the server packages into "%VENV%".
    echo hyper lab: check the network, then run:
    echo   "%VENV%\Scripts\python.exe" -m pip install -r "%~dp0..\requirements.txt"
    if not defined LAB_NO_PAUSE pause
    exit /b 1
  )
  "%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r "%HERE%\requirements.txt"
  if errorlevel 1 (
    echo hyper lab: could not install the UI packages into "%VENV%".
    echo hyper lab: check the network, then run:
    echo   "%VENV%\Scripts\python.exe" -m pip install -r "%HERE%\requirements.txt"
    if not defined LAB_NO_PAUSE pause
    exit /b 1
  )
  type nul > "%MARKER%"
)

pushd "%HERE%"
"%VENV%\Scripts\python.exe" -m hyperlab %*
set "LABCODE=%ERRORLEVEL%"
popd
endlocal & exit /b %LABCODE%
