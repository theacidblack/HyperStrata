@echo off
rem HyperStrata installer for Windows.
rem
rem Builds the engine with CMake, makes the Python venv for the server, and prints the
rem command that starts the lab. Run it from any folder; it works in its own tree.
rem No absolute paths and no secrets are written anywhere.
rem
rem Env:
rem   STRATA_CUDA_ARCH   the card's compute capability without the dot (default: nvidia-smi)
rem   STRATA_JOBS        parallel build jobs (default: 6)
rem   STRATA_REBUILD=1   rebuild even when build\hyper.exe already exists
rem   PYTHON             the interpreter for the venv (default: python)
rem
rem Linux: use install.sh.
title HyperStrata installer
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo HyperStrata installer
echo tree: %CD%

rem ---- the card -----------------------------------------------------------
where nvidia-smi >nul 2>nul
if errorlevel 1 (
  echo install: nvidia-smi not found: install the NVIDIA driver first
  exit /b 1
)
set "GPU="
for /f "usebackq delims=" %%g in (`nvidia-smi --query-gpu=name --format=csv,noheader 2^>nul`) do if not defined GPU set "GPU=%%g"
if not defined GPU (
  echo install: nvidia-smi reports no card: this engine needs an NVIDIA GPU
  exit /b 1
)
echo card: %GPU%

set "ARCH=%STRATA_CUDA_ARCH%"
if not defined ARCH (
  set "CAP="
  for /f "usebackq delims=" %%c in (`nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2^>nul`) do if not defined CAP set "CAP=%%c"
  if defined CAP set "ARCH=!CAP:.=!"
)
rem An older driver does not report compute_cap: map the card's series.
rem The long names come first where one contains another: A100 before A10, L40 before L4.
if not defined ARCH if not "%GPU:RTX 50=%"=="%GPU%" set "ARCH=120"
if not defined ARCH if not "%GPU:RTX 40=%"=="%GPU%" set "ARCH=89"
if not defined ARCH if not "%GPU:L40=%"=="%GPU%" set "ARCH=89"
if not defined ARCH if not "%GPU:L4=%"=="%GPU%" set "ARCH=89"
if not defined ARCH if not "%GPU:A100=%"=="%GPU%" set "ARCH=80"
if not defined ARCH if not "%GPU:A30=%"=="%GPU%" set "ARCH=80"
if not defined ARCH if not "%GPU:RTX 30=%"=="%GPU%" set "ARCH=86"
if not defined ARCH if not "%GPU:A4000=%"=="%GPU%" set "ARCH=86"
if not defined ARCH if not "%GPU:A5000=%"=="%GPU%" set "ARCH=86"
if not defined ARCH if not "%GPU:A6000=%"=="%GPU%" set "ARCH=86"
if not defined ARCH if not "%GPU:A40=%"=="%GPU%" set "ARCH=86"
if not defined ARCH if not "%GPU:A10=%"=="%GPU%" set "ARCH=86"
if not defined ARCH if not "%GPU:A16=%"=="%GPU%" set "ARCH=86"
if not defined ARCH if not "%GPU:GTX 16=%"=="%GPU%" set "ARCH=75"
if not defined ARCH if not "%GPU:RTX 20=%"=="%GPU%" set "ARCH=75"
if not defined ARCH if not "%GPU:T4=%"=="%GPU%" set "ARCH=75"
if not defined ARCH if not "%GPU:GTX 10=%"=="%GPU%" set "ARCH=61"
if not defined ARCH (
  echo install: cannot read the card's compute capability: set STRATA_CUDA_ARCH to 61, 75, 80, 86, 89 or 120
  exit /b 1
)
echo cuda arch: %ARCH%

rem ---- the engine ---------------------------------------------------------
set "ENGINE=build\hyper.exe"
if exist "%ENGINE%" if not "%STRATA_REBUILD%"=="1" (
  echo engine: using %ENGINE% ^(STRATA_REBUILD=1 rebuilds it^)
  goto have_engine
)

where cmake >nul 2>nul
if errorlevel 1 (
  echo install: cmake not found: install CMake 3.24 or newer
  exit /b 1
)
where nvcc >nul 2>nul
if errorlevel 1 (
  echo install: nvcc not found: install the CUDA toolkit, then open a new terminal
  exit /b 1
)
if not defined STRATA_JOBS set "STRATA_JOBS=6"
set "ARCH_FLAG=-DCMAKE_CUDA_ARCHITECTURES=%ARCH%"
set "SM60_FLAG="
if "%ARCH%"=="61" (
  rem a Pascal card needs the experimental switch and a CUDA 12.x toolkit
  set "SM60_FLAG=-DSTRATA_EXPERIMENTAL_SM60=ON"
  echo arch 61 is an experimental build: it needs a CUDA 12.x toolkit
)

rem the two shell variables the CUDA compiler must not see
set "CL="
echo configure: cmake -S . -B build-hyper %ARCH_FLAG% %SM60_FLAG%
cmake -S . -B build-hyper -G "Visual Studio 17 2022" -A x64 ^
      -DCMAKE_BUILD_TYPE=Release ^
      -DSTRATA_ENABLE_CUDA=ON ^
      -DGGML_NATIVE=ON ^
      %ARCH_FLAG% ^
      %SM60_FLAG%
if errorlevel 1 (
  echo install: configure failed: see docs\BUILD.md section 9
  exit /b 1
)
cmake --build build-hyper --config Release --target hyper --parallel %STRATA_JOBS%
if errorlevel 1 (
  echo install: build failed: see docs\BUILD.md section 9
  exit /b 1
)
if not exist build mkdir build
copy /Y build-hyper\Release\hyper.exe "%ENGINE%" >nul
if errorlevel 1 (
  echo install: could not copy build-hyper\Release\hyper.exe
  exit /b 1
)

:have_engine
"%ENGINE%" --version
if errorlevel 1 (
  echo install: the engine did not start: see docs\BUILD.md section 9
  exit /b 1
)

rem ---- the server ---------------------------------------------------------
if not defined PYTHON set "PYTHON=python"
where %PYTHON% >nul 2>nul
if errorlevel 1 (
  echo install: python not found: install Python 3.11 or newer
  exit /b 1
)
%PYTHON% -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)"
if errorlevel 1 (
  echo install: %PYTHON% is older than 3.11: install Python 3.11 or newer
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo venv: creating .venv
  %PYTHON% -m venv .venv
  if errorlevel 1 (
    echo install: could not create .venv
    exit /b 1
  )
)
".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade pip >nul
".venv\Scripts\python.exe" -m pip install --no-cache-dir -r requirements.txt
if errorlevel 1 (
  echo install: could not install requirements.txt
  exit /b 1
)

rem ---- what to do next ----------------------------------------------------
echo.
echo engine: %CD%\build\hyper.exe
echo server: %CD%\.venv
echo.
echo Start the lab:
echo   hyper_lab.bat
echo.
echo Or start the server directly:
echo   .venv\Scripts\python.exe -m serve.server --engine strata --config ^<run.json^> --port 8080
endlocal
