@echo off
setlocal
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
cd /d "%ROOT%"
rem Qwen3.6 262K Vision example launcher.
rem Set the MODEL line to your model file, then double-click this file.
set "MODEL=PUT-THE-PATH-TO-THE-MODEL-GGUF-HERE"
rem Optional: set the TOKENIZER line when the automatic choice is wrong or no pack is found.
set "TOKENIZER="
rem Set the MMPROJ line to the mmproj file that belongs to the model above.
set "MMPROJ=PUT-THE-PATH-TO-THE-MMPROJ-GGUF-HERE"
if /i "%MODEL%"=="PUT-THE-PATH-TO-THE-MODEL-GGUF-HERE" (
    echo [FAIL] set the MODEL line in this file to your model file first.
    pause
    exit /b 1
)
if not exist "%MODEL%" echo [FAIL] missing model file: "%MODEL%" & pause & exit /b 1
if /i "%MMPROJ%"=="PUT-THE-PATH-TO-THE-MMPROJ-GGUF-HERE" (
    echo [FAIL] set the MMPROJ line in this file to the model's mmproj file first.
    pause
    exit /b 1
)
if not exist "%MMPROJ%" echo [FAIL] missing mmproj file: "%MMPROJ%" & pause & exit /b 1
set "VISION_EXE="
if exist "%ROOT%\engine\strata-vision.exe" set "VISION_EXE=%ROOT%\engine\strata-vision.exe"
if not defined VISION_EXE if exist "%ROOT%\build-poly\Release\strata-vision.exe" set "VISION_EXE=%ROOT%\build-poly\Release\strata-vision.exe"
if not defined VISION_EXE (
    echo [FAIL] no picture encoder found next to this folder.
    echo        Run the PolyStrata setup with pictures, or build strata-vision.
    pause
    exit /b 1
)
rem The engine: the one the setup put in place, or the one built here.
set "ENGINE="
if exist "%ROOT%\engine\strata-poly.exe" set "ENGINE=%ROOT%\engine\strata-poly.exe"
if not defined ENGINE if exist "%ROOT%\build-poly\Release\strata-poly.exe" set "ENGINE=%ROOT%\build-poly\Release\strata-poly.exe"
if not defined ENGINE if exist "%ROOT%\build\Release\strata-poly.exe" set "ENGINE=%ROOT%\build\Release\strata-poly.exe"
if not defined ENGINE (
    echo [FAIL] no strata-poly engine found next to this folder.
    echo        Run the PolyStrata setup first, or build the engine.
    pause
    exit /b 1
)
rem The tokenizer: the pack the setup made for this model.  Set TOKENIZER above to override.
if not defined TOKENIZER for %%P in ("%ROOT%\..\PolyStrata-data\packs" "%ROOT%\PolyStrata-data\packs" "%ROOT%\..\HyperStrata-data\packs" "%ROOT%\..\build\HyperStrata-data\packs" "%ROOT%\packs") do if not defined TOKENIZER if exist "%%~P\" for /d %%D in ("%%~P\qwen36-ud*") do if not defined TOKENIZER if exist "%%~D\tokenizer\vocab.json" set "TOKENIZER=%%~D\tokenizer"
if not defined TOKENIZER for %%P in ("%ROOT%\..\PolyStrata-data\packs" "%ROOT%\PolyStrata-data\packs" "%ROOT%\..\HyperStrata-data\packs" "%ROOT%\..\build\HyperStrata-data\packs" "%ROOT%\packs") do if not defined TOKENIZER if exist "%%~P\" for /d %%D in ("%%~P\qwen36*") do if not defined TOKENIZER if exist "%%~D\tokenizer\vocab.json" set "TOKENIZER=%%~D\tokenizer"
if not defined TOKENIZER for %%P in ("%ROOT%\..\PolyStrata-data\packs" "%ROOT%\PolyStrata-data\packs" "%ROOT%\..\HyperStrata-data\packs" "%ROOT%\..\build\HyperStrata-data\packs" "%ROOT%\packs") do if not defined TOKENIZER if exist "%%~P\" for /d %%D in ("%%~P\*") do if not defined TOKENIZER if exist "%%~D\tokenizer\vocab.json" set "TOKENIZER=%%~D\tokenizer"
if not defined TOKENIZER (
    echo [FAIL] no tokenizer folder found next to this folder.
    echo        Run the PolyStrata setup for this model, or set the TOKENIZER line here.
    pause
    exit /b 1
)
set "CFG=%TEMP%\strata-example-qwen36-262k-vision.json"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0settings\Write-Config.ps1" -Template "%~dp0settings\template.json" -Out "%CFG%" -Engine "%ENGINE%" -Root "%ROOT%" -Model "%MODEL%" -Tokenizer "%TOKENIZER%" -Name "Qwen3.6-35B-A3B-MTP-UD-Q4_K_M" -Title "Qwen3.6 262K Vision" -Ctx 262144 -Batch 2048 -Window 2 -Vision -VisionExe "%VISION_EXE%" -Mmproj "%MMPROJ%"
if errorlevel 1 (
    echo [FAIL] the run config was not written.
    pause
    exit /b 1
)
curl -s -m 3 -o NUL http://127.0.0.1:8080/health
if errorlevel 1 goto :start
tasklist /fi "imagename eq strata-poly.exe" 2>NUL | find /i "strata-poly.exe" >NUL
if not errorlevel 1 (
    echo [HyperStrata] a server is already running - opening the page.
    start "" http://127.0.0.1:8080/
    exit /b 0
)
echo [HyperStrata] port 8080 holds a stale server (no model loaded) - cleaning it up.
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*serve\server.py*' -or $_.Name -eq 'strata-poly.exe' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }" >NUL 2>&1
timeout /t 3 /nobreak >NUL
:start
echo [HyperStrata] starting Qwen3.6 262K Vision on 127.0.0.1:8080
echo [HyperStrata] model:     %MODEL%
echo [HyperStrata] tokenizer: %TOKENIZER%
echo [HyperStrata] close the server window to stop the server and the engine.
start "HyperStrata - Qwen3.6 262K Vision" cmd /k python -u serve\server.py --engine strata --config "%CFG%" --port 8080 --open
exit /b 0