@echo off
rem HyperStrata lab.  Double-click this file.
rem Nothing outside this folder is needed: python, cmake and the CUDA toolkit.
setlocal
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launcher\hyper_lab.ps1"
if errorlevel 1 pause
endlocal
