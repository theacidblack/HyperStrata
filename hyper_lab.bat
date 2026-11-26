@echo off
rem HyperStrata lab. Double-click this file.
rem One window builds the engine and starts a model.
rem Before the first build, install the NVIDIA CUDA Toolkit, CMake,
rem Visual Studio C++ Build Tools and Python. The window names any that are missing.
title HyperStrata lab
setlocal
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launcher\hyper_lab.ps1"
if errorlevel 1 pause
endlocal
