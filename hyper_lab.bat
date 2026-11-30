@echo off
rem HyperStrata lab. Double-click this file.
rem One window builds the engine and starts a model.
rem To start the lab from any terminal later, turn on "hyperlab command" in
rem Settings; until then this file is the launcher.
rem Before the first build, install the NVIDIA CUDA Toolkit, CMake,
rem Visual Studio C++ Build Tools and Python. The window names any that are missing.
title HyperStrata lab
setlocal
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launcher\legacy\hyper_lab.ps1" %*
set "LABCODE=%errorlevel%"
rem Auto restore. The lab restores the console itself on a normal quit, but a
rem hard kill (Stop-Process, or another program stopping it) skips that path and
rem leaves this window in the alternate screen with a hidden cursor. This batch
rem file owns the console and survives that kill, so it always resets it here:
rem leave the alternate screen, show the cursor, reset colour and scroll region.
if not defined LAB_NO_RESTORE powershell -NoProfile -ExecutionPolicy Bypass -Command "$e=[char]27; try { [Console]::Write(\"$e[?1049l$e[?25h$e[0m$e[r\") } catch { }; try { [Console]::ResetColor() } catch { }; try { [Console]::Out.Flush() } catch { }" 2>nul
if %LABCODE% neq 0 pause
endlocal
