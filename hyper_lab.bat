@echo off
rem HyperStrata lab. Double-click this file.
rem Windows entry: hands over to launcher\newlab.bat, the Python lab.
rem No extra shell and no admin rights are used.
setlocal EnableExtensions EnableDelayedExpansion
title HyperStrata lab
set "LABCODE=0"
call "%~dp0launcher\newlab.bat" %*
set "LABCODE=%ERRORLEVEL%"

rem Auto restore. The lab restores the console itself on a normal quit, but a
rem hard kill (another program stopping it) skips that path and leaves this
rem window in the alternate screen with a hidden cursor. This batch file owns
rem the console and survives that kill, so it resets it here: leave the
rem alternate screen, show the cursor, reset colour and the scroll region.
rem ESC is read from cmd itself, so no extra program is needed.
set "ESC="
for /f %%E in ('echo prompt $E ^| cmd') do set "ESC=%%E"
if not defined LAB_NO_RESTORE if defined ESC <nul set /p "=!ESC![?1049l!ESC![?25h!ESC![0m!ESC![r"
if not defined LAB_NO_RESTORE echo(

if %LABCODE% neq 0 if not defined LAB_NO_PAUSE pause
endlocal & exit /b %LABCODE%
