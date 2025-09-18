@echo off
REM Copy nemotron_setup.bat to the current user's desktop
set "USERPROFILE=%USERPROFILE%"
copy "%~dp0nemotron_setup.bat" "%USERPROFILE%\Desktop\nemotron_setup.bat"
pause