@echo off
setlocal
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0geometry-runtime\python.exe"
if defined PHOTO_LIGHT_PYTHON set "PY=%PHOTO_LIGHT_PYTHON%"
if not exist "%PY%" (
  echo Run setup.cmd first. See README.md.
  exit /b 2
)
"%PY%" -B -X utf8 -u "%~dp0scripts\studio.py" %*
exit /b %errorlevel%
