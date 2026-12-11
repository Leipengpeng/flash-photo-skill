@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "PY="
if defined PHOTO_LIGHT_PYTHON call :candidate "%PHOTO_LIGHT_PYTHON%"
if not defined PY call :candidate "%~dp0.venv\Scripts\python.exe"
if not defined PY call :candidate "%~dp0geometry-runtime\python.exe"
if not defined PY call :candidate "python"
if not defined PY (
  echo No usable environment. See docs\agent-setup.md.
  echo Run setup.cmd --onnx with both models, or setup.cmd "path\to\dsine.pt".
  echo Existing environment: set PHOTO_LIGHT_PYTHON=C:\path\to\python.exe
  exit /b 2
)
"%PY%" -B -X utf8 -u "%~dp0scripts\studio.py" %*
exit /b %errorlevel%
:candidate
if /i not "%~1"=="python" if not exist "%~1" exit /b 0
"%~1" -B -X utf8 -u "%~dp0scripts\runtime_check.py" --dependencies
if not errorlevel 1 set "PY=%~1"
exit /b 0
