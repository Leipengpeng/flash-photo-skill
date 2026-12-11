@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "PY="
if defined PHOTO_LIGHT_PYTHON call :candidate "%PHOTO_LIGHT_PYTHON%"
if not defined PY call :candidate "%~dp0.venv\Scripts\python.exe"
if not defined PY call :candidate "python"
if not defined PY call :candidate "%~dp0geometry-runtime\python.exe"
if not defined PY (
  echo Python 3.13 x64 is required. Check: where python
  echo https://www.python.org/downloads/windows/
  exit /b 2
)
"%PY%" -B -X utf8 -u "%~dp0scripts\setup_environment.py" %*
exit /b %errorlevel%
:candidate
if /i not "%~1"=="python" if not exist "%~1" exit /b 0
"%~1" -X utf8 -u -c "import sys,struct; print('Python:',sys.executable,sys.version.split()[0],str(struct.calcsize('P')*8)+' bit',flush=True); sys.exit(0 if sys.version_info[:2]==(3,13) and struct.calcsize('P')==8 else 1)" 2>nul
if not errorlevel 1 set "PY=%~1"
exit /b 0
