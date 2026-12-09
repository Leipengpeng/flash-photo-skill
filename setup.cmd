@echo off
setlocal
if "%~1"=="" goto usage
if /i "%~1"=="--onnx" goto environment
if not exist "%~1" goto usage
:environment
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
  python -m venv "%~dp0.venv"
  if errorlevel 1 exit /b 1
)
"%PY%" -m pip install --disable-pip-version-check -r "%~dp0scripts\requirements-studio.txt"
if errorlevel 1 exit /b 1
if /i "%~1"=="--onnx" exit /b 0
"%PY%" -m pip install --disable-pip-version-check --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0
if errorlevel 1 exit /b 1
"%PY%" -m pip install --disable-pip-version-check -r "%~dp0scripts\requirements-models.txt"
if errorlevel 1 exit /b 1
"%PY%" -X utf8 "%~dp0scripts\prepare_models.py" "%~f1"
exit /b %errorlevel%
:usage
echo Read the two research licenses in README.md.
echo Usage: setup.cmd "C:\path\to\exp001_cvpr2024\dsine.pt"
echo Existing local ONNX models: setup.cmd --onnx
exit /b 2
