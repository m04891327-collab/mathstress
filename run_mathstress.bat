@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONPATH=src
set PYTHONUTF8=1
python -m mathstress.cli web
pause
