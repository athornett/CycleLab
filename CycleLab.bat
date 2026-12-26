@echo off
rem Double-click to start CycleLab
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" run.py
