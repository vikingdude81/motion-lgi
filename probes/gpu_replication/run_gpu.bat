@echo off
title L5 GPU Replication
cd /d "%~dp0"
python gpu_replicate.py
if errorlevel 1 echo. & echo [run_gpu.bat] orchestrator exited with error %errorlevel%
