@echo off
rem L5-DEV overnight chain: stop Strata (own-brain) -> run cohort full-speed ->
rem relaunch Strata -> verify loaded -> post report via Discord REST.
rem MUST be launched detached: powershell Start-Process -FilePath 'E:\motion-lgi\probes\devcohort\devcohort_chain.bat' -WindowStyle Hidden
setlocal
set B=E:\motion-lgi\probes\devcohort
cd /d %B%
echo [%date% %time%] CHAIN-START >> chain.log
ping -n 91 127.0.0.1 >nul
python post_discord.py "L5-DEV chain FIRED: Strata unloading now (main brain offline ~5-6h). Cohort = 12 seeds x (train M1/M2b/M3 + bearer surgery battery). Helper posts each seed live via REST. Brain auto-reloads at the end." >> chain.log 2>&1
powershell -NoProfile -ExecutionPolicy Bypass -File devcohort_stop_strata.ps1 >> chain.log 2>&1
start /b "" cmd /c "nvidia-smi dmon -i 0 -s umtpc -d 30 -c 900 > dmon_devcohort.log 2>&1"
python run_devcohort.py >> chain.log 2>&1
echo [%date% %time%] COHORT-RC %errorlevel% >> chain.log
start "" /min %B%\launch_strata.bat
echo [%date% %time%] STRATA-RELUNCH-ISSUED >> chain.log
python post_discord.py < MORNING_REPORT.md >> chain.log 2>&1
python post_discord.py "cohort complete - Strata relaunch issued; verifying brain..." >> chain.log 2>&1
powershell -NoProfile -Command "for($i=0;$i -lt 30;$i++){ try{ $r=Invoke-WebRequest -Uri http://127.0.0.1:8080/v1/models -UseBasicParsing -TimeoutSec 5; if($r.Content -match 'loaded'){ Write-Output 'BRAIN-LOADED'; exit 0 } } catch {}; Start-Sleep -Seconds 10 }; Write-Output 'BRAIN-NOT-LOADED-TIMEOUT'" >> chain.log 2>&1
python post_discord.py "L5-DEV chain done (see chain.log for BRAIN-LOADED status)" >> chain.log 2>&1
echo [%date% %time%] CHAIN-END >> chain.log
