@echo off
rem L5-DEV cohort — one command for the overnight run.
rem Add --force to run alongside Strata (slower wall-clock, identical results).
cd /d E:\motion-lgi\probes\devcohort
python run_devcohort.py %*
