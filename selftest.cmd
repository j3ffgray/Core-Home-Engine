@echo off
rem GPU self-test and benchmark for point tracking and image generation.
rem   selftest.cmd          both
rem   selftest.cmd track    TAPNext++ only
rem   selftest.cmd image    FLUX.2 klein only
rem Stop CORE first (or switch its services off) so the models have the GPU to themselves.
"%~dp0.venv\Scripts\python.exe" -m clef_server.selftest %*
pause
