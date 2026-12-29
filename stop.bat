@echo off
title YouTube Sentiment - stop
cd /d "%~dp0"
echo.
echo   Stopping the app. Your results are kept.
echo.
docker compose stop
if errorlevel 1 pause
