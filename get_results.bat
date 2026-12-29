@echo off
title YouTube Sentiment - results
cd /d "%~dp0"
echo.
echo   Saving the numbers for the report to results.json ...
docker compose exec -T dashboard python export_results.py > results.json
if errorlevel 1 goto failed
echo   Done.
echo.
pause
exit /b 0
:failed
echo   That did not work. Run start.bat first, then try again.
echo.
pause
exit /b 1
