@echo off
setlocal
title YouTube Sentiment - start
cd /d "%~dp0"

echo.
echo   YouTube comment sentiment
echo   -------------------------
echo.

rem ---- 1. Docker
where docker >nul 2>&1
if errorlevel 1 goto no_docker
docker info >nul 2>&1
if not errorlevel 1 goto docker_ready
echo   Starting Docker Desktop, this can take a minute or two...
if exist "%ProgramFiles%\Docker\Docker\Docker Desktop.exe" start "" "%ProgramFiles%\Docker\Docker\Docker Desktop.exe"
set TRIES=0
:wait_docker
set /a TRIES+=1
if %TRIES% gtr 80 goto docker_slow
ping -n 4 127.0.0.1 >nul
docker info >nul 2>&1
if errorlevel 1 goto wait_docker
:docker_ready
echo   [1/3] Docker is running.

rem ---- 2. settings: ask for the API key once
if not exist ".env" copy ".env.example" ".env" >nul
findstr /r /c:"^YOUTUBE_API_KEY=[A-Za-z0-9]" ".env" >nul
if not errorlevel 1 goto have_key
echo.
echo   Paste your YouTube API key and press Enter.
echo   No key yet? Just press Enter to try it with made-up demo comments.
echo.
set "YT_KEY="
set /p "YT_KEY=  API key: "
if not defined YT_KEY goto have_key
powershell -NoProfile -ExecutionPolicy Bypass -Command "$k = $env:YT_KEY.Trim(); (Get-Content '.env') -replace '^YOUTUBE_API_KEY=.*', ('YOUTUBE_API_KEY=' + $k) | Set-Content '.env' -Encoding ascii"
if errorlevel 1 goto key_failed
:have_key

rem ---- 3. start everything (the first time it also has to be built)
if exist ".built-v2" goto start_app
echo   [2/3] Preparing the app. The very first time this takes 10-20 minutes.
docker compose build
if errorlevel 1 goto build_failed
echo done> ".built-v2"
:start_app
echo   [2/3] Starting the app...
rem  Kafka only passes comments along, so it starts fresh every time. This avoids damaged files after a
rem  power cut. Results are safe: they are in MongoDB, and anything not analysed yet is collected again.
docker compose rm -s -f kafka-init kafka spark collector dashboard >nul 2>&1
docker compose up -d
if errorlevel 1 goto start_failed

set TRIES=0
:wait_page
curl -s -f -o nul http://localhost:8501/_stcore/health
if not errorlevel 1 goto open_page
set /a TRIES+=1
if %TRIES% gtr 60 goto open_page
ping -n 3 127.0.0.1 >nul
goto wait_page
:open_page
echo   [3/3] Opening the dashboard: http://localhost:8501
start "" http://localhost:8501
echo.
echo   Search for a video on the page and click Analyse.
echo   When you are finished, double-click stop.bat.
echo.
ping -n 9 127.0.0.1 >nul
exit /b 0

:no_docker
echo   Docker Desktop is not installed. Get it from https://www.docker.com/products/docker-desktop
goto failed
:docker_slow
echo   Docker Desktop did not start. Open it yourself, wait until it says it is running, and try again.
goto failed
:key_failed
echo   The key could not be saved. Open the .env file in Notepad and paste it after YOUTUBE_API_KEY=
goto failed
:build_failed
echo.
echo   Preparing the app failed. This is nearly always the internet connection: run start.bat again.
goto failed
:start_failed
echo.
echo   The app could not start. If it says "port is already allocated", another project is using the
echo   same port: open Docker Desktop, click Containers, stop the other one, and run start.bat again.
docker compose ps -a > error_log.txt 2>&1
docker compose logs --no-color --tail 80 kafka kafka-init >> error_log.txt 2>&1
echo   Details were saved to error_log.txt in this folder.
goto failed
:failed
echo.
pause
exit /b 1
