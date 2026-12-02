@echo off
start "service" cmd /k "%~dp0run-service.bat"
call "%~dp0run-web.bat"
