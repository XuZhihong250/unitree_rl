@echo off
setlocal
if not defined H1_PYTHON set "H1_PYTHON=D:\Anaconda\envs\env_isaaclab\python.exe"
if not defined ISAAC_PATH set "ISAAC_PATH=%~dp0..\IsaacLab\_isaac_sim"
if not exist "%H1_PYTHON%" (
    echo Set H1_PYTHON to the Isaac Lab Python 3.11 executable.
    exit /b 1
)
if not exist "%ISAAC_PATH%\kit" (
    echo Set ISAAC_PATH to the Isaac Sim installation.
    exit /b 1
)
set "CARB_APP_PATH=%ISAAC_PATH%\kit"
set "EXP_PATH=%ISAAC_PATH%\apps"
set "PYTHONPATH=%~dp0;%~dp0.deps;%ISAAC_PATH%\site;%PYTHONPATH%"
"%H1_PYTHON%" -u "%~dp0main.py" %*
exit /b %errorlevel%
