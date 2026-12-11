@echo off
cd /d "%~dp0"
echo Installing PyInstaller (if missing) and building Windows .EXE bundles...
if exist ".venv\Scripts\python.exe" (
  uv pip install --python ".venv\Scripts\python.exe" pyinstaller
  if errorlevel 1 goto failed
  ".venv\Scripts\python.exe" -m bioacoustics.cli.main build-exe --mode both %*
  if errorlevel 1 goto failed
) else (
  pip install pyinstaller
  if errorlevel 1 goto failed
  python -m bioacoustics.cli.main build-exe --mode both %*
  if errorlevel 1 goto failed
)
echo.
echo Build finished! Check the dist\ folder:
echo   dist\BioacousticsSuite_Desktop\BioacousticsSuite_Desktop.exe
echo   dist\BioacousticsSuite_Server\BioacousticsSuite_Server.exe
pause
exit /b 0

:failed
set "EXIT_CODE=%ERRORLEVEL%"
echo.
echo Build failed with exit code %EXIT_CODE%.
pause
exit /b %EXIT_CODE%
