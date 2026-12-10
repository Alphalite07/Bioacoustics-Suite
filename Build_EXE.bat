@echo off
cd /d "%~dp0"
echo Installing PyInstaller (if missing) and building Windows .EXE bundles...
if exist ".venv\Scripts\python.exe" (
  uv pip install --python ".venv\Scripts\python.exe" pyinstaller
  ".venv\Scripts\python.exe" build_exe.py --mode both
) else (
  pip install pyinstaller
  python build_exe.py --mode both
)
echo.
echo Build finished! Check the dist\ folder:
echo   dist\BioacousticsSuite_Desktop\BioacousticsSuite_Desktop.exe
echo   dist\BioacousticsSuite_Server\BioacousticsSuite_Server.exe
pause
