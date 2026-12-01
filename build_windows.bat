@echo off
REM ==========================================================================
REM  Builds VLC_STAR_RIS.exe on Windows.  Double-click this file.
REM  Needs Python 3.11 or 3.12 from python.org ("Add Python to PATH" ticked).
REM  Result: dist\VLC_STAR_RIS\VLC_STAR_RIS.exe  and  VLC_STAR_RIS_Windows.zip
REM ==========================================================================
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Install it from https://www.python.org/downloads/
    echo and tick "Add Python to PATH" during installation.
    pause
    exit /b 1
)

echo [1/5] Creating build environment...
if not exist build_env python -m venv build_env || goto :error
call build_env\Scripts\activate.bat

echo [2/5] Installing PyTorch (CPU) - this download is large, please wait...
python -m pip install --upgrade pip || goto :error
pip install torch --index-url https://download.pytorch.org/whl/cpu || goto :error

echo [3/5] Installing other libraries...
pip install -r requirements.txt pyinstaller || goto :error

echo [4/5] Building the app...
pyinstaller vlc_app.spec --noconfirm || goto :error

echo [5/5] Checking the app works and packaging it...
start /wait "" "dist\VLC_STAR_RIS\VLC_STAR_RIS.exe" --selftest
if errorlevel 1 (
    echo Self-test FAILED. See selftest.log in your TEMP folder.
    goto :error
)
powershell -NoProfile -Command "Compress-Archive -Force -Path dist\VLC_STAR_RIS -DestinationPath VLC_STAR_RIS_Windows.zip" || goto :error

echo.
echo Done!  App:  %cd%\dist\VLC_STAR_RIS\VLC_STAR_RIS.exe
echo        Zip:  %cd%\VLC_STAR_RIS_Windows.zip
pause
exit /b 0

:error
echo.
echo Build failed - see the messages above.
pause
exit /b 1
