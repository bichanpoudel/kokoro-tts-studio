@echo off
rem Builds "dist\Kokoro TTS Studio\Kokoro TTS Studio.exe" and makes Desktop / Start menu shortcuts to it.
rem Run it again after changing the code.
rem
rem The app is built in build\staging first, so a copy that is open keeps working while this runs;
rem the new version is copied into dist\ once the app has been closed.
setlocal
cd /d "%~dp0"
set APP=Kokoro TTS Studio

if not exist ".venv\Scripts\python.exe" (
    echo Setting up the Python environment...
    uv sync || goto :failed
)

rem Kokoro needs spaCy's small English model; it normally downloads it on first use.
.venv\Scripts\python -c "import en_core_web_sm" 2>nul || (
    echo Downloading the English language model...
    .venv\Scripts\python -m spacy download en_core_web_sm || goto :failed
)

echo Building the app. This takes a few minutes...
.venv\Scripts\pyinstaller --noconfirm --clean --windowed ^
    --name "%APP%" ^
    --distpath build\staging ^
    --workpath build\work ^
    --icon "src\tts\assets\icon.ico" ^
    --paths src ^
    --add-data "src\tts\assets;tts\assets" ^
    --add-data "src\tts\templates;tts\templates" ^
    --copy-metadata tts ^
    --collect-all kokoro ^
    --collect-all misaki ^
    --collect-all espeakng_loader ^
    --collect-all phonemizer ^
    --collect-all language_tags ^
    --collect-all segments ^
    --collect-all csvw ^
    --collect-all spacy ^
    --collect-all thinc ^
    --collect-all en_core_web_sm ^
    --collect-all whisper ^
    --collect-submodules tiktoken_ext ^
    --hidden-import tiktoken_ext.openai_public ^
    launcher.py || goto :failed

rem Voice polish runs ffmpeg; ship it inside the app so it works without a separate install.
set FFMPEG=
for /f "delims=" %%F in ('where ffmpeg 2^>nul') do if not defined FFMPEG set "FFMPEG=%%F"
if defined FFMPEG (
    copy /y "%FFMPEG%" "build\staging\%APP%\ffmpeg.exe" >nul || goto :failed
) else (
    echo Warning: ffmpeg was not found, so voice polish will need ffmpeg installed separately.
)

rem An open copy locks its files, so wait for it to be closed before replacing it.
:wait_closed
tasklist /fi "imagename eq %APP%.exe" | find /i "%APP%.exe" >nul
if not errorlevel 1 (
    echo Please close %APP% so the new version can be installed. Waiting...
    timeout /t 5 /nobreak >nul
    goto :wait_closed
)

echo Installing the new version...
robocopy "build\staging\%APP%" "dist\%APP%" /MIR /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto :failed

echo Creating shortcuts...
.venv\Scripts\python -m tts.gui --install-shortcut "dist\%APP%\%APP%.exe" || goto :failed

echo.
echo Done. Start it from the "%APP%" icon on your desktop.
exit /b 0

:failed
echo.
echo The build failed. See the messages above.
exit /b 1
