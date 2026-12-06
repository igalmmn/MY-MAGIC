@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=python
python --version >nul 2>nul
if errorlevel 1 set PY=py
%PY% --version >nul 2>nul
if errorlevel 1 goto nopython
echo בודק שהספריות מותקנות...
%PY% -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 goto noinstall
title סוכן ניתוח תהליכי עבודה
set PA_DEMO=0
if defined ANTHROPIC_API_KEY goto run
if not exist .env copy .env.example .env >nul
findstr /r /c:"^ANTHROPIC_API_KEY=..*" .env >nul
if not errorlevel 1 goto run
echo.
echo חסר מפתח API של Claude.
echo נפתח עכשיו קובץ ההגדרות בפנקס הרשימות.
echo הדביקו את המפתח מיד אחרי ANTHROPIC_API_KEY= בלי רווחים, שמרו וסגרו,
echo ואז הפעילו שוב את start.bat
echo.
notepad .env
pause
goto :eof

:run

echo.
echo ============================================================
echo   הסוכן פועל. הדפדפן ייפתח לבד בכתובת http://localhost:8000
echo   החלון הזה צריך להישאר פתוח. כדי לעצור את הסוכן - סגרו אותו.
echo ============================================================
echo.
%PY% run.py --open
pause
goto :eof

:nopython
echo לא נמצא Python במחשב.
echo מתקינים מ- https://www.python.org/downloads ומסמנים בהתקנה: Add python.exe to PATH
pause
goto :eof

:noinstall
echo התקנת הספריות נכשלה. בדקו את החיבור לאינטרנט ונסו שוב.
pause
goto :eof
