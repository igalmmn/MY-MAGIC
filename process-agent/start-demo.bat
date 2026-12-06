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
title סוכן ניתוח תהליכי עבודה - הדגמה
if not exist data\demo.db %PY% scripts\seed_demo.py data\demo.db
set PA_DEMO=1
set PA_DB=data/demo.db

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
