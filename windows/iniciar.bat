@echo off
rem Abre el Co-piloto Juridico en el navegador. Antes hay que ejecutar una vez windows\instalar.bat.
setlocal
cd /d "%~dp0.."
set PYTHONUTF8=1
if exist ".venv\Scripts\python.exe" goto abrir
echo Primero ejecuta windows\instalar.bat
pause
exit /b 1

:abrir
echo Abriendo el Co-piloto Juridico en http://localhost:8501
echo La primera vez prepara la base de sentencias y tarda unos minutos.
echo Para cerrar la app, cierra esta ventana.
start "" /min powershell -NoProfile -Command "Start-Sleep -Seconds 6; Start-Process 'http://localhost:8501'"
".venv\Scripts\python.exe" -m streamlit run app\Copiloto.py
pause
