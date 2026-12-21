@echo off
rem Instala el Co-piloto Juridico en Windows: entorno de Python, dependencias y modelo de lenguaje.
rem Uso: doble clic sobre este archivo, o en una terminal desde la carpeta del proyecto: windows\instalar.bat
setlocal
cd /d "%~dp0.."
set PYTHONUTF8=1
echo === Co-piloto Juridico: instalacion en Windows ===
echo.

call :buscar_python
if not defined PY goto sin_python
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 goto sin_python
echo Python encontrado: %PY%

if exist ".venv\Scripts\python.exe" goto dependencias
echo Creando el entorno de Python en la carpeta .venv ...
%PY% -m venv .venv
if errorlevel 1 goto error

:dependencias
echo Instalando las dependencias. La primera vez tarda varios minutos ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto error
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto error
".venv\Scripts\python.exe" -m pip install -e .
if errorlevel 1 goto error

set "OLLAMA="
where ollama >nul 2>&1
if not errorlevel 1 set "OLLAMA=ollama"
if not defined OLLAMA if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" set "OLLAMA=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if not defined OLLAMA goto sin_ollama
echo Descargando el modelo de lenguaje llama3.1:8b, 4.9 GB ...
"%OLLAMA%" pull llama3.1:8b
if errorlevel 1 goto error

echo.
echo Instalacion terminada. Para abrir la app: doble clic en windows\iniciar.bat
pause
exit /b 0

:buscar_python
py -3.12 --version >nul 2>&1
if not errorlevel 1 (set "PY=py -3.12" & exit /b)
py -3 --version >nul 2>&1
if not errorlevel 1 (set "PY=py -3" & exit /b)
python --version >nul 2>&1
if not errorlevel 1 (set "PY=python" & exit /b)
exit /b

:sin_python
echo.
echo No se encontro Python 3.10 o posterior.
echo Instala Python 3.12 desde https://www.python.org/downloads/windows/
echo y marca la casilla "Add python.exe to PATH". Despues vuelve a ejecutar este archivo.
pause
exit /b 1

:sin_ollama
echo.
echo Las dependencias de Python quedaron instaladas, pero falta Ollama, que ejecuta el modelo de lenguaje.
echo Instalalo desde https://ollama.com/download/windows
echo o en una terminal con: winget install Ollama.Ollama
echo Despues vuelve a ejecutar este archivo para descargar el modelo.
pause
exit /b 2

:error
echo.
echo La instalacion se detuvo: revisa el mensaje de arriba.
echo Si dice que no puede conectarse con Ollama, abre Ollama desde el menu Inicio y vuelve a ejecutar este archivo.
pause
exit /b 1
