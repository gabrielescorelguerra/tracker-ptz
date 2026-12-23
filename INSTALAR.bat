@echo off
setlocal
cd /d "%~dp0"
title Instalando PTZ Tracker
set "BASE=%LOCALAPPDATA%\ptz-tracker"
set "PY=%BASE%\venv\Scripts\python.exe"
echo.
echo  === PTZ Tracker: instalacao (uns 10 minutos, precisa de internet) ===
echo.

set "SYS="
py -3 --version >nul 2>&1 && set "SYS=py -3"
if not defined SYS python --version >nul 2>&1 && set "SYS=python"
if not defined SYS (
  echo  Python nao encontrado. Instale em https://www.python.org/downloads/
  echo  e marque a opcao "Add python.exe to PATH". Depois rode este arquivo de novo.
  goto fim
)
if not exist "%PY%" (
  echo  [1/4] Preparando...
  %SYS% -m venv "%BASE%\venv" || goto erro
)
"%PY%" -m pip install -q --upgrade pip

echo  [2/4] Placa de video...
call :testa
if not errorlevel 1 goto pacotes
nvidia-smi >nul 2>&1
if errorlevel 1 (
  echo        Nenhuma NVIDIA encontrada: vai usar o processador.
  goto pacotes
)
rem A versao comum do PyTorch no Windows nao usa a placa; estas usam.
for %%C in (cu132 cu130 cu128 cu126) do call :cuda %%C
call :testa
if errorlevel 1 echo        A placa nao respondeu ao PyTorch: vai usar o processador.

:pacotes
echo  [3/4] Pacotes...
"%PY%" -m pip install -r requirements.txt || goto erro

echo  [4/4] Baixando o modelo que reconhece pessoas...
"%PY%" -m ptztrack --prepare || goto erro
echo.
echo  PRONTO! Agora abra o INICIAR.bat, ou use o script do OBS (veja o README).
goto fim

:cuda
call :testa
if not errorlevel 1 exit /b 0
echo        Baixando suporte NVIDIA (%1), e grande...
"%PY%" -m pip install --upgrade --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/%1
exit /b 0

:testa
"%PY%" -c "import torch; (torch.zeros(8).cuda()+1).sum().item()" >nul 2>&1
exit /b %errorlevel%

:erro
echo.
echo  Algo falhou. Copie a mensagem acima para pedir ajuda.
:fim
echo.
pause
