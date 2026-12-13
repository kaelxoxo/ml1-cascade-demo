@echo off
rem Live demo of the confidence-gated XGBoost -> TabPFN v2 cascade (M4).
rem Double-click this file. The first run sets everything up (internet needed once).
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
  echo Setting up the demo environment (first run only, about 3 GB download^) ...
  python -m venv venv || goto :fail
  venv\Scripts\python.exe -m pip install --upgrade pip
  venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126 || goto :fail
  venv\Scripts\python.exe -m pip install tabpfn==10.3.0 xgboost==3.4.1 scikit-learn==1.9.1 pandas==3.1.1 scipy==1.18.1 || goto :fail
)
echo Starting the demo. Your browser opens when the model is ready (about 1 minute).
echo Keep this window open during the demo. Close it to stop.
venv\Scripts\python.exe app.py %*
pause
exit /b
:fail
echo.
echo Setup failed. Check the internet connection and that Python 3.13 is installed, then run this file again.
pause
