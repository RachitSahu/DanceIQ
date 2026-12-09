@echo off
cd /d "%~dp0"
if not exist .venv py -3.11 -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name danceiq --display-name "Python (DanceIQ)"
streamlit run app.py
pause
