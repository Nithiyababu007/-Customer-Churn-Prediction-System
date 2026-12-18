@echo off
cd /d "%~dp0"
if not exist .venv (
  py -3.11 -m venv .venv
)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.download_dataset
python -m src.train
python -m src.explain
python inference_test.py
streamlit run app.py
pause
