@echo off
echo ===================================================
echo  Setting up PDF Knowledge Assistant Environment...
echo ===================================================
if not exist "venv" (
    python -m venv venv
)
call venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
echo ===================================================
echo  Starting Streamlit App...
echo ===================================================
python -m streamlit run source_code/app.py
pause
