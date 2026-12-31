@echo off
REM CareerMatch - installation et lancement sous Windows
cd /d %~dp0
if not exist .venv (
    echo Creation de l'environnement virtuel...
    python -m venv .venv
)
call .venv\Scripts\activate.bat
echo Installation des dependances...
pip install -r requirements.txt
if not exist artifacts\models.joblib (
    echo Entrainement des modeles sur O*NET...
    python scripts\train.py
    python scripts\evaluate.py
)
echo Ouvrez http://127.0.0.1:5000 dans votre navigateur
python backend\app.py
pause
