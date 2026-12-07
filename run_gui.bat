@echo off
REM 분자 독성 예측 GUI 실행. 이 파일을 더블클릭하면 된다.
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" "app\smiles_viewer.py"
