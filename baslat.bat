@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

title Bulanik Mantik ile Akilli Fan Hizi Kontrolu - Streamlit Sunucusu

echo ======================================================================
echo   Bulanik Mantik ile Sicaklik ve Neme Dayali Akilli Fan Hizi Kontrolu
echo   Huseyin Fidan (22118080002) - Alper Berke Ozcan (22118080031)
echo ======================================================================
echo.

if not exist ".venv\Scripts\streamlit.exe" (
    echo [BILGI] .venv sanal ortami bulunamadi. Ilk kurulum baslatiliyor...
    python -m venv .venv
    if errorlevel 1 (
        echo [HATA] Python bulunamadi veya sanal ortam olusturulamadi!
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [HATA] Kutuphaneler kurulurken bir hata olustu!
        pause
        exit /b 1
    )
)

echo [BILGI] Streamlit arayuzu baslatiliyor (tarayiciniz otomatik acilacak)...
echo [BILGI] Uygulamayi durdurmak icin bu pencereyi kapatabilir veya Ctrl+C yapabilirsiniz.
echo.

".venv\Scripts\streamlit.exe" run app.py

if errorlevel 1 (
    echo.
    echo [UYARI] Sunucu hata kodu ile kapandi.
    pause
)
endlocal
