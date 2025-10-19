@echo off
echo Preparing to package BatteryCapacityPredictionTool...

REM 
if not exist "datasets\NASA" mkdir datasets\NASA
if not exist "target\picture" mkdir target\picture

echo Please ensure that all .mat data files have been placed in the datasets\NASA catalogue
pause

echo Start packing...
pyinstaller --clean battery_prediction.spec

echo.
if %errorlevel% equ 0 (
    echo Packaging was successful! The executable is located in the dist\BatteryCapacityPredictionTool directory.
    echo Make sure you copy the dataset files to the dist\BatteryCapacityPredictionTool\datasets\NASA directory!
) else (
    echo Error during packing, please check the log
)

pause