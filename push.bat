@echo off
echo Initializing Git...
git init

echo Adding remote...
git remote add origin git@github.com:indoreshivam2006/Indian-House-Price-Predication.git 2>nul

echo Staging files...
git add .

echo Committing...
git commit -m "Initial commit: Add House Price Prediction model, Streamlit app, and dataset"

echo Renaming branch...
git branch -M main

echo Pushing to GitHub...
git push -u origin main

echo Done!
pause
