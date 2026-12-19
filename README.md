# StockWise AI

AI-Powered Inventory & Demand Intelligence Platform for small retail businesses.

> **Status:** Phase 1 (Project Initialization) — built step-by-step as a modular AI/ML engineering portfolio project.

## Project Structure

- `data/` — Sample datasets and local SQLite storage (databases and user uploads are gitignored)
- `models/` — Demand forecasting models (Scikit-learn baseline and PyTorch neural network)
- `services/` — Inventory risk/reorder engine and Gemini AI business assistant
- `utils/` — CSV validation, data preprocessing, feature engineering, and database helpers
- `tests/` — Automated `pytest` test suite
- `app.py` — Streamlit dashboard entry point (added in Phase 7)

## Quick Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
