# StockWise AI — Retail Inventory & Demand Intelligence Platform

**Live Demo:** [https://stockwise-ai-retail.streamlit.app/](https://stockwise-ai-retail.streamlit.app/) *(Free Fast Mode ~2s — supports CSV & Excel `.xlsx` uploads, Shopify column mapping, and MOQ/case-pack Purchase Orders)*

An end-to-end, modular AI/ML and GenAI application that helps small retail businesses clean historical POS sales data, forecast 7-day and 30-day product demand, flag stockout and overstock risks, calculate safety-stock-backed reorder quantities, and explain recommendations in plain English using the Google Gemini API.

---

## Key Features

- **Defensive Sales Data Ingestion, Shopify Merger & SQLite Persistence (`utils/`):** Validates uploaded CSV and Excel (`.xlsx`) files, includes a **1-Click Shopify Orders + Products CSV Merger** (inheriting blank variant rows, skipping digital/untracked items, excluding cancelled orders, and filling zero-sales calendar days), audits and repairs raw POS anomalies without future data leakage, and stores clean records in SQLite via parameterized queries.
- **Leakage-Free Time-Series Feature Engineering (`utils/feature_engineering.py`):** Builds 14 strictly causal features (linear trend, cyclical `sin`/`cos` day-of-week and month encodings, lag sales `1/7/14`, and `shift(1)` rolling 7-day and 28-day statistics) with verified batch/single-step parity.
- **Honest Multi-Model Demand Forecasting (`models/`):** Benchmarks a **Naive Seasonal (`lag_7`)** baseline, **Scikit-learn Ridge Regression** (`Pipeline` with `StandardScaler`), **Random Forest Regressor**, and a custom **PyTorch `DemandMLP` neural network** (`1,025` parameters, `ReLU`, `Dropout`, `AdamW`, chronological early stopping) on the exact same 60-day chronological holdout window—selecting the lowest-MAE model per SKU rather than blindly forcing deep learning.
- **Supply Chain Inventory Intelligence (`services/inventory_engine.py`):** Computes cycle-service-level safety stock ($SS = \lceil z \cdot \sigma_d \cdot \sqrt{L} \rceil$), reorder points ($ROP = \lceil D_L + SS \rceil$), days of supply, 4-tier urgency flags (`CRITICAL`, `HIGH`, `OVERSTOCK`, `HEALTHY`), and suggested reorder quantities with explicit assumptions.
- **Grounded Gemini Business Assistant (`services/genai_assistant.py`):** Uses Google's official `google-genai` SDK directly with Pydantic structured JSON outputs (`response_schema`), prompt-injection delimiters (`<user_question>`), and a deterministic offline fallback when no API key is configured.
- **Interactive Streamlit Dashboard (`app.py`):** Four-tab Plotly interface with CSV upload, live inventory policy sliders, historical-vs-forecast charts, model backtest diagnostics, PyTorch learning curves, grounded AI Q&A, and one-click CSV reorder plan export.

---

## System Architecture

```mermaid
flowchart TD
    A["Retail POS CSV Upload / Sample Dataset"] --> B["CSV Validator & Causal Cleaner (utils/data_loader.py)"]
    B --> C["SQLite Database with Parameterized SQL (utils/database.py)"]
    C --> D["Leakage-Free Feature Engineering: 14 Features (utils/feature_engineering.py)"]
    D --> E["Scikit-learn Baselines: Naive, Ridge, Random Forest (models/baseline_forecaster.py)"]
    D --> F["PyTorch DemandMLP: 14->32->16->1 + Early Stopping (models/pytorch_forecaster.py)"]
    E --> G["60-Day Chronological Holdout Evaluation & Winner Selection (models/metrics.py)"]
    F --> G
    G --> H["Inventory Risk & Reorder Engine: Safety Stock + ROP (services/inventory_engine.py)"]
    H --> I["Grounded Google Gemini Assistant: Structured JSON (services/genai_assistant.py)"]
    H --> J["Interactive 4-Tab Streamlit + Plotly Dashboard (app.py)"]
    I --> J
```

---

## Dashboard Screenshots

### 1. Executive Inventory Overview & Reorder Plan
![Inventory Overview](docs/screenshots/01_overview.png)

### 2. Product-Level Demand Forecast (Historical Actuals vs. 30-Day Prediction)
![Product Forecast](docs/screenshots/02_forecast.png)

### 3. Honest Model Evaluation (Scikit-learn Baselines vs. PyTorch MLP)
![Model Evaluation](docs/screenshots/03_model_eval.png)

### 4. Grounded AI Inventory Advisor (Structured Recommendations & Q&A)
![AI Inventory Advisor](docs/screenshots/04_ai_advisor.png)

---

## Model Evaluation Results (Actual 60-Day Chronological Holdout)

Evaluated on `data/sample_sales.csv` (18 months: `2024-07-01` to `2025-12-31`; 6 retail SKUs; `461` training days + `60` held-out test days per SKU after 28-day rolling warm-up):

| SKU | Product | Naive (Lag-7) MAE | Ridge Regression MAE | Random Forest MAE | PyTorch MLP MAE | Empirical Winner |
|---|---|---:|---:|---:|---:|---|
| `SKU-101` | Organic Green Tea (50g) | `5.867` | **`3.614`** | `4.226` | `5.345` | Ridge Regression |
| `SKU-102` | Artisan Cold Brew Coffee | `5.833` | `4.786` | **`4.706`** | `5.113` | Random Forest |
| `SKU-103` | Sourdough Sandwich Bread | `7.667` | `5.901` | **`5.312`** | `5.736` | Random Forest |
| `SKU-104` | Stainless Steel Water Bottle | `2.450` | **`1.740`** | `2.279` | `1.901` | Ridge Regression |
| `SKU-105` | Dark Chocolate Almond Bar | `7.033` | **`5.454`** | `6.476` | `5.814` | Ridge Regression |
| `SKU-106` | Vanilla Soy Scented Candle | `4.417` | **`2.905`** | `3.066` | `3.122` | Ridge Regression |
| **Average** | **All 6 SKUs** | **`5.544`** | **`4.067`** | **`4.344`** | **`4.505`** | **Ridge (`-26.6%` vs. Naive)** |

### Key Experimental Takeaways
1. **All ML models beat the seasonal Naive (`lag_7`) benchmark** across all 6 SKUs (`-26.6%` MAE for Ridge, `-21.6%` for Random Forest, `-18.7%` for PyTorch MLP).
2. **Why Ridge Regression beat PyTorch MLP overall (`4.067` vs. `4.505`):** On ~461 daily rows per SKU, a 15-parameter L2-regularized linear model generalizes with lower variance than a 1,025-parameter neural network. PyTorch MLP still outperformed Random Forest on trending/peaking SKUs (`SKU-104` and `SKU-105`) where tree ensembles cannot extrapolate beyond training bounds.
3. **Evidence-driven selection:** StockWise AI chooses the empirically lowest-MAE model per SKU instead of blindly deploying deep learning.

---

## Project Structure

```text
StockWise-AI/
├── api/
│   ├── __init__.py
│   ├── main.py                        # FastAPI commercial REST backend (CORS, CSV, Shopify JSON/CSV)
│   └── shopify_app.py                 # Shopify OAuth, GDPR webhooks, billing, privacy/support & UI
├── app.py                             # Interactive 4-tab Streamlit + Plotly dashboard
├── data/
│   ├── .gitkeep
│   └── sample_sales.csv               # Deterministic 18-month retail dataset (3,299 raw rows)
├── docs/
│   └── screenshots/
│       ├── 01_overview.png            # Tab 1: Executive KPIs & prioritized risk table
│       ├── 02_forecast.png            # Tab 2: Historical actuals vs. 30-day forecast
│       ├── 03_model_eval.png          # Tab 3: 4-model holdout metrics & MAE comparison
│       └── 04_ai_advisor.png          # Tab 4: Grounded Gemini structured recommendations
├── models/
│   ├── __init__.py
│   ├── metrics.py                     # Shared MAE, RMSE, WAPE, zero-safe MAPE, R2
│   ├── baseline_forecaster.py         # Naive (Lag-7), Ridge Pipeline, Random Forest + 7d/30d forecasts
│   └── pytorch_forecaster.py          # PyTorch DemandMLP + early stopping + 4-model comparison
├── services/
│   ├── __init__.py
│   ├── inventory_engine.py            # Safety stock, ROP, risk tiers, reorder quantities & assumptions
│   ├── genai_assistant.py             # Grounded Google Gemini assistant (structured outputs + fallback)
│   └── shopify_client.py              # Shopify Admin API sync, HMAC helpers & Billing GraphQL client
├── utils/
│   ├── __init__.py
│   ├── data_generator.py              # Reproducible multi-SKU retail sales + POS anomaly generator
│   ├── data_loader.py                 # Defensive CSV/Excel ingestion, column mapper, cleaning audit
│   ├── database.py                    # Parameterized auto-migrating SQLite persistence layer
│   ├── feature_engineering.py         # 14 leakage-free time-series features + chronological split
│   ├── shop_store.py                  # Dual PostgreSQL/SQLite Fernet-encrypted token store
│   └── shopify_merger.py              # 1-click Shopify Orders + Products CSV merger
├── tests/
│   ├── __init__.py
│   ├── test_data_generator.py
│   ├── test_data_loader.py
│   ├── test_database.py
│   ├── test_feature_engineering.py
│   ├── test_baseline_forecaster.py
│   ├── test_pytorch_forecaster.py
│   ├── test_inventory_engine.py
│   ├── test_genai_assistant.py
│   └── test_end_to_end.py
├── requirements.txt
├── requirements-api.txt               # Lean API runtime deps (512 MB free-tier friendly)
├── render.yaml                        # 1-click Render Blueprint free web service config
├── shopify.app.toml                   # Declarative Shopify App scopes & GDPR webhook manifest
├── Dockerfile.api                     # Non-root container image for Cloud Run / Railway / Fly.io
├── .dockerignore
├── .env.example
├── .gitignore
└── README.md
```

---

## Quick Start (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. (Optional) Configure Google Gemini API key locally (never commit .env)
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY=<your_google_ai_studio_key>

# 4. Generate sample dataset and seed SQLite
python -m utils.data_generator
python -m utils.database

# 5. Run automated test suite (85 unit, integration, API & Shopify App tests)
pytest -v

# 6. Launch interactive dashboard (or FastAPI backend)
streamlit run app.py
# uvicorn api.main:app --reload   # Swagger docs at http://127.0.0.1:8000/docs
# Key API routes: GET /, GET /health, POST /api/v1/forecast/csv,
#                 POST /api/v1/shopify/merge-and-forecast,
#                 POST /api/v1/shopify/forecast-json,
#                 POST /api/v1/assistant/ask-csv
```

---

## CSV Upload Schema

Uploaded CSVs must include these **4 required columns** (case-insensitive):
- `date` (`YYYY-MM-DD`)
- `product_id` (SKU identifier)
- `units_sold` (daily unit sales)
- `current_stock` (ending inventory units on hand)

Optional enrichment columns (filled with safe defaults if omitted):
- `product_name`, `category`, `unit_price`, `lead_time_days`

---

## Limitations & Future Business Roadmap

StockWise AI is built as an educational and portfolio prototype—not an enterprise ERP system. Key assumptions and future upgrades for live commercial use include:
- **Constant lead time assumption:** Supplier shipping delays and lead-time variance are not yet modeled.
- **No external event calendar:** Upcoming promotions, local holidays, or sudden market shocks are not included in historical features.
- **Retail price vs. wholesale economics:** `unit_price` represents retail selling price; real purchasing automation requires wholesale cost, supplier MOQs, and case-pack rounding.
- **Perishability & production scaling:** Real retail deployments should track shelf-life/expiry dates and migrate from local SQLite to hosted PostgreSQL with user authentication.
