# StockWise AI — Shopify App Store Submission Kit

> Copy-paste listing pack, privacy disclosures, reviewer walkthrough, and 3-step launch checklist.
> Zero exaggerated claims: every feature listed below is implemented, tested (`85` automated tests), and live on `https://stockwise-ai-api.onrender.com`.

---

## 1. Listing Overview

- **App Name:** `StockWise AI`
- **Tagline (Subtitle, ≤ 62 chars):**
  ```text
  Demand forecasting, stockout alerts & Supplier PO exports
  ```
- **App URL:** `https://stockwise-ai-api.onrender.com/shopify/app`
- **Privacy Policy URL:** `https://stockwise-ai-api.onrender.com/shopify/privacy`
- **Support URL:** `https://stockwise-ai-api.onrender.com/shopify/support`
- **Primary Category:** `Orders and shipping` → `Inventory management` (or `Store management` → `Inventory optimization`)
- **Search Keywords:** `demand forecasting`, `inventory forecasting`, `stockout alerts`, `reorder point`, `purchase orders`

---

## 2. Three Key Benefits (Short Bullets)

1. **Prevent costly stockouts & dead stock:** See 7-day and 30-day SKU demand forecasts paired with safety stock, reorder points, and days of supply.
2. **Honest, evidence-based ML:** Benchmarks multiple models (Naive Lag-7, Ridge Regression, Random Forest) on a chronological holdout window and selects the lowest-MAE model per SKU.
3. **1-click Supplier Purchase Orders & AI Q&A:** Search/filter SKU risk tiers, ask grounded inventory questions in plain English, and download ready-to-send Supplier PO CSVs.

---

## 3. Full App Store Description

```text
Stop guessing what to reorder—and stop tying up cash in slow-moving stock.

StockWise AI connects to your Shopify catalog and historical order quantities (read-only) to generate clear 7-day and 30-day demand forecasts, stockout risk alerts, and ready-to-send Supplier Purchase Orders.

WHAT STOCKWISE AI DOES
- Honest Demand Forecasting: Evaluates classical machine learning models (Ridge Regression & Random Forest against a seasonal Naive benchmark) on your store's chronological holdout window and displays each SKU's actual historical error (MAE) alongside every forecast.
- Automatic Stock Risk Tiers: Flags SKUs as CRITICAL, HIGH, HEALTHY, or OVERSTOCK using lead time, demand volatility, and service-level safety stock.
- Actionable Supplier PO Export: Search and filter by SKU or risk tier, then download a clean Supplier Purchase Order CSV rounded for MOQ and case packs.
- Grounded AI Inventory Advisor: Ask questions like "Which SKUs risk stockout first?" and receive structured summaries grounded strictly in your current store numbers—never invented figures.
- Demo Preview for New Stores: Stores with fewer than 60 days of daily order history automatically see a built-in Shopify sample dataset so you can explore the full workflow immediately.

PRIVACY-FIRST BY DESIGN
- Read-only access to products, inventory levels, and order timestamps/SKU quantities.
- Zero customer personal data (PII) stored—no names, emails, addresses, or payment details.
- Encrypted token storage (Fernet) with automatic expiring offline token rotation.
- Immediate token deletion on app uninstall and full support for Shopify compliance webhooks.

Note: Forecasts are statistical estimates based on historical demand and are not guaranteed.
```

---

## 4. Pricing Tiers (Shopify Billing API)

| Plan | Price | Trial | What's Included |
|---|---:|---|---|
| **Free** | `$0 / month` | Free forever | Up to **15 tracked SKUs**, 7d & 30d forecasts, risk table, search/filter, Supplier PO CSV export, AI Inventory Advisor |
| **Pro** | **`$19 / month`** | **14-day free trial** | Unlimited SKUs, automated Shopify Billing, priority updates, and ongoing forecast sync *(Test mode controlled by `SHOPIFY_BILLING_TEST_MODE`)* |

---

## 5. Privacy & Data Use Questionnaire (App Store Review Answers)

- **Scopes requested:** `read_products`, `read_orders`, `read_inventory` (strictly read-only).
- **Protected customer data stored?** **No.** Orders are queried solely for `createdAt`, `cancelledAt`, and `lineItems { sku quantity }` via Shopify GraphQL Admin API (`2026-10`). Zero customer names, emails, phones, addresses, or payment data are fetched or stored.
- **Token security:** Uses Shopify **expiring offline access tokens** (`expiring=1`) with automatic `refresh_token` rotation. Tokens are encrypted at rest with Fernet (`SHOPIFY_TOKEN_ENCRYPTION_KEY`) when configured.
- **Mandatory webhooks implemented (HMAC-SHA256 verified):**
  - `app/uninstalled` → `https://stockwise-ai-api.onrender.com/shopify/webhooks/app-uninstalled`
  - `customers/data_request` → `https://stockwise-ai-api.onrender.com/shopify/webhooks/customers-data-request`
  - `customers/redact` → `https://stockwise-ai-api.onrender.com/shopify/webhooks/customers-redact`
  - `shop/redact` → `https://stockwise-ai-api.onrender.com/shopify/webhooks/shop-redact`
- **Embedded security header:** `Content-Security-Policy: frame-ancestors https://{shop} https://admin.shopify.com;`

---

## 6. Reviewer Testing Instructions (Paste Into Shopify Review Form)

```text
1. Install StockWise AI on any development store via:
   https://stockwise-ai-api.onrender.com/shopify/install?shop=<your-dev-store>.myshopify.com
   (Note: The hosted Render free instance may take ~30–60 seconds to wake on the very first request if idle.)
2. Authorize read-only scopes (read_products, read_orders, read_inventory).
3. You will land on the StockWise AI merchant dashboard:
   - If the store has 60+ days of tracked SKU orders, live forecasts display automatically.
   - If the test store has fewer than 60 days of history, the app automatically displays a labeled "Demo Preview (New Store)" banner with built-in sample Shopify data so every feature can be tested immediately.
4. Test the SKU search box and Risk Tier dropdown filter.
5. Click a quick-question chip inside "AI Inventory Advisor" to verify grounded structured answers.
6. Click "Download Supplier PO CSV" to download stockwise_purchase_orders.csv.
7. Click "Upgrade to Pro ($19/mo · 14-day free trial)" to test the Shopify Billing approval screen (test charge enabled in development).
```

---

## 7. Visual Assets Ready to Upload

Exact Shopify App Store dimensions verified (`PNG`):

- **App Icon (`1200 × 1200`):** `docs/shopify/app_icon_1200x1200.png`
- **Gallery Screenshots (`1600 × 900`, 16:9):**
  1. `docs/shopify/screenshots/01_shopify_merchant_dashboard.png` — Live `v3.4.0` embedded dashboard + SKU search/filter + AI Inventory Advisor Q&A
  2. `docs/shopify/screenshots/02_historical_vs_30d_forecast.png` — Historical actuals vs. 30-day demand predictions
  3. `docs/shopify/screenshots/03_model_evaluation_and_ai.png` — 4-model chronological holdout benchmark (`Naive`, `Ridge`, `Random Forest`, `PyTorch MLP`)

---

## 8. Final 3-Step Launch Checklist (₹0 Upfront)

1. **Unlock Public Distribution (1 min):** Complete Shopify's `user_verification` check on **Dev Dashboard → StockWise AI → Distribution → Public**, then test clicking **Upgrade to Pro** once to confirm Shopify's `$0` test-charge approval screen opens.
2. **Attach Free Persistent PostgreSQL (2 mins):** Create a free PostgreSQL database on [Neon](https://neon.tech) or Render Free Postgres, then paste `DATABASE_URL` into Render (`stockwise-ai-api → Environment`). Check `/health` → `"shop_storage": "postgresql"`. *(`SHOPIFY_TOKEN_ENCRYPTION_KEY` is already synced & active on Render!)*
3. **Register Compliance Webhooks & Submit (5 mins):**
   - Run locally once (`npx` is already installed — no global install required):
     ```powershell
     npx -y @shopify/cli@latest app config link
     npx -y @shopify/cli@latest app deploy
     ```
     This registers `shopify.app.toml` scopes + all 4 mandatory compliance webhooks (`2026-10`).
   - Switch `SHOPIFY_BILLING_TEST_MODE=false` in Render **only after** approval (or right before going live to real paying merchants).
   - Upload the icon & 3 screenshots from Section 7, paste Sections 1–6 above into **Shopify App Store Submission**, and click **Submit for Review**.
