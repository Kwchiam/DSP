# 📊 Enterprise Telecom GenBI Financial Intelligence Assistant

A governed **Generative Business Intelligence (GenBI)** application that enables natural-language financial analysis and 2026 forecasting in **Ringgit Malaysia (MYR / RM)**. Built on a **Microsoft Fabric Lakehouse**, governed by a **Cube Core** Kimball Star Schema semantic layer, and powered by **Google Gemini** (`gemini-3.5-flash-lite`) with an interactive **Streamlit** + **Plotly** interface.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A[Microsoft Fabric Lakehouse<br/>Gold Star Schema Tables] -->|SQL Analytics Endpoint| B[Cube Core Semantic Layer<br/>Docker • Multi-Cube Star Schema]
    B <-->|REST API /cubejs-api/v1/load| C[Streamlit GenBI App<br/>app.py]
    C <-->|Text-to-Cube JSON &<br/>Self-Repair Loop| D[Google Gemini API<br/>gemini-3.5-flash-lite]
    C --> E[Tab 1: Executive Dashboard<br/>RM KPIs & Plotly Charts]
    C --> F[Tab 2: Conversational GenBI<br/>Charts, Tables & Narratives]
```

### Why a Semantic Layer (Option A: Multi-Cube Star Schema)?
Rather than querying a pre-flattened view or allowing an LLM to write raw SQL directly against warehouse tables, **Cube Core** enforces:
- **Proper Fact Granularity:** Separates historical transactional actuals (`fact_finance`) from monthly category-level predictions (`holt_winters_forecast`) without mismatched `NULL`-padded unions.
- **Dynamic Join Resolution:** Resolves `many_to_one` joins across conformed dimensions (`dim_date`, `dim_geography`, `dim_product`, `dim_segment`) with primary-key fan-out protection.
- **Governed Business Logic:** Centralizes non-additive ratios (`net_profit_margin_pct`, `gross_margin_pct`, `marketing_roi_pct`, unit economics) and pre-defined segments (`high_margin_records`, `profitable_records`).
- **Double-Count Prevention:** Automatically safeguards `holt_winters_forecast` queries against aggregating `'All Categories'` summary rows alongside individual product categories.

---

## ✨ Key Features

- **Executive Summary Dashboard (Tab 1):**
  - Live Ringgit Malaysia (`RM`) KPI cards: Historical Net Revenue (2021–2025), 2026 Forecasted Revenue, Net Profit Margin (%), and Marketing ROI (%).
  - Interactive Plotly monthly Actual vs. 2026 Forecast trajectory chart and Revenue vs. Net Profit by Product Category breakdown.
  - Global sidebar filters by **Region** and **Product Category** with 5-minute query caching (`@st.cache_data`).
- **Conversational GenBI Assistant (Tab 2):**
  - **Text-to-Cube Translation:** Converts natural-language business questions and recent conversation context into validated Cube Core JSON payloads and Plotly chart specifications.
  - **Automatic Self-Repair Loop:** Intercepts Cube Core validation/execution errors and automatically invokes `repair_cube_query()` to correct syntax and retry execution.
  - **Executive Insights & Exploration:** Generates MYR-formatted executive summaries, downloadable CSV tables, transparent Cube JSON payload inspection, and 3 clickable follow-up prompts per turn.

---

## 🗂️ Semantic Data Model

| Cube | Source Table (`Finance_Lakehouse`) | Grain & Role | Key Measures / Attributes |
| :--- | :--- | :--- | :--- |
| **`fact_finance`** | `dbo.fact_finance` | Fact — 7,200 historical transactions (2021–2025) | `total_revenue`, `total_net_profit`, `total_operating_cash_flow`, `gross_margin_pct`, `net_profit_margin_pct`, `marketing_roi_pct`, `average_selling_price`, `profit_per_unit`, `transaction_count` |
| **`holt_winters_forecast`** | `dbo.gold_holt_winters_forecast` | Fact — 2026 monthly forecasts by product category | `total_forecast_revenue`, `total_revenue_lower_95`, `total_revenue_upper_95`, `total_forecast_net_profit`, `forecast_profit_margin_pct` |
| **`dim_date`** | `dbo.dim_date` | Conformed Calendar Dimension | `order_date`, `year`, `quarter` (`Q1`–`Q4`), `month`, `month_name`, `year_month`, `is_forecast_year` |
| **`dim_geography`** | `dbo.dim_geography` | Geography Dimension | `region` (`APAC`, `EMEA`, `North America`), `country` |
| **`dim_product`** | `dbo.dim_product` | Product Dimension | `product_category`, `product_name` |
| **`dim_segment`** | `dbo.dim_segment` | Customer Dimension | `customer_segment` |

---

## 📁 Project Structure

```text
.
├── app.py                              # Streamlit GenBI dashboard & conversational app
├── docker-compose.yml                  # Cube Core container configuration
├── model/
│   └── cubes/
│       ├── fact_finance.yml            # Historical P&L & Cash Flow fact cube
│       ├── holt_winters_forecast.yml   # 2026 Holt-Winters forecast cube (95% CI)
│       └── dimensions.yml              # Conformed Star Schema dimensions
├── requirements.txt                    # Python dependencies
├── .env.example                        # Environment variable template (do not commit .env)
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (for Cube Core)
- Python 3.10+
- A **Microsoft Fabric Lakehouse** SQL Analytics Endpoint connection
- A **Google Gemini API Key** ([Google AI Studio](https://aistudio.google.com/app/apikey))

### 1. Clone the Repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Configure Environment Variables
Create a `.env` file in the project root (never commit this file to GitHub):

```env
# Cube Core & Microsoft Fabric Lakehouse Connection
CUBEJS_DB_TYPE=mssql
CUBEJS_DB_HOST=<your-fabric-sql-analytics-endpoint>.datawarehouse.fabric.microsoft.com
CUBEJS_DB_NAME=Finance_Lakehouse
CUBEJS_DB_USER=<your-username>
CUBEJS_DB_PASS=<your-password>
CUBEJS_DB_SSL=true
CUBEJS_DEV_MODE=true
CUBEJS_API_SECRET=<your-local-secret>

# Streamlit / GenBI Settings
CUBE_API_URL=http://localhost:4000/cubejs-api/v1/load
GEMINI_API_KEY=<your-gemini-api-key>
```

### 3. Start the Cube Core Semantic Layer
```bash
docker compose up -d --force-recreate
```
Verify that all 6 cubes compile cleanly by opening **Cube Playground** at `http://localhost:4000`.

### 4. Install Python Dependencies
```bash
pip install -r requirements.txt
```
*(Or install directly: `pip install streamlit pandas plotly requests google-genai`)*

### 5. Launch the Streamlit Application
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser. If `GEMINI_API_KEY` is not set as an environment variable, paste it into the sidebar configuration panel.

---

## 💬 Example GenBI Prompts

- *"Show monthly historical revenue and net profit trend."*
- *"Show total revenue and net profit margin % by product category."*
- *"Which region has the highest marketing ROI %?"*
- *"Compare monthly operating cash flow vs. net profit in 2024."*
- *"Show 2026 forecasted revenue and 95% confidence bounds by product category."*
- *"Which customer segments generate the highest revenue for high-margin records?"*

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Cloud Data Platform** | Microsoft Fabric Lakehouse (Gold Layer) |
| **Semantic Layer** | Cube Core (Docker, YAML Data Modeling) |
| **Generative AI** | Google Gemini API (`google-genai`, `gemini-3.5-flash-lite`) |
| **Web & Visualization** | Streamlit, Plotly Express, Pandas |

---

## 📄 License

This project was developed for academic research and thesis evaluation. Feel free to adapt or extend it with attribution.
