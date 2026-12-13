# 📊 Business Finance GenBI – Cube Core Semantic Model

This project develops a semantic model for business finance analysis using **Cube Core** and integrates it with a **Generative Business Intelligence (GenBI)** application. The system enables users to ask financial questions in natural language and receive data-driven insights, tables, and visualisations.

The solution uses synthetic business finance data stored in a **Microsoft Fabric Lakehouse**, follows a **Galaxy Schema** data model, and integrates **Google Gemini**, **Streamlit**, and **Plotly** to support interactive financial analysis.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Synthetic Business Finance Data] --> B[Microsoft Fabric Lakehouse]
    B --> C[Medallion Architecture]
    C --> D[Gold Layer - Galaxy Schema]
    D --> E[Cube Core Semantic Layer]
    E --> F[Cube Core API]
    F --> G[Streamlit GenBI Application]
    H[User Natural Language Question] --> G
    G <--> I[Google Gemini API]
    G --> J[Financial Results]
    J --> K[Tables, Charts and AI-Generated Insights]
```

### Main Components

- **Microsoft Fabric Lakehouse:** Stores and prepares the synthetic business finance datasets using the Medallion Architecture.
- **Gold Layer – Galaxy Schema:** Organises financial data into multiple fact tables connected through shared dimensions.
- **Cube Core:** Defines standardised financial measures, dimensions, relationships, and calculation rules.
- **Google Gemini:** Converts natural-language questions into structured Cube queries and generates financial explanations based on retrieved results.
- **Streamlit and Plotly:** Provide the user interface and interactive financial visualisations.

---

## ⭐ Key Features

### 1. Financial Semantic Modelling

- Implements a Galaxy Schema to support different areas of business finance analysis.
- Defines standardised financial measures and calculation rules.
- Supports sales performance, general ledger, financial budget, and forecast analysis.
- Provides shared dimensions for consistent financial data analysis.

### 2. Executive Financial Dashboard

- Displays key financial performance indicators.
- Presents historical financial performance and 2026 forecasts.
- Compares actual financial results against budget values.
- Provides financial breakdowns by product category, region, and sales channel.

### 3. Conversational GenBI Assistant

- Converts natural-language questions into Cube Core JSON queries.
- Retrieves governed financial data through the Cube Core API.
- Includes an automatic query correction and retry mechanism when query execution fails.
- Generates financial summaries and insights using Google Gemini.
- Displays results through interactive charts and tables.
- Supports CSV downloads and suggested follow-up questions.

---

## 🗂️ Galaxy Schema Design

The semantic model follows a Galaxy Schema consisting of four physical fact tables and seven shared dimension tables.

### Fact Tables

| Fact Table | Description |
|---|---|
| `fact_sales` | Stores daily sales transactions, including revenue, discounts, direct costs, commissions, and gross profit. |
| `fact_gl_entries` | Stores general ledger entries for financial reporting, including revenue, expenses, profit, and cash flow-related information. |
| `fact_budget` | Stores monthly financial budget records based on accounts, cost centres, geography, and products. |
| `fact_holt_winters_forecast` | Stores monthly 2026 revenue and net profit forecasts with 95% confidence intervals. |

### Dimension Tables

| Dimension Table | Description |
|---|---|
| `dim_date` | Provides date-related attributes such as year, quarter, month, and fiscal year. |
| `dim_geography` | Contains geographical information such as region, country, and subsidiary entity. |
| `dim_product` | Describes product categories, service lines, and units of measurement. |
| `dim_segment` | Contains customer segment information. |
| `dim_channel` | Describes sales channels and commission rates. |
| `dim_account` | Contains Chart of Accounts information, including account codes, categories, and types. |
| `dim_cost_center` | Provides organisational information such as departments and business units. |

### Logical Actual vs. Budget Model

In addition to the physical fact tables, a logical Cube model combines general ledger and budget records into a common structure. This model supports actual-versus-budget comparisons and financial variance analysis without requiring an additional physical Gold Layer table.

### Semantic Measures

The semantic model defines financial measures and calculated indicators, including:

- Revenue and net revenue
- Gross profit and net profit
- Direct costs and operating expenses
- Marketing expenditure
- Budget amounts and financial variances
- EBITDA and operating cash flow
- Gross profit margin and net profit margin
- Marketing ROI
- Forecasted revenue and net profit

---

## 📁 Project Structure

```text
DSP/
│
├── cube-fabric-genbi/
│   ├── app.py
│   ├── cube.js
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── requirements.txt
│   │
│   └── model/
│       └── cubes/
│           ├── fact_sales.yml
│           ├── fact_gl_entries.yml
│           ├── fact_budget.yml
│           ├── gl_vs_budget.yml
│           ├── holt_winters_forecast.yml
│           └── dimensions.yml
│
└── README.md
```

---

## 🛠️ Technologies Used

| Component | Technology |
|---|---|
| Data Processing | Python, PySpark |
| Data Platform | Microsoft Fabric Lakehouse |
| Data Architecture | Medallion Architecture, Galaxy Schema |
| Semantic Layer | Cube Core |
| Containerisation | Docker Desktop |
| Generative AI | Google Gemini API |
| Application Interface | Streamlit |
| Data Visualisation | Plotly |
| Data Manipulation | Pandas |

---

## 🚀 Getting Started

### Prerequisites

Before running the application, ensure that the following are available:

- Docker Desktop
- Python 3.10 or later
- Microsoft Fabric Lakehouse with the required Gold Layer tables
- Microsoft Entra application registration for service principal authentication
- Google Gemini API key

### 1. Clone the Repository

```bash
git clone https://github.com/Kwchiam/DSP.git
cd DSP/cube-fabric-genbi
```

### 2. Configure Environment Variables

Create a `.env` file inside the `cube-fabric-genbi` directory.

Configure the Microsoft Fabric SQL Analytics Endpoint connection:

```env
# Microsoft Fabric SQL Analytics Endpoint
CUBEJS_DB_HOST=<your-fabric-sql-endpoint>
CUBEJS_DB_PORT=1433
CUBEJS_DB_NAME=<your-lakehouse-database>
CUBEJS_DB_USER=<your-entra-application-client-id>
CUBEJS_DB_PASS=<your-entra-client-secret>
CUBEJS_DB_AZURE_TENANT_ID=<your-entra-tenant-id>

# Cube Core Configuration
CUBEJS_API_SECRET=<your-cube-api-secret>
CUBEJS_DEV_MODE=true

# GenBI Application
CUBE_API_URL=http://localhost:4000/cubejs-api/v1/load
GEMINI_API_KEY=<your-gemini-api-key>
```

Replace the placeholders with your actual connection details. Keep the `.env` file private and do not upload credentials to GitHub.

### 3. Start Cube Core

Open a terminal in the `cube-fabric-genbi` directory and run:

```bash
docker compose up -d --build
```

Once the container is running, access Cube Playground:

```text
http://localhost:4000
```

Check that the semantic models compile successfully and that Cube Core can connect to the Microsoft Fabric Lakehouse.

### 4. Install Python Dependencies

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

### 5. Configure the Gemini API Key

Obtain a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

Set the `GEMINI_API_KEY` environment variable or provide the key through the application's configuration panel.

### 6. Run the GenBI Application

From the `cube-fabric-genbi` directory, run:

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

Ensure that Docker Desktop, Cube Core, and the Microsoft Fabric connection are running before submitting financial questions.

---

## 💬 Example Natural-Language Questions

The following questions demonstrate the types of financial analysis supported by the GenBI application:

**Sales Analysis**
- Show net revenue and gross margin across sales channels and regions.
- Which customer segment generates the highest sales revenue?

**Financial Performance**
- Show the operating expenses by department and cost centre in 2025.
- What are the total revenue and net profit for the selected period?
- Compare financial performance across product categories.

**Budget Analysis**
- Show actual versus budget variance by Chart of Accounts category.
- Which financial account has the largest unfavourable budget variance?

**Forecast Analysis**
- Show the monthly forecasted revenue for 2026 by product category.
- Display the forecasted net profit and its 95% confidence intervals.

---

## 🔄 GenBI Query Workflow

The application follows a semantic layer-based GenBI workflow:

1. **Natural-Language Input:** The user submits a financial question through the Streamlit interface.
2. **Query Generation:** Google Gemini interprets the question and generates a structured Cube Core JSON query.
3. **Data Retrieval:** Cube Core executes the query using the predefined semantic model and retrieves the required financial data from Microsoft Fabric.
4. **Query Correction:** If query validation or execution fails, the application attempts to repair the query and execute it again.
5. **Insight Generation:** The retrieved results are passed to Gemini to generate a financial explanation.
6. **Visualisation:** Streamlit displays the results through financial summaries, tables, and interactive Plotly charts.

---

## 📌 Project Purpose

This project is developed as part of an academic research study on developing a semantic model for business finance to support natural-language business intelligence. It explores how Cube Core can provide standardised financial definitions and support integration with a GenBI application.

The synthetic dataset is used to evaluate the functionality and suitability of the developed framework rather than to represent the actual financial performance of a real organisation.

---

## 📄 License

This project is developed for academic research and educational purposes.
