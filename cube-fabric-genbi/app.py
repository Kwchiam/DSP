import os
import json
import time
import requests
import pandas as pd
import plotly.express as px
import streamlit as st
from google import genai
from google.genai import types

# =============================================================================
# 1. PAGE CONFIGURATION & GALAXY SCHEMA DEFINITION
# =============================================================================
st.set_page_config(
    page_title="GenBI Financial Intelligence Assistance",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUBE_API_URL = os.getenv("CUBE_API_URL", "http://localhost:4000/cubejs-api/v1/load")

# Corporate Teal & Slate Palette for Plotly Charts
STUDIO_PALETTE = ["#0F766E", "#1D4ED8", "#0284C7", "#D97706", "#475569", "#0D9488"]

# Legacy forecast member aliases -> unified financial_forecast cube
FORECAST_MEMBER_ALIASES = {
    "holt_winters_forecast.product_category": "dim_product.product_category",
    "financial_forecast.product_category": "dim_product.product_category",
    "holt_winters_forecast.total_forecast_revenue": "financial_forecast.forecast_revenue",
    "holt_winters_forecast.total_revenue_lower_95": "financial_forecast.revenue_lower_95",
    "holt_winters_forecast.total_revenue_upper_95": "financial_forecast.revenue_upper_95",
    "holt_winters_forecast.total_forecast_net_profit": "financial_forecast.forecast_net_profit",
    "holt_winters_forecast.total_net_profit_lower_95": "financial_forecast.net_profit_lower_95",
    "holt_winters_forecast.total_net_profit_upper_95": "financial_forecast.net_profit_upper_95",
    "holt_winters_forecast.forecast_profit_margin_pct": "financial_forecast.forecast_profit_margin_pct",
    "holt_winters_forecast.avg_holdout_mape_pct": "financial_forecast.holdout_2025_mape_pct",
    "holt_winters_forecast.forecast_month": "financial_forecast.forecast_month",
    "holt_winters_forecast.forecast_month.month": "financial_forecast.forecast_month.month",
    "holt_winters_forecast.year": "financial_forecast.year",
    "holt_winters_forecast.quarter": "financial_forecast.quarter",
    "holt_winters_forecast.month": "financial_forecast.month",
    "holt_winters_forecast.year_month": "financial_forecast.year_month",
    "holt_winters_forecast.model_name": "financial_forecast.model_name",
    "holt_winters_forecast.forecast_id": "financial_forecast.forecast_id",
}

CUBE_SCHEMA = """
ENTERPRISE GALAXY SCHEMA (11 Tables / 5 Fact & Bridge Cubes + 7 Dimensions, Currency: Ringgit Malaysia / MYR)

=============================================================================
CUBE 1: fact_sales (Daily Commercial Orders 2021-2025 — Sales, Channels, Segments, Unit Economics)
=============================================================================
Measures:
- fact_sales.order_count
- fact_sales.total_units_sold
- fact_sales.total_gross_revenue
- fact_sales.total_discount
- fact_sales.total_net_revenue
- fact_sales.total_direct_cost
- fact_sales.total_gross_profit
- fact_sales.total_channel_commission
- fact_sales.gross_margin_pct
- fact_sales.discount_rate_pct
- fact_sales.average_selling_price
- fact_sales.profit_per_unit

Segments:
- fact_sales.high_margin_orders
- fact_sales.direct_enterprise_orders

Allowed Joins for fact_sales:
- dim_date (order_date [time], year, fiscal_year, quarter, month, month_name, year_month)
- dim_geography (region, country, subsidiary_entity)
- dim_product (product_category, service_line, unit_of_measure)
- dim_segment (customer_segment: 'Enterprise', 'Government', 'SME', 'Consumer')
- dim_channel (sales_channel: 'Direct Enterprise', 'Partner & Reseller', 'Digital Self-Serve', 'Government Tender', commission_rate)

=============================================================================
CUBE 2: fact_gl_entries (General Ledger P&L, Chart of Accounts, Cost Centers, EBITDA, HQ Overhead, Cash Flow 2021-2025)
=============================================================================
Measures:
- fact_gl_entries.entry_count
- fact_gl_entries.total_debit
- fact_gl_entries.total_credit
- fact_gl_entries.total_gl_amount
- fact_gl_entries.total_revenue (Net GL Revenue: 4100 + 4200 - 4900)
- fact_gl_entries.total_cogs (5100 + 5200)
- fact_gl_entries.total_opex (6100 + 6200 + 6300 + 6400)
- fact_gl_entries.total_marketing_spend (Account 6200)
- fact_gl_entries.total_hq_overhead (Account 6400 — Unallocated Group Corporate overhead)
- fact_gl_entries.total_depreciation (Account 7100)
- fact_gl_entries.total_working_capital_adj (Account 8100)
- fact_gl_entries.total_gross_profit
- fact_gl_entries.ebitda
- fact_gl_entries.total_net_profit
- fact_gl_entries.operating_cash_flow
- fact_gl_entries.gross_margin_pct
- fact_gl_entries.ebitda_margin_pct
- fact_gl_entries.net_profit_margin_pct
- fact_gl_entries.marketing_roi_pct

Cube Dimensions:
- fact_gl_entries.allocation_status ('Product-Allocated' or 'Unallocated HQ Overhead')

Segments:
- fact_gl_entries.income_statement_entries
- fact_gl_entries.unallocated_hq_entries

Allowed Joins for fact_gl_entries:
- dim_date (order_date [time], year, fiscal_year, quarter, month, month_name, year_month, is_month_end)
- dim_account (account_code, account_name, account_category, account_type, statement_type, pnl_sign)
- dim_cost_center (cost_center_code, department, business_unit, cost_center_type)
- dim_geography (region, country, subsidiary_entity)
- dim_product (product_category, service_line, unit_of_measure) [NOTE: NULL for Unallocated HQ Overhead]

=============================================================================
CUBE 3: fact_budget (Monthly Financial Plan 2021-2025 by CoA & Cost Center)
=============================================================================
Measures:
- fact_budget.budget_line_count
- fact_budget.total_budget_amount
- fact_budget.total_signed_budget
- fact_budget.budget_revenue
- fact_budget.budget_cogs
- fact_budget.budget_opex
- fact_budget.budget_marketing_spend
- fact_budget.budget_hq_overhead

Cube Dimensions:
- fact_budget.allocation_status

Allowed Joins for fact_budget:
- dim_date, dim_account, dim_cost_center, dim_geography, dim_product

=============================================================================
CUBE 4: gl_vs_budget (Cross-Fact Monthly Actual GL vs. Budget Variance 2021-2025)
=============================================================================
Measures:
- gl_vs_budget.total_actual_amount (unsigned actual amount)
- gl_vs_budget.total_budget_amount (unsigned budget amount)
- gl_vs_budget.raw_amount_variance (actual - budget)
- gl_vs_budget.raw_variance_pct (% deviation from budget)
- gl_vs_budget.total_actual_signed_pnl
- gl_vs_budget.total_budget_signed_pnl
- gl_vs_budget.pnl_variance (positive = favorable, negative = unfavorable)
- gl_vs_budget.actual_revenue
- gl_vs_budget.budget_revenue
- gl_vs_budget.revenue_variance

Cube Dimensions:
- gl_vs_budget.allocation_status

Allowed Joins for gl_vs_budget:
- dim_date, dim_account, dim_cost_center, dim_geography, dim_product

=============================================================================
CUBE 5: financial_forecast (2026 Monthly Predictions & 95% Confidence Intervals — Holt-Winters & LSTM)
=============================================================================
Measures:
- financial_forecast.forecast_revenue (sum)
- financial_forecast.revenue_lower_95 (sum)
- financial_forecast.revenue_upper_95 (sum)
- financial_forecast.forecast_net_profit (sum; product-level net profit before unallocated HQ overhead)
- financial_forecast.net_profit_lower_95 (sum)
- financial_forecast.net_profit_upper_95 (sum)
- financial_forecast.forecast_profit_margin_pct (number)
- financial_forecast.holdout_2025_mape_pct (avg; 2025 holdout Revenue MAPE %)

Time & Cube Dimensions:
- financial_forecast.forecast_month [time]
- financial_forecast.year (2026)
- financial_forecast.quarter
- financial_forecast.month
- financial_forecast.year_month
- financial_forecast.model_name (exact allowed values: 'Holt-Winters', 'LSTM')

Allowed Joins for financial_forecast:
- dim_date
- dim_product (product_category, service_line, unit_of_measure)
[NOTE: 120 rows = 5 product categories x 12 months of 2026 x 2 models ('Holt-Winters' and 'LSTM'). Atomic product rows only—no 'All Categories' rows exist. Do NOT join to dim_geography, dim_segment, dim_channel, dim_account, or dim_cost_center.]

=============================================================================
DIMENSION REFERENCE VALUES
=============================================================================
- dim_geography.region: 'APAC', 'EMEA', 'North America'
- dim_geography.country: 'Malaysia', 'Singapore', 'United Kingdom', 'Germany', 'United States', 'Canada'
- dim_product.product_category: 'Cloud Services', 'Cybersecurity', 'Connectivity & Broadband', 'Data Centre', 'Managed IT & Analytics'
- financial_forecast.model_name: 'Holt-Winters', 'LSTM'
- dim_account.account_code:
  '4100' (Subscription & Recurring Revenue), '4200' (Usage & Project Revenue), '4900' (Sales Discounts & Rebates),
  '5100' (Cloud & Network Direct Costs), '5200' (Data Centre Power & Cooling),
  '6100' (Staff Salaries & Benefits), '6200' (Digital & Campaign Marketing), '6300' (IT Infrastructure & Licensing),
  '6400' (Corporate Legal & Admin), '7100' (Depreciation & Amortization), '8100' (Working Capital Adjustments)
- dim_account.account_category: 'Operating Revenue', 'Contra-Revenue', 'Cost of Goods Sold', 'Operating Expense', 'Overhead', 'Non-Cash Expense', 'Cash Flow Bridge'
- dim_account.account_type: 'Revenue', 'COGS', 'OpEx', 'Non-Operating', 'Cash Flow'
- dim_cost_center.cost_center_code: 'CC-101' (Cloud Engineering), 'CC-102' (Cyber Defence Ops), 'CC-103' (Managed Analytics), 'CC-201' (Network Operations), 'CC-202' (Data Centre Facilities), 'CC-301' (Growth Marketing), 'CC-401' (Group Finance & Legal)

=============================================================================
CRITICAL GALAXY SCHEMA ROUTING RULES
=============================================================================
1. NEVER mix measures from two different fact cubes in a single query (e.g., never mix fact_sales + fact_gl_entries, or fact_gl_entries + fact_budget, or fact_gl_entries + financial_forecast).
2. For ANY Actual vs. Budget or Variance question, ALWAYS use cube `gl_vs_budget`.
3. For Sales Channels, Customer Segments, Units Sold, Discounts, Commissions, or ASP, ALWAYS use cube `fact_sales`.
4. For P&L, Chart of Accounts, Cost Centers, Departments, EBITDA, OpEx, Marketing ROI, HQ Overhead, or Cash Flow, ALWAYS use cube `fact_gl_entries`.
5. For 2026 Forecasts, ALWAYS use cube `financial_forecast` (NEVER `holt_winters_forecast`) and group by `dim_product.product_category` (NOT `financial_forecast.product_category`).
6. Filter values in Cube.js MUST always be strings inside arrays (e.g., "values": ["2023"], NOT [2023]).
7. CRITICAL ANTI-DOUBLE-COUNTING RULE FOR `financial_forecast`:
   - `financial_forecast` contains BOTH 'Holt-Winters' and 'LSTM' rows in the same table.
   - NEVER aggregate `financial_forecast` measures without EITHER filtering on `financial_forecast.model_name` OR including `financial_forecast.model_name` in `dimensions` (leaving both out sums Holt-Winters + LSTM together and doubles 2026 totals to ~RM 112.50M).
   - If the user asks to compare models or methods (e.g., Holt-Winters vs. LSTM), include `financial_forecast.model_name` in `dimensions` and omit any `model_name` filter.
"""

STARTER_PROMPTS = [
    "Show actual vs. budget variance by Chart of Accounts category in Q3 2023",
    "Compare net revenue and gross margin % across sales channels and regions",
    "Break down 2025 operating expenses by department and cost center",
    "Compare 2026 monthly forecasted revenue between Holt-Winters and LSTM for Cloud Services",
]


# =============================================================================
# 2. EXECUTIVE STUDIO UI STYLING (CSS, HERO BANNER & KPI CARDS)
# =============================================================================
def inject_studio_css():
    st.markdown(
        """
        <style>
        /* Main App Canvas */
        .stApp {
            background-color: #F4F7F9;
            color: #0F172A;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        /* Top Header Bar */
        header[data-testid="stHeader"] {
            background-color: rgba(244, 247, 249, 0.85);
            backdrop-filter: blur(8px);
        }

        /* Main Container Spacing */
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 3rem;
            max-width: 1440px;
        }

        /* Crisp White Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem;
        }
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] p {
            color: #1E293B !important;
        }

        /* Force Light Styling on Sidebar Inputs & Dropdowns (Overrides Dark Theme) */
        section[data-testid="stSidebar"] div[data-baseweb="input"] > div,
        section[data-testid="stSidebar"] div[data-baseweb="base-input"],
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
            background-color: #F8FAFC !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 9px !important;
            color: #0F172A !important;
        }
        section[data-testid="stSidebar"] div[data-baseweb="input"] > div:focus-within,
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div:focus-within {
            border-color: #0F766E !important;
            box-shadow: 0 0 0 1px #0F766E !important;
            background-color: #FFFFFF !important;
        }
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] div[data-baseweb="select"] span,
        section[data-testid="stSidebar"] div[data-baseweb="select"] div {
            color: #0F172A !important;
            -webkit-text-fill-color: #0F172A !important;
        }
        section[data-testid="stSidebar"] input::placeholder {
            color: #64748B !important;
            -webkit-text-fill-color: #64748B !important;
        }
        section[data-testid="stSidebar"] div[data-baseweb="input"] button {
            background-color: transparent !important;
            color: #475569 !important;
        }
        section[data-testid="stSidebar"] svg {
            fill: #475569 !important;
            color: #475569 !important;
        }
        section[data-testid="stSidebar"] span[data-baseweb="tag"] {
            background-color: #CCFBF1 !important;
            color: #0F5E63 !important;
            border-radius: 6px !important;
        }
        section[data-testid="stSidebar"] span[data-baseweb="tag"] span {
            color: #0F5E63 !important;
            -webkit-text-fill-color: #0F5E63 !important;
        }

        /* Light-Mode Dropdown Popover Menus */
        div[data-baseweb="popover"] > div,
        ul[data-baseweb="menu"] {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1px solid #E2E8F0 !important;
        }
        ul[data-baseweb="menu"] li {
            color: #0F172A !important;
        }
        ul[data-baseweb="menu"] li:hover {
            background-color: #F0FDFA !important;
            color: #0F766E !important;
        }

        /* Sidebar Brand Block */
        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 12px;
            padding-bottom: 1rem;
            margin-bottom: 1rem;
            border-bottom: 1px solid #F1F5F9;
        }
        .sidebar-brand-icon {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: linear-gradient(135deg, #0D4F56 0%, #0F766E 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #FFFFFF;
            font-weight: 700;
            font-size: 16px;
            flex-shrink: 0;
        }
        .sidebar-brand-title {
            font-size: 14px;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.25;
        }
        .sidebar-brand-sub {
            font-size: 10px;
            font-weight: 600;
            letter-spacing: 0.08em;
            color: #64748B;
            text-transform: uppercase;
            margin-top: 2px;
        }
        .sidebar-section-label {
            font-size: 10.5px;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: #64748B;
            text-transform: uppercase;
            margin: 1.1rem 0 0.5rem 0;
        }

        /* Executive Petrol-Teal Hero Banner */
        .studio-hero {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, #0B3948 0%, #0F5E63 58%, #157A7B 100%);
            border-radius: 16px;
            padding: 28px 34px;
            margin-bottom: 1.35rem;
            color: #FFFFFF;
            box-shadow: 0 8px 24px rgba(11, 57, 72, 0.12);
        }
        .studio-hero::after {
            content: "";
            position: absolute;
            right: -40px;
            top: -55px;
            width: 260px;
            height: 260px;
            border-radius: 50%;
            border: 34px solid rgba(255, 255, 255, 0.06);
            pointer-events: none;
        }
        .studio-hero-kicker {
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #99F6E4;
            margin-bottom: 6px;
        }
        .studio-hero-title {
            font-size: 26px;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF;
            margin: 0 0 8px 0;
            line-height: 1.2;
        }
        .studio-hero-desc {
            font-size: 14px;
            color: rgba(255, 255, 255, 0.86);
            max-width: 720px;
            margin: 0 0 16px 0;
            line-height: 1.5;
        }
        .studio-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }
        .studio-pill {
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.18);
            color: #F0FDFA;
            font-size: 11.5px;
            font-weight: 500;
            padding: 4px 12px;
            border-radius: 999px;
        }

        /* Soft Ice-Blue Notice Bar */
        .studio-callout {
            background-color: #E7F2F6;
            border: 1px solid #CFE4EC;
            border-radius: 10px;
            padding: 11px 16px;
            font-size: 13px;
            color: #1E4E5F;
            margin: 0.75rem 0 1.25rem 0;
        }

        /* Custom High-Contrast KPI Cards */
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 18px 20px;
            min-height: 126px;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
            display: flex;
            flex-direction: column;
            justify-content: flex-start;
        }
        .kpi-card-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }
        .kpi-card-label {
            font-size: 13px;
            font-weight: 600;
            color: #334155;
        }
        .kpi-help {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 17px;
            height: 17px;
            border-radius: 50%;
            border: 1px solid #CBD5E1;
            color: #475569;
            font-size: 11px;
            font-weight: 700;
            cursor: help;
            flex-shrink: 0;
        }
        .kpi-card-value {
            font-size: 28px;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.02em;
            margin: 8px 0 8px 0;
            line-height: 1.15;
        }
        .kpi-badge {
            display: inline-flex;
            align-items: center;
            width: fit-content;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 12.5px;
            font-weight: 600;
            line-height: 1.3;
        }
        .kpi-badge-positive {
            background-color: #DCFCE7;
            color: #166534;
        }
        .kpi-badge-negative {
            background-color: #FEE2E2;
            color: #991B1B;
        }
        .kpi-badge-teal {
            background-color: #CCFBF1;
            color: #0F5E63;
            border: 1px solid #99F6E4;
        }
        .kpi-badge-amber {
            background-color: #FEF3C7;
            color: #92400E;
            border: 1px solid #FDE68A;
        }

        /* White Card Wrappers for Charts & Expanders */
        div[data-testid="stPlotlyChart"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 12px 14px;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
        }
        div[data-testid="stExpander"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.02);
        }
        div[data-testid="stExpander"] summary {
            color: #0F172A !important;
            font-weight: 600;
        }

        /* Navigation Tabs */
        button[data-baseweb="tab"] {
            font-size: 14px;
            font-weight: 600;
            color: #475569;
            padding-top: 10px;
            padding-bottom: 10px;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #0F766E !important;
        }
        div[data-baseweb="tab-highlight"] {
            background-color: #0F766E !important;
        }

        /* Starter Prompt Pills */
        button[kind="pills"] {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            color: #1E293B !important;
            border-radius: 999px !important;
            font-size: 12.5px !important;
        }
        button[kind="pills"]:hover {
            border-color: #0F766E !important;
            color: #0F766E !important;
        }
        button[kind="pillsActive"] {
            background-color: #0F766E !important;
            border-color: #0F766E !important;
            color: #FFFFFF !important;
            border-radius: 999px !important;
            font-size: 12.5px !important;
        }

        /* Buttons */
        .stButton > button, .stDownloadButton > button {
            background-color: #FFFFFF;
            color: #0F172A;
            border: 1px solid #CBD5E1;
            border-radius: 9px;
            font-weight: 600;
            font-size: 13px;
            transition: all 0.15s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: #0F766E;
            color: #0F766E;
            background-color: #F0FDFA;
        }

        /* Chat Message Cards */
        div[data-testid="stChatMessage"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 16px 20px;
            margin-bottom: 12px;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
            color: #0F172A;
        }

        /* Make st.warning / st.error / st.info text readable over light backgrounds */
        div[data-testid="stAlert"] p,
        div[data-testid="stAlert"] div,
        div[data-testid="stAlert"] span {
            color: #0F172A !important;
            -webkit-text-fill-color: #0F172A !important;
        }

        /* Light-mode styling for st.status pipeline progress container */
        div[data-testid="stStatusWidget"],
        div[data-testid="stStatusWidget"] > div {
            background-color: #FFFFFF !important;
            border-color: #E2E8F0 !important;
            color: #0F172A !important;
        }

        /* Light-mode styling for st.chat_input & all nested BaseWeb wrappers */
        div[data-testid="stChatInput"] {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 12px !important;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04) !important;
        }
        div[data-testid="stChatInput"]:focus-within {
            border-color: #0F766E !important;
            box-shadow: 0 0 0 1px #0F766E !important;
        }
        div[data-testid="stChatInput"] div,
        div[data-testid="stChatInput"] div[data-baseweb="textarea"],
        div[data-testid="stChatInput"] div[data-baseweb="base-input"] {
            background-color: transparent !important;
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
        }
        div[data-testid="stChatInput"] textarea {
            background-color: transparent !important;
            color: #0F172A !important;
            -webkit-text-fill-color: #0F172A !important;
            caret-color: #0F172A !important;
        }
        div[data-testid="stChatInput"] textarea::placeholder {
            color: #64748B !important;
            -webkit-text-fill-color: #64748B !important;
        }
        div[data-testid="stChatInput"] button {
            background-color: transparent !important;
            color: #0F766E !important;
        }
        div[data-testid="stChatInput"] button svg {
            fill: #0F766E !important;
            color: #0F766E !important;
        }

        /* Keep widget labels (e.g. Quick Analysis Prompts) dark on light canvas */
        div[data-testid="stWidgetLabel"] p {
            color: #334155 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero_header():
    st.markdown(
        """
        <div class="studio-hero">
            <div class="studio-hero-kicker">Semantic Business Intelligence Workspace</div>
            <h1 class="studio-hero-title">GenBI Financial Intelligence Assistance</h1>
            <p class="studio-hero-desc">
                Query governed financial measures, actual-vs-budget variances, and 2026 Holt-Winters &amp; LSTM forecasts
                through natural language backed by Cube Core and Microsoft Fabric OneLake.
            </p>
            <div class="studio-pill-row">
                <span class="studio-pill">11-Table Galaxy Schema</span>
                <span class="studio-pill">Cube Core Semantic Governance</span>
                <span class="studio-pill">Holt-Winters &amp; LSTM Forecasting</span>
                <span class="studio-pill">Microsoft Fabric + Gemini RAG</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    badge_text: str | None = None,
    badge_style: str = "teal",
    tooltip: str | None = None,
):
    """Renders a high-contrast KPI card immune to Streamlit dark-mode delta overrides."""
    tooltip_html = (
        f'<span class="kpi-help" title="{tooltip.replace(chr(34), "&quot;")}">?</span>'
        if tooltip
        else ""
    )
    badge_html = (
        f'<div class="kpi-badge kpi-badge-{badge_style}">{badge_text}</div>'
        if badge_text
        else ""
    )
    card_html = (
        '<div class="kpi-card">'
        f'<div class="kpi-card-header"><span class="kpi-card-label">{label}</span>{tooltip_html}</div>'
        f'<div class="kpi-card-value">{value}</div>'
        f"{badge_html}"
        "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


# =============================================================================
# 3. SESSION STATE & SECRETS INITIALIZATION
# =============================================================================
def get_default_api_key() -> str:
    """Safely checks environment variables and Streamlit secrets without crashing locally."""
    env_key = os.getenv("GEMINI_API_KEY", "")
    if env_key:
        return env_key
    try:
        return st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        return ""


if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# =============================================================================
# 4. CUBE CORE DATA & VISUALIZATION HELPERS
# =============================================================================
TEXT_SUFFIXES = (
    ".month", "order_date", "forecast_month", "fiscal_year", "year_month",
    "quarter", "month_name", "region", "country", "subsidiary_entity",
    "product_category", "service_line", "unit_of_measure", "customer_segment",
    "sales_channel", "account_code", "account_name", "account_category",
    "account_type", "statement_type", "cost_center_code", "department",
    "business_unit", "cost_center_type", "allocation_status", "model_name",
    "sale_id", "gl_entry_id", "budget_id", "forecast_id",
)

CURRENCY_KEYWORDS = (
    "revenue", "cost", "profit", "discount", "commission", "price", "per_unit",
    "debit", "credit", "gl_amount", "cogs", "opex", "marketing_spend",
    "hq_overhead", "depreciation", "working_capital", "ebitda", "cash_flow",
    "budget", "actual", "variance", "lower_95", "upper_95",
)


def format_myr(val) -> str:
    """Formats numbers as 'RM 1,234.56' or '-RM 1,234.56'."""
    if pd.isna(val):
        return "-"
    return f"-RM {abs(val):,.2f}" if val < 0 else f"RM {val:,.2f}"


def format_myr_compact(val: float, include_sign: bool = False) -> str:
    """Formats MYR numbers compactly (e.g., 1000 -> RM 1K, 1000000 -> RM 1M)."""
    if pd.isna(val):
        return "-"

    abs_val = abs(val)
    if val < 0:
        sign = "-"
    elif include_sign and val > 0:
        sign = "+"
    else:
        sign = ""

    if abs_val >= 1_000_000_000:
        num = f"{abs_val / 1_000_000_000:.2f}".rstrip("0").rstrip(".") or "0"
        suffix = "B"
    elif abs_val >= 1_000_000:
        num = f"{abs_val / 1_000_000:.2f}".rstrip("0").rstrip(".") or "0"
        suffix = "M"
    elif abs_val >= 1_000:
        num = f"{abs_val / 1_000:.2f}".rstrip("0").rstrip(".") or "0"
        suffix = "K"
    else:
        num = f"{abs_val:,.2f}".rstrip("0").rstrip(".") or "0"
        suffix = ""

    return f"{sign}RM {num}{suffix}"


def coerce_numeric_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Converts numeric string columns returned by Cube Core into rounded floats."""
    out = df.copy()
    for col in out.columns:
        if not col.endswith(TEXT_SUFFIXES):
            try:
                out[col] = pd.to_numeric(out[col]).round(2)
            except (ValueError, TypeError):
                pass
    return out


def style_financial_df(df: pd.DataFrame):
    """Formats currency columns to 2 decimal places (RM) and percentages as XX.XX%."""
    fmt = {}
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        leaf = col.split(".")[-1].lower()
        if leaf.endswith("_pct") or "margin" in leaf or "rate" in leaf or "roi" in leaf or "mape" in leaf:
            fmt[col] = "{:,.2f}%"
        elif any(k in leaf for k in CURRENCY_KEYWORDS):
            fmt[col] = format_myr
        elif leaf in ("year", "month"):
            fmt[col] = "{:.0f}"
        else:
            fmt[col] = "{:,.0f}"
    return df.style.format(fmt, na_rep="-")


def _remap_forecast_member(member: str) -> str:
    """Maps legacy holt_winters_forecast.* members to financial_forecast.*."""
    if not isinstance(member, str):
        return member
    if member in FORECAST_MEMBER_ALIASES:
        return FORECAST_MEMBER_ALIASES[member]
    if member.startswith("holt_winters_forecast."):
        return member.replace("holt_winters_forecast.", "financial_forecast.", 1)
    return member


def sanitize_chart_config(chart_config: dict) -> dict:
    """Aligns chart_config column references with remapped financial_forecast members."""
    if not isinstance(chart_config, dict):
        return {}
    cfg = json.loads(json.dumps(chart_config))
    if cfg.get("x"):
        cfg["x"] = _remap_forecast_member(cfg["x"])
    if cfg.get("color"):
        cfg["color"] = _remap_forecast_member(cfg["color"])
    y_val = cfg.get("y")
    if isinstance(y_val, str):
        cfg["y"] = _remap_forecast_member(y_val)
    elif isinstance(y_val, list):
        cfg["y"] = [_remap_forecast_member(col) for col in y_val]
    return cfg


def sanitize_cube_payload(payload: dict, default_forecast_method: str | None = None) -> dict:
    """
    Normalizes Cube.js filter value types, remaps legacy forecast members,
    and enforces anti-double-counting on `financial_forecast`.
    """
    cleaned = json.loads(json.dumps(payload))
    query = cleaned.get("query", {})

    if "measures" in query and isinstance(query["measures"], list):
        query["measures"] = [_remap_forecast_member(m) for m in query["measures"]]

    if "dimensions" in query and isinstance(query["dimensions"], list):
        query["dimensions"] = [_remap_forecast_member(d) for d in query["dimensions"]]

    if "timeDimensions" in query and isinstance(query["timeDimensions"], list):
        for td in query["timeDimensions"]:
            if isinstance(td, dict) and td.get("dimension"):
                td["dimension"] = _remap_forecast_member(td["dimension"])

    if "order" in query:
        if isinstance(query["order"], dict):
            query["order"] = {
                _remap_forecast_member(k): v for k, v in query["order"].items()
            }
        elif isinstance(query["order"], list):
            query["order"] = [
                [_remap_forecast_member(pair[0]), pair[1]]
                if isinstance(pair, list) and len(pair) == 2
                else pair
                for pair in query["order"]
            ]

    if "filters" in query and isinstance(query["filters"], list):
        fixed_filters = []
        for f in query["filters"]:
            if not isinstance(f, dict):
                continue
            member = _remap_forecast_member(f.get("member", ""))
            f["member"] = member

            vals = f.get("values")
            if isinstance(vals, list):
                f["values"] = [str(v) for v in vals]

            if (
                member == "dim_product.product_category"
                and f.get("operator") == "notEquals"
                and f.get("values") == ["All Categories"]
            ):
                continue

            fixed_filters.append(f)
        query["filters"] = fixed_filters

    # Anti-double-counting guardrail for unified financial_forecast cube
    measures = query.get("measures", [])
    uses_forecast = any(
        isinstance(m, str) and m.startswith("financial_forecast.") for m in measures
    )
    if uses_forecast:
        dims = query.get("dimensions", [])
        filters = query.get("filters", [])
        has_model_dim = "financial_forecast.model_name" in dims
        has_model_filter = any(
            isinstance(f, dict) and f.get("member") == "financial_forecast.model_name"
            for f in filters
        )
        if not has_model_dim and not has_model_filter:
            if default_forecast_method == "Compare Both":
                dims.append("financial_forecast.model_name")
                query["dimensions"] = dims
            else:
                target_model = (
                    default_forecast_method
                    if default_forecast_method in ("Holt-Winters", "LSTM")
                    else "Holt-Winters"
                )
                filters.append({
                    "member": "financial_forecast.model_name",
                    "operator": "equals",
                    "values": [target_model],
                })
                query["filters"] = filters

    cleaned["query"] = query
    return cleaned


def execute_cube_query(payload: dict, default_forecast_method: str | None = None) -> list[dict]:
    """Executes a live POST request against Cube Core with Continue-Wait handling."""
    safe_payload = sanitize_cube_payload(payload, default_forecast_method=default_forecast_method)
    for _ in range(8):
        response = requests.post(CUBE_API_URL, json=safe_payload, timeout=30)
        if response.status_code == 200:
            body = response.json()
            if body.get("error") == "Continue wait":
                time.sleep(1.5)
                continue
            return body.get("data", [])
        raise ValueError(f"Cube API HTTP {response.status_code}: {response.text}")
    raise ValueError("Cube Core query timed out waiting for SQL response.")


@st.cache_data(ttl=300, show_spinner=False)
def fetch_cached_dashboard_df(payload_json: str) -> pd.DataFrame:
    """Caches Executive Summary queries for 5 minutes so chat turns stay fast."""
    data = execute_cube_query(json.loads(payload_json))
    return coerce_numeric_cols(pd.DataFrame(data))


def format_col_label(col_name: str) -> str:
    """Turns 'fact_gl_entries.total_revenue' into 'Total Revenue'."""
    clean = col_name.replace(".month", "")
    if "." in clean:
        clean = clean.split(".")[-1]
    return clean.replace("_", " ").title()


def apply_studio_chart_theme(fig, chart_type: str = "bar"):
    """Applies high-contrast light-mode studio styling with non-overlapping title & legend."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#0F172A", size=12),
        title=dict(
            font=dict(size=15, color="#0F172A"),
            x=0.0,
            xanchor="left",
            y=0.96,
            yref="container",
            yanchor="top",
        ),
        margin=dict(l=20, r=20, t=92, b=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0.0,
            title_text="",
            font=dict(color="#0F172A", size=12),
        ),
        hovermode="x unified" if chart_type == "line" else "closest",
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_size=12),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="#94A3B8",
        tickfont=dict(color="#1E293B", size=11),
        title_font=dict(color="#0F172A", size=12),
    )
    fig.update_yaxes(
        gridcolor="#E2E8F0",
        zerolinecolor="#94A3B8",
        tickfont=dict(color="#1E293B", size=11),
        title_font=dict(color="#0F172A", size=12),
    )
    return fig


def build_plotly_chart(df: pd.DataFrame, chart_config: dict):
    """Builds an interactive Plotly figure from Gemini's chart specification."""
    if df.empty or len(df) < 2 or not chart_config:
        return None

    cfg = sanitize_chart_config(chart_config)
    chart_type = cfg.get("type", "none")
    x_col = cfg.get("x")
    y_cols = cfg.get("y")
    color_col = cfg.get("color")
    title = cfg.get("title", "Query Visualization")

    if chart_type == "none" or not x_col or x_col not in df.columns:
        return None

    if isinstance(y_cols, str):
        y_cols = [y_cols]
    elif not isinstance(y_cols, list):
        return None

    valid_y = [c for c in y_cols if c in df.columns]
    if not valid_y:
        return None

    # Auto-color by model_name if both models exist in result and no color dimension was chosen
    if (
        not color_col
        and "financial_forecast.model_name" in df.columns
        and x_col != "financial_forecast.model_name"
        and df["financial_forecast.model_name"].nunique() > 1
    ):
        color_col = "financial_forecast.model_name"

    valid_color = color_col if (color_col and color_col in df.columns and color_col != x_col) else None

    plot_df = df.copy()
    for col in valid_y:
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")

    label_cols = [x_col] + valid_y + ([valid_color] if valid_color else [])
    labels = {col: format_col_label(col) for col in label_cols}

    y_arg = valid_y[0] if valid_color else valid_y

    if chart_type == "line":
        plot_df = plot_df.sort_values(by=x_col)
        fig = px.line(
            plot_df,
            x=x_col,
            y=y_arg,
            color=valid_color,
            title=title,
            markers=True,
            labels=labels,
            color_discrete_sequence=STUDIO_PALETTE,
        )
    elif chart_type == "bar":
        fig = px.bar(
            plot_df,
            x=x_col,
            y=y_arg,
            color=valid_color,
            title=title,
            barmode="group",
            labels=labels,
            color_discrete_sequence=STUDIO_PALETTE,
        )
    else:
        return None

    fig.update_layout(height=410)
    apply_studio_chart_theme(fig, chart_type=chart_type)
    fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: %{y:,.2f}<extra></extra>")
    return fig


# =============================================================================
# 5. GEMINI GENBI PIPELINE FUNCTIONS (GOOGLE-GENAI SDK)
# =============================================================================
def _forecast_model_guidance(active_forecast_method: str) -> str:
    if active_forecast_method == "Compare Both":
        return (
            "The user's sidebar Forecast Method is currently set to 'Compare Both'. "
            "If the user asks about 2026 forecasts without naming a specific model, include "
            "'financial_forecast.model_name' in 'dimensions' and omit any 'model_name' filter "
            "so Holt-Winters and LSTM are returned side-by-side."
        )
    return (
        f"The user's sidebar Forecast Method is currently set to '{active_forecast_method}'. "
        f"If the user asks about 2026 forecasts without naming a specific model, add a filter: "
        f'{{"member": "financial_forecast.model_name", "operator": "equals", "values": ["{active_forecast_method}"]}}. '
        "If the user explicitly names 'Holt-Winters', 'LSTM', or asks to compare both models, follow the user's explicit request."
    )


def generate_query_and_viz(
    client: genai.Client,
    model_name: str,
    user_query: str,
    chat_history: list[dict],
    active_forecast_method: str,
) -> dict:
    """Translates natural language + recent chat context into Cube JSON & chart config."""
    recent_turns = [
        f"{m['role'].upper()}: {m['content']}"
        for m in chat_history[-4:]
    ]
    history_block = "\n".join(recent_turns) if recent_turns else "None"
    forecast_rule = _forecast_model_guidance(active_forecast_method)

    prompt = f"""
You are a GenBI semantic translation engine. Convert the user's question into a Cube.js JSON payload and a visualization config.

Available Schema:
{CUBE_SCHEMA}

Recent Conversation Context:
{history_block}

Current User Question: {user_query}

STRICT RULES:
1. Return a JSON object with exactly two top-level keys: "cube_payload" and "chart_config".
2. Inside "cube_payload", the root key MUST be "query".
3. Choose ONE fact/bridge cube only (fact_sales, fact_gl_entries, fact_budget, gl_vs_budget, or financial_forecast). NEVER mix measures from different fact cubes. NEVER reference `holt_winters_forecast`.
4. For historical time series, use "timeDimensions": [{{"dimension": "dim_date.order_date", "granularity": "month"}}]. For 2026 forecast time series, use "timeDimensions": [{{"dimension": "financial_forecast.forecast_month", "granularity": "month"}}].
5. DO NOT add a "dateRange" inside "timeDimensions" unless the user explicitly specifies a time period. To filter by year or quarter, prefer standard "filters" on "dim_date.year" or "dim_date.quarter" with string values (e.g., ["2023"], ["Q3"]).
6. When grouping by month in "timeDimensions", the returned column name is "dim_date.order_date.month" or "financial_forecast.forecast_month.month".
7. FORECAST MODEL ANTI-DOUBLE-COUNTING RULE:
   - NEVER query `financial_forecast` measures without EITHER filtering on `financial_forecast.model_name` OR including `financial_forecast.model_name` in `dimensions`.
   - {forecast_rule}
8. Inside "chart_config", specify:
   - "type": "line" (time series), "bar" (category/variance comparisons), or "none" (single scalar KPI).
   - "x": exact column name for the x-axis.
   - "y": array of 1 to 2 exact measure names to plot.
   - "color": optional exact dimension column name if grouping into multiple lines or grouped bars (use "financial_forecast.model_name" when comparing Holt-Winters vs. LSTM; or null if plotting 2 measures directly).
   - "title": concise chart title.
"""
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    return json.loads(response.text)


def repair_cube_query(
    client: genai.Client,
    model_name: str,
    user_query: str,
    failed_payload: dict,
    error_message: str,
    active_forecast_method: str,
) -> dict:
    """Self-corrects malformed Cube JSON payloads when Cube Core rejects a query."""
    forecast_rule = _forecast_model_guidance(active_forecast_method)
    prompt = f"""
The following Cube.js query failed validation against the Galaxy Schema. Fix the JSON query so it executes cleanly.

Available Schema:
{CUBE_SCHEMA}

User Question: {user_query}
Failed Payload: {json.dumps(failed_payload)}
Cube API Error: {error_message}

Forecast Model Rule:
{forecast_rule}

Return ONLY a valid JSON object with the root key "query". Ensure only ONE fact cube is used, never reference `holt_winters_forecast`, always filter or group by `financial_forecast.model_name` when querying `financial_forecast`, and ensure all filter values are strings.
"""
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.0,
        ),
    )
    return json.loads(response.text)


def generate_insight_and_followups(
    client: genai.Client,
    model_name: str,
    user_query: str,
    raw_data: list[dict],
) -> dict:
    """Produces an executive narrative summary plus 3 contextual follow-up questions."""
    sample_data = raw_data[:60]

    prompt = f"""
You are a Senior Financial Data Analyst presenting results from a governed enterprise Galaxy Schema semantic layer in Ringgit Malaysia (RM).

User Question: "{user_query}"
Query Results ({len(raw_data)} total rows; showing up to 60):
{json.dumps(sample_data)}

Return a JSON object with exactly two keys:
1. "summary": A concise, executive-ready Markdown summary directly answering the question with specific numbers (formatted in RM to 2 decimal places), variances, trends, or anomalies. Do not mention JSON or database internals. If results include both 'Holt-Winters' and 'LSTM' forecast models, compare them side-by-side and NEVER sum the two models together. Note that 2026 forecast net profit reflects product-level net profit before unallocated HQ overhead.
2. "follow_ups": An array of 3 short, insightful follow-up questions the business user should explore next across Sales, General Ledger, Budget Variance, Cost Centers, or 2026 Forecasts (Holt-Winters vs. LSTM).
"""
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )
    return json.loads(response.text)


# =============================================================================
# 6. SIDEBAR (STUDIO BRANDING, SETTINGS & GLOBAL DASHBOARD FILTERS)
# =============================================================================
inject_studio_css()

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-icon">◈</div>
            <div>
                <div class="sidebar-brand-title">GenBI Financial Intelligence Assistance</div>
                <div class="sidebar-brand-sub">Semantic RAG · Enterprise Edition</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-section-label">Model Configuration</div>', unsafe_allow_html=True)
    api_key = st.text_input(
        "Gemini API Key",
        value=get_default_api_key(),
        type="password",
        help="Loaded automatically from GEMINI_API_KEY env/secrets if configured.",
    )
    st.markdown(
        "<small><a href='https://aistudio.google.com/app/apikey' target='_blank' style='color:#0F766E;text-decoration:none;font-weight:600;'>Get a free Gemini API key →</a></small>",
        unsafe_allow_html=True,
    )

    model_choice = st.selectbox(
        "Gemini Model",
        options=["gemini-3.5-flash-lite", "gemini-3.8-flash"],
        index=0,
    )

    st.markdown('<div class="sidebar-section-label">Dashboard Filters</div>', unsafe_allow_html=True)
    selected_years = st.multiselect(
        "Historical Year (Actuals & Budget)",
        options=["2021", "2022", "2023", "2024", "2025"],
        default=[],
        placeholder="All Years (2021–2025)",
    )
    selected_regions = st.multiselect(
        "Region",
        options=["APAC", "EMEA", "North America"],
        default=[],
        placeholder="All Regions",
    )
    selected_categories = st.multiselect(
        "Product Category",
        options=[
            "Cloud Services",
            "Cybersecurity",
            "Connectivity & Broadband",
            "Data Centre",
            "Managed IT & Analytics",
        ],
        default=[],
        placeholder="All Categories",
    )
    forecast_method = st.selectbox(
        "2026 Forecast Method",
        options=["Holt-Winters", "LSTM", "Compare Both"],
        index=0,
        help="Choose one forecasting model or compare Holt-Winters vs. LSTM side-by-side.",
    )

    st.markdown('<div class="sidebar-section-label">Active Workspace</div>', unsafe_allow_html=True)
    st.caption("Connected to **Cube Core Semantic Layer** & **Microsoft Fabric OneLake** (2021–2026).")
    if st.button("Reset Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()


# =============================================================================
# 7. EXECUTIVE SUMMARY DASHBOARD (TAB 1 — GALAXY SCHEMA MULTI-FACT)
# =============================================================================
def build_common_filters(include_product: bool = True) -> list[dict]:
    filters = []
    if selected_years:
        filters.append({
            "member": "dim_date.year",
            "operator": "equals",
            "values": selected_years,
        })
    if selected_regions:
        filters.append({
            "member": "dim_geography.region",
            "operator": "equals",
            "values": selected_regions,
        })
    if include_product and selected_categories:
        filters.append({
            "member": "dim_product.product_category",
            "operator": "equals",
            "values": selected_categories,
        })
    return filters


def build_forecast_filters() -> list[dict]:
    filters = []
    if forecast_method != "Compare Both":
        filters.append({
            "member": "financial_forecast.model_name",
            "operator": "equals",
            "values": [forecast_method],
        })
    if selected_categories:
        filters.append({
            "member": "dim_product.product_category",
            "operator": "equals",
            "values": selected_categories,
        })
    return filters


def render_executive_dashboard():
    common_filters = build_common_filters(include_product=True)
    forecast_filters = build_forecast_filters()

    # 1. GL P&L KPIs (fact_gl_entries)
    kpi_gl_payload = {
        "query": {
            "measures": [
                "fact_gl_entries.total_revenue",
                "fact_gl_entries.ebitda_margin_pct",
                "fact_gl_entries.net_profit_margin_pct",
                "fact_gl_entries.marketing_roi_pct",
            ],
            "filters": common_filters,
        }
    }

    # 2. Revenue vs. Budget KPI Delta (gl_vs_budget)
    kpi_var_payload = {
        "query": {
            "measures": [
                "gl_vs_budget.actual_revenue",
                "gl_vs_budget.budget_revenue",
                "gl_vs_budget.revenue_variance",
            ],
            "filters": common_filters,
        }
    }

    # 3. 2026 Forecast KPI grouped by model_name (financial_forecast)
    kpi_forecast_payload = {
        "query": {
            "measures": [
                "financial_forecast.forecast_revenue",
                "financial_forecast.forecast_net_profit",
                "financial_forecast.forecast_profit_margin_pct",
                "financial_forecast.holdout_2025_mape_pct",
            ],
            "dimensions": ["financial_forecast.model_name"],
            "filters": forecast_filters,
            "order": {"financial_forecast.model_name": "asc"},
        }
    }

    # 4. Monthly Actual Revenue Trend (fact_gl_entries)
    hist_trend_payload = {
        "query": {
            "measures": ["fact_gl_entries.total_revenue"],
            "timeDimensions": [{
                "dimension": "dim_date.order_date",
                "granularity": "month",
            }],
            "filters": common_filters,
        }
    }

    # 5. Monthly 2026 Forecast Trend grouped by model_name (financial_forecast)
    fc_trend_payload = {
        "query": {
            "measures": ["financial_forecast.forecast_revenue"],
            "dimensions": ["financial_forecast.model_name"],
            "timeDimensions": [{
                "dimension": "financial_forecast.forecast_month",
                "granularity": "month",
            }],
            "filters": forecast_filters,
        }
    }

    # 6. Actual vs. Budget by Chart of Accounts Category (gl_vs_budget)
    coa_var_filters = common_filters + [{
        "member": "dim_account.account_category",
        "operator": "equals",
        "values": ["Operating Revenue", "Cost of Goods Sold", "Operating Expense", "Overhead"],
    }]
    coa_var_payload = {
        "query": {
            "measures": [
                "gl_vs_budget.total_actual_amount",
                "gl_vs_budget.total_budget_amount",
                "gl_vs_budget.raw_variance_pct",
            ],
            "dimensions": ["dim_account.account_category"],
            "filters": coa_var_filters,
        }
    }

    # 7. Commercial Sales by Channel & Region (fact_sales)
    channel_payload = {
        "query": {
            "measures": ["fact_sales.total_net_revenue"],
            "dimensions": ["dim_channel.sales_channel", "dim_geography.region"],
            "filters": common_filters,
        }
    }

    # 8. Product Category P&L Breakdown (fact_gl_entries)
    prod_filters = common_filters + [{
        "member": "fact_gl_entries.allocation_status",
        "operator": "equals",
        "values": ["Product-Allocated"],
    }]
    cat_payload = {
        "query": {
            "measures": [
                "fact_gl_entries.total_revenue",
                "fact_gl_entries.total_net_profit",
                "fact_gl_entries.net_profit_margin_pct",
            ],
            "dimensions": ["dim_product.product_category"],
            "filters": prod_filters,
        }
    }

    try:
        kpi_gl_df = fetch_cached_dashboard_df(json.dumps(kpi_gl_payload, sort_keys=True))
        kpi_var_df = fetch_cached_dashboard_df(json.dumps(kpi_var_payload, sort_keys=True))
        kpi_fc_df = fetch_cached_dashboard_df(json.dumps(kpi_forecast_payload, sort_keys=True))
        hist_trend_df = fetch_cached_dashboard_df(json.dumps(hist_trend_payload, sort_keys=True))
        fc_trend_df = fetch_cached_dashboard_df(json.dumps(fc_trend_payload, sort_keys=True))
        coa_var_df = fetch_cached_dashboard_df(json.dumps(coa_var_payload, sort_keys=True))
        channel_df = fetch_cached_dashboard_df(json.dumps(channel_payload, sort_keys=True))
        cat_df = fetch_cached_dashboard_df(json.dumps(cat_payload, sort_keys=True))

        # --- Row 1: Executive KPI Cards ---
        actual_rev = float(kpi_gl_df.iloc[0].get("fact_gl_entries.total_revenue") or 0) if not kpi_gl_df.empty else 0
        rev_var = float(kpi_var_df.iloc[0].get("gl_vs_budget.revenue_variance") or 0) if not kpi_var_df.empty else 0
        ebitda_pct = float(kpi_gl_df.iloc[0].get("fact_gl_entries.ebitda_margin_pct") or 0) if not kpi_gl_df.empty else 0
        margin_pct = float(kpi_gl_df.iloc[0].get("fact_gl_entries.net_profit_margin_pct") or 0) if not kpi_gl_df.empty else 0
        mkt_roi = float(kpi_gl_df.iloc[0].get("fact_gl_entries.marketing_roi_pct") or 0) if not kpi_gl_df.empty else 0

        fc_by_model = {}
        if not kpi_fc_df.empty and "financial_forecast.model_name" in kpi_fc_df.columns:
            for _, row in kpi_fc_df.iterrows():
                fc_by_model[row["financial_forecast.model_name"]] = {
                    "rev": float(row.get("financial_forecast.forecast_revenue") or 0),
                    "np": float(row.get("financial_forecast.forecast_net_profit") or 0),
                    "margin": float(row.get("financial_forecast.forecast_profit_margin_pct") or 0),
                    "mape": float(row.get("financial_forecast.holdout_2025_mape_pct") or 0),
                }

        var_style = "positive" if rev_var >= 0 else "negative"
        var_arrow = "↑" if rev_var >= 0 else "↓"

        if forecast_method == "Compare Both":
            c1, c2a, c2b, c3, c4 = st.columns(5)
            hw_info = fc_by_model.get("Holt-Winters", {"rev": 0.0, "np": 0.0, "margin": 0.0, "mape": 0.0})
            lstm_info = fc_by_model.get("LSTM", {"rev": 0.0, "np": 0.0, "margin": 0.0, "mape": 0.0})
            diff_rev = lstm_info["rev"] - hw_info["rev"]
            diff_pct = (diff_rev / hw_info["rev"] * 100.0) if hw_info["rev"] else 0.0

            with c1:
                render_kpi_card(
                    label="Actual GL Revenue",
                    value=format_myr_compact(actual_rev),
                    badge_text=f"{var_arrow} {format_myr_compact(rev_var, include_sign=True)} vs Budget",
                    badge_style=var_style,
                    tooltip=f"Exact: {format_myr(actual_rev)} (Budget Variance: {format_myr(rev_var)})",
                )
            with c2a:
                render_kpi_card(
                    label="2026 Forecast (Holt-Winters)",
                    value=format_myr_compact(hw_info["rev"]),
                    badge_text=f"2025 MAPE {hw_info['mape']:.2f}%",
                    badge_style="teal",
                    tooltip=(
                        f"Holt-Winters Exact Rev: {format_myr(hw_info['rev'])} | "
                        f"Product Net Profit: {format_myr(hw_info['np'])} ({hw_info['margin']:.2f}%)"
                    ),
                )
            with c2b:
                render_kpi_card(
                    label="2026 Forecast (LSTM)",
                    value=format_myr_compact(lstm_info["rev"]),
                    badge_text=f"{diff_pct:+.2f}% vs HW · MAPE {lstm_info['mape']:.2f}%",
                    badge_style="amber",
                    tooltip=(
                        f"LSTM Exact Rev: {format_myr(lstm_info['rev'])} "
                        f"({format_myr(diff_rev)} vs Holt-Winters) | "
                        f"Product Net Profit: {format_myr(lstm_info['np'])} ({lstm_info['margin']:.2f}%)"
                    ),
                )
            with c3:
                render_kpi_card(
                    label="Net Profit Margin",
                    value=f"{margin_pct:.2f}%",
                    badge_text=f"EBITDA {ebitda_pct:.2f}%",
                    badge_style="teal",
                )
            with c4:
                render_kpi_card(
                    label="Marketing ROI",
                    value=f"{mkt_roi:,.2f}%",
                )
        else:
            c1, c2, c3, c4 = st.columns(4)
            active_info = fc_by_model.get(
                forecast_method, {"rev": 0.0, "np": 0.0, "margin": 0.0, "mape": 0.0}
            )
            fc_badge_style = "amber" if forecast_method == "LSTM" else "teal"

            with c1:
                render_kpi_card(
                    label="Actual GL Revenue",
                    value=format_myr_compact(actual_rev),
                    badge_text=f"{var_arrow} {format_myr_compact(rev_var, include_sign=True)} vs Budget",
                    badge_style=var_style,
                    tooltip=f"Exact: {format_myr(actual_rev)} (Budget Variance: {format_myr(rev_var)})",
                )
            with c2:
                render_kpi_card(
                    label=f"2026 Forecast Revenue ({forecast_method})",
                    value=format_myr_compact(active_info["rev"]),
                    badge_text=f"2025 MAPE {active_info['mape']:.2f}%",
                    badge_style=fc_badge_style,
                    tooltip=(
                        f"{forecast_method} Exact Rev: {format_myr(active_info['rev'])} | "
                        f"Product Net Profit: {format_myr(active_info['np'])} ({active_info['margin']:.2f}%)"
                    ),
                )
            with c3:
                render_kpi_card(
                    label="Net Profit Margin",
                    value=f"{margin_pct:.2f}%",
                    badge_text=f"EBITDA {ebitda_pct:.2f}%",
                    badge_style="teal",
                )
            with c4:
                render_kpi_card(
                    label="Marketing ROI",
                    value=f"{mkt_roi:,.2f}%",
                )

        if selected_regions or selected_years:
            fc_scope_label = "Holt-Winters & LSTM" if forecast_method == "Compare Both" else forecast_method
            st.markdown(
                f'<div class="studio-callout"><strong>Scope Notice:</strong> 2026 {fc_scope_label} forecasts are company-wide by Product Category (product-level net profit before unallocated HQ overhead) and remain unaffected by Region or Historical Year filters.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        # --- Row 2: Revenue Trajectory & CoA Actual vs. Budget ---
        left_col, right_col = st.columns([1.3, 1])

        with left_col:
            frames = []
            if not hist_trend_df.empty and "dim_date.order_date.month" in hist_trend_df.columns:
                frames.append(
                    hist_trend_df.rename(columns={
                        "dim_date.order_date.month": "Month",
                        "fact_gl_entries.total_revenue": "Actual GL Revenue",
                    })
                )

            fc_series_cols = []
            if (
                not fc_trend_df.empty
                and "financial_forecast.forecast_month.month" in fc_trend_df.columns
                and "financial_forecast.model_name" in fc_trend_df.columns
            ):
                fc_pivot = (
                    fc_trend_df.pivot_table(
                        index="financial_forecast.forecast_month.month",
                        columns="financial_forecast.model_name",
                        values="financial_forecast.forecast_revenue",
                        aggfunc="sum",
                    )
                    .reset_index()
                    .rename(columns={"financial_forecast.forecast_month.month": "Month"})
                )
                rename_map = {}
                for col in list(fc_pivot.columns):
                    if col != "Month":
                        new_name = f"2026 Forecast ({col})"
                        rename_map[col] = new_name
                        fc_series_cols.append(new_name)
                fc_pivot = fc_pivot.rename(columns=rename_map)
                frames.append(fc_pivot)

            if frames:
                trend_df = (
                    pd.merge(frames[0], frames[1], on="Month", how="outer")
                    if len(frames) == 2
                    else frames[0]
                ).sort_values("Month")
                ordered_fc_cols = [
                    c for c in ["2026 Forecast (Holt-Winters)", "2026 Forecast (LSTM)"]
                    if c in trend_df.columns
                ] + [
                    c for c in fc_series_cols
                    if c not in ("2026 Forecast (Holt-Winters)", "2026 Forecast (LSTM)") and c in trend_df.columns
                ]
                y_series = (
                    (["Actual GL Revenue"] if "Actual GL Revenue" in trend_df.columns else [])
                    + ordered_fc_cols
                )
                trend_title = (
                    "Monthly Actual GL vs. 2026 Forecast (Holt-Winters vs. LSTM)"
                    if forecast_method == "Compare Both"
                    else f"Monthly Actual GL vs. 2026 Forecasted Revenue ({forecast_method})"
                )

                fig_trend = px.line(
                    trend_df,
                    x="Month",
                    y=y_series,
                    title=trend_title,
                    markers=True,
                    labels={"Month": "Month", "value": "Revenue (RM)", "variable": "Series"},
                    color_discrete_map={
                        "Actual GL Revenue": "#0F766E",
                        "2026 Forecast (Holt-Winters)": "#0284C7",
                        "2026 Forecast (LSTM)": "#D97706",
                    },
                )
                fig_trend.update_layout(height=400)
                apply_studio_chart_theme(fig_trend, chart_type="line")
                fig_trend.update_traces(hovertemplate="%{x}<br>%{fullData.name}: RM %{y:,.2f}<extra></extra>")
                st.plotly_chart(fig_trend, use_container_width=True, theme=None)

        with right_col:
            if not coa_var_df.empty and "dim_account.account_category" in coa_var_df.columns:
                coa_plot = coa_var_df.sort_values("gl_vs_budget.total_actual_amount", ascending=False).rename(columns={
                    "dim_account.account_category": "Account Category",
                    "gl_vs_budget.total_actual_amount": "Actual (RM)",
                    "gl_vs_budget.total_budget_amount": "Budget (RM)",
                })
                fig_coa = px.bar(
                    coa_plot,
                    x="Account Category",
                    y=["Actual (RM)", "Budget (RM)"],
                    title="Actual GL vs. Budget by Chart of Accounts",
                    barmode="group",
                    labels={"value": "Amount (RM)", "variable": "Plan vs Actual"},
                    color_discrete_sequence=["#0F766E", "#3B82F6"],
                )
                fig_coa.update_layout(height=400)
                apply_studio_chart_theme(fig_coa, chart_type="bar")
                fig_coa.update_traces(hovertemplate="%{x}<br>%{fullData.name}: RM %{y:,.2f}<extra></extra>")
                st.plotly_chart(fig_coa, use_container_width=True, theme=None)

        # --- Row 3: Sales Channel Mix & Product P&L ---
        left_col2, right_col2 = st.columns([1, 1])

        with left_col2:
            if not channel_df.empty and "dim_channel.sales_channel" in channel_df.columns:
                fig_chan = px.bar(
                    channel_df,
                    x="dim_channel.sales_channel",
                    y="fact_sales.total_net_revenue",
                    color="dim_geography.region",
                    title="Commercial Net Revenue by Sales Channel & Region",
                    barmode="group",
                    labels={
                        "dim_channel.sales_channel": "Sales Channel",
                        "fact_sales.total_net_revenue": "Net Revenue (RM)",
                        "dim_geography.region": "Region",
                    },
                    color_discrete_sequence=STUDIO_PALETTE,
                )
                fig_chan.update_layout(height=390)
                apply_studio_chart_theme(fig_chan, chart_type="bar")
                fig_chan.update_traces(hovertemplate="%{x}<br>%{fullData.name}: RM %{y:,.2f}<extra></extra>")
                st.plotly_chart(fig_chan, use_container_width=True, theme=None)

        with right_col2:
            if not cat_df.empty and "dim_product.product_category" in cat_df.columns:
                cat_plot = cat_df.sort_values("fact_gl_entries.total_revenue", ascending=False).rename(columns={
                    "dim_product.product_category": "Product Category",
                    "fact_gl_entries.total_revenue": "GL Revenue (RM)",
                    "fact_gl_entries.total_net_profit": "Operating Net Profit (RM)",
                })
                fig_cat = px.bar(
                    cat_plot,
                    x="Product Category",
                    y=["GL Revenue (RM)", "Operating Net Profit (RM)"],
                    title="Product Revenue & Operating Net Profit",
                    barmode="group",
                    labels={"value": "Amount (RM)", "variable": "Metric"},
                    color_discrete_sequence=["#0F766E", "#1D4ED8"],
                )
                fig_cat.update_layout(height=390)
                apply_studio_chart_theme(fig_cat, chart_type="bar")
                fig_cat.update_traces(hovertemplate="%{x}<br>%{fullData.name}: RM %{y:,.2f}<extra></extra>")
                st.plotly_chart(fig_cat, use_container_width=True, theme=None)

        with st.expander("View Chart of Accounts Variance, Product & 2026 Forecast Tables"):
            t1, t2 = st.columns(2)
            with t1:
                st.markdown("**Actual vs. Budget by CoA Category**")
                st.dataframe(style_financial_df(coa_var_df), use_container_width=True)
            with t2:
                st.markdown("**Product P&L Performance**")
                st.dataframe(style_financial_df(cat_df), use_container_width=True)

            if not kpi_fc_df.empty:
                st.markdown("**2026 Forecast Model Summary** *(product-level net profit before unallocated HQ overhead)*")
                st.dataframe(style_financial_df(kpi_fc_df), use_container_width=True)

    except Exception as e:
        st.error(
            f"Could not connect to Cube Core at `{CUBE_API_URL}`. "
            f"Ensure your Cube server and Fabric SQL endpoint are running.\n\nDetails: `{e}`"
        )


# =============================================================================
# 8. INTERACTIVE GENBI CHATBOT (TAB 2)
# =============================================================================
def render_chat_message(msg: dict, msg_idx: int):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg.get("fig") is not None:
            st.plotly_chart(
                msg["fig"],
                use_container_width=True,
                theme=None,
                key=f"chart_{msg_idx}",
            )

        if msg.get("df") is not None and not msg["df"].empty:
            st.dataframe(style_financial_df(msg["df"]), use_container_width=True)
            st.download_button(
                label="Download CSV",
                data=msg["df"].to_csv(index=False).encode("utf-8"),
                file_name=f"genbi_query_{msg_idx}.csv",
                mime="text/csv",
                key=f"dl_{msg_idx}",
            )

        if msg.get("cube_payload") is not None:
            with st.expander("View Cube Core Semantic Payload"):
                st.json(msg["cube_payload"])

        follow_ups = msg.get("follow_ups", [])
        if follow_ups and msg_idx == len(st.session_state.messages) - 1:
            st.caption("Suggested follow-ups:")
            cols = st.columns(len(follow_ups))
            for i, fq in enumerate(follow_ups):
                if cols[i].button(fq, key=f"fq_{msg_idx}_{i}", use_container_width=True):
                    st.session_state.pending_prompt = fq
                    st.rerun()


def process_user_prompt(user_query: str):
    if not api_key:
        st.warning("Please enter your Gemini API Key in the sidebar first.")
        return

    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    client = genai.Client(api_key=api_key)

    with st.chat_message("assistant"):
        try:
            with st.status("Running GenBI Semantic Pipeline...", expanded=True) as status:
                st.write("Translating question into governed Cube Core Galaxy query...")
                plan = generate_query_and_viz(
                    client,
                    model_choice,
                    user_query,
                    st.session_state.messages[:-1],
                    forecast_method,
                )
                cube_payload = sanitize_cube_payload(
                    plan.get("cube_payload", {}),
                    default_forecast_method=forecast_method,
                )
                chart_config = sanitize_chart_config(plan.get("chart_config", {}))

                st.write("Querying Microsoft Fabric via Cube Core...")
                try:
                    raw_data = execute_cube_query(
                        cube_payload, default_forecast_method=forecast_method
                    )
                except ValueError as first_err:
                    st.write("Adjusting query syntax and retrying...")
                    repaired = repair_cube_query(
                        client,
                        model_choice,
                        user_query,
                        cube_payload,
                        str(first_err),
                        forecast_method,
                    )
                    cube_payload = sanitize_cube_payload(
                        repaired, default_forecast_method=forecast_method
                    )
                    raw_data = execute_cube_query(
                        cube_payload, default_forecast_method=forecast_method
                    )

                if not raw_data:
                    status.update(label="No matching records found", state="complete", expanded=False)
                    empty_msg = "No records matched those filters in the semantic layer. Try broadening the date range or dimension filters."
                    st.warning(empty_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": empty_msg,
                        "cube_payload": cube_payload,
                    })
                    return

                df = coerce_numeric_cols(pd.DataFrame(raw_data))
                fig = build_plotly_chart(df, chart_config)

                st.write("Generating financial insights...")
                insight_obj = generate_insight_and_followups(
                    client, model_choice, user_query, raw_data
                )
                summary_text = insight_obj.get("summary", "Analysis complete.")
                follow_ups = insight_obj.get("follow_ups", [])

                status.update(label="Analysis complete", state="complete", expanded=False)

            st.session_state.messages.append({
                "role": "assistant",
                "content": summary_text,
                "df": df,
                "fig": fig,
                "cube_payload": cube_payload,
                "follow_ups": follow_ups,
            })
            st.rerun()

        except Exception as e:
            st.error(f"Pipeline Error: {e}")


# =============================================================================
# 9. MAIN APPLICATION LAYOUT
# =============================================================================
render_hero_header()

tab_dashboard, tab_chat = st.tabs(["Executive Summary Dashboard", "GenBI Conversational Assistant"])

with tab_dashboard:
    render_executive_dashboard()

with tab_chat:
    st.markdown(
        '<div class="studio-callout"><strong>Natural-Language Semantic Q&A:</strong> Ask questions across Sales, General Ledger, Cost Centers, Budget Variance, or 2026 Forecasts (Holt-Winters &amp; LSTM) without writing SQL.</div>',
        unsafe_allow_html=True,
    )

    picked_pill = st.pills(
        "Quick Analysis Prompts:",
        options=STARTER_PROMPTS,
        selection_mode="single",
    )
    if picked_pill and picked_pill != st.session_state.get("last_pill"):
        st.session_state.last_pill = picked_pill
        st.session_state.pending_prompt = picked_pill
        st.rerun()

    for idx, message in enumerate(st.session_state.messages):
        render_chat_message(message, idx)

    typed_query = st.chat_input(
        "Ask about Sales Channels, Chart of Accounts, Cost Centers, Budget Variance, or 2026 Forecasts (Holt-Winters / LSTM)..."
    )
    active_query = typed_query or st.session_state.pending_prompt

    if active_query:
        st.session_state.pending_prompt = None
        process_user_prompt(active_query)
