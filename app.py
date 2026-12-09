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
# 1. PAGE CONFIGURATION & SCHEMA DEFINITION
# =============================================================================
st.set_page_config(
    page_title="GenBI Financial Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUBE_API_URL = os.getenv("CUBE_API_URL", "http://localhost:4000/cubejs-api/v1/load")

CUBE_SCHEMA = """
Cube 1: fact_finance (Historical Actuals 2021-2025 in Ringgit Malaysia / MYR)

Measures (Financial Aggregations):
- fact_finance.total_gross_revenue
- fact_finance.total_discount
- fact_finance.total_revenue
- fact_finance.total_direct_cost
- fact_finance.total_gross_profit
- fact_finance.total_operating_expense
- fact_finance.total_marketing_spend
- fact_finance.total_net_profit
- fact_finance.total_operating_cash_flow
- fact_finance.total_sales_target
- fact_finance.total_units_sold
- fact_finance.transaction_count

Measures (Ratios & Unit Economics):
- fact_finance.gross_margin_pct
- fact_finance.net_profit_margin_pct
- fact_finance.marketing_roi_pct
- fact_finance.target_achievement_pct
- fact_finance.average_order_value
- fact_finance.average_selling_price
- fact_finance.profit_per_unit

Segments (Pre-defined Filters for fact_finance):
- fact_finance.profitable_records
- fact_finance.high_margin_records

Joined Time Dimensions (for fact_finance):
- dim_date.order_date

Joined Dimensions (for fact_finance):
- dim_date.year (Number: 2021-2025)
- dim_date.quarter (String: 'Q1', 'Q2', 'Q3', 'Q4')
- dim_date.month (Number: 1-12)
- dim_date.month_name (String: 'January' to 'December')
- dim_date.year_month (String: e.g., '2024-06')
- dim_date.is_forecast_year (Boolean)
- dim_geography.region (String: 'APAC', 'EMEA', 'North America')
- dim_geography.country
- dim_product.product_category (String: 'Cloud Services', 'Cybersecurity', 'Connectivity & Broadband', 'Data Centre', 'Managed IT & Analytics')
- dim_product.product_name
- dim_segment.customer_segment

---

Cube 2: holt_winters_forecast (2026 Monthly Predictions & 95% Confidence Intervals in MYR)

Measures:
- holt_winters_forecast.total_forecast_revenue
- holt_winters_forecast.total_revenue_lower_95
- holt_winters_forecast.total_revenue_upper_95
- holt_winters_forecast.total_forecast_net_profit
- holt_winters_forecast.total_net_profit_lower_95
- holt_winters_forecast.total_net_profit_upper_95
- holt_winters_forecast.forecast_profit_margin_pct

Time Dimensions (for holt_winters_forecast):
- holt_winters_forecast.forecast_month

Dimensions (for holt_winters_forecast):
- holt_winters_forecast.year (Number: 2026)
- holt_winters_forecast.quarter
- holt_winters_forecast.month
- holt_winters_forecast.year_month
- holt_winters_forecast.product_category

STAR SCHEMA RULES:
- Never mix measures from fact_finance and holt_winters_forecast in a single query.
- holt_winters_forecast does NOT join to dim_geography or dim_segment (forecasts are by product_category and forecast_month only).
- When querying holt_winters_forecast without filtering to a single product_category, always add a filter excluding product_category = "All Categories" to prevent double-counting.
"""

STARTER_PROMPTS = [
    "Show monthly historical revenue and net profit trend",
    "Show total revenue and net profit margin % by product category",
    "Which region has the highest marketing ROI %?",
    "Show 2026 forecasted revenue and 95% confidence bounds by product category",
]


# =============================================================================
# 2. SESSION STATE & SECRETS INITIALIZATION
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
# 3. CUBE CORE DATA & VISUALIZATION HELPERS
# =============================================================================
def sanitize_forecast_payload(payload: dict) -> dict:
    """Prevents double-counting on holt_winters_forecast by excluding 'All Categories'."""
    cleaned = json.loads(json.dumps(payload))
    query = cleaned.get("query", {})
    measures = query.get("measures", [])
    filters = query.get("filters", [])

    uses_forecast = any(m.startswith("holt_winters_forecast.") for m in measures)
    has_cat_filter = any(
        f.get("member") == "holt_winters_forecast.product_category" for f in filters
    )

    if uses_forecast and not has_cat_filter:
        filters.append({
            "member": "holt_winters_forecast.product_category",
            "operator": "notEquals",
            "values": ["All Categories"],
        })
        query["filters"] = filters
        cleaned["query"] = query

    return cleaned


def execute_cube_query(payload: dict) -> list[dict]:
    """Executes a live POST request against Cube Core with Continue-Wait handling."""
    safe_payload = sanitize_forecast_payload(payload)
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
    df = pd.DataFrame(data)
    text_suffixes = (
        ".month",
        "order_date",
        "forecast_month",
        "year_month",
        "quarter",
        "month_name",
        "region",
        "country",
        "product_category",
        "product_name",
        "customer_segment",
    )
    for col in df.columns:
        if not col.endswith(text_suffixes):
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass
    return df


def format_col_label(col_name: str) -> str:
    """Turns 'fact_finance.total_revenue' into 'Total Revenue'."""
    clean = col_name.replace(".month", "")
    if "." in clean:
        clean = clean.split(".")[-1]
    return clean.replace("_", " ").title()


def build_plotly_chart(df: pd.DataFrame, chart_config: dict):
    """Builds an interactive Plotly figure from Gemini's chart specification."""
    if df.empty or len(df) < 2 or not chart_config:
        return None

    chart_type = chart_config.get("type", "none")
    x_col = chart_config.get("x")
    y_cols = chart_config.get("y")
    title = chart_config.get("title", "Query Visualization")

    if chart_type == "none" or not x_col or x_col not in df.columns:
        return None

    # Normalize y_cols into a valid list of existing numeric columns
    if isinstance(y_cols, str):
        y_cols = [y_cols]
    elif not isinstance(y_cols, list):
        return None

    valid_y = [c for c in y_cols if c in df.columns]
    if not valid_y:
        return None

    plot_df = df.copy()
    for col in valid_y:
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")

    labels = {col: format_col_label(col) for col in [x_col] + valid_y}

    if chart_type == "line":
        plot_df = plot_df.sort_values(by=x_col)
        fig = px.line(plot_df, x=x_col, y=valid_y, title=title, markers=True, labels=labels)
    elif chart_type == "bar":
        fig = px.bar(plot_df, x=x_col, y=valid_y, title=title, barmode="group", labels=labels)
    else:
        return None

    fig.update_layout(
        height=380,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified" if chart_type == "line" else "closest",
    )
    return fig


# =============================================================================
# 4. GEMINI GENBI PIPELINE FUNCTIONS (GOOGLE-GENAI SDK)
# =============================================================================
def generate_query_and_viz(
    client: genai.Client,
    model_name: str,
    user_query: str,
    chat_history: list[dict],
) -> dict:
    """Translates natural language + recent chat context into Cube JSON & chart config."""
    recent_turns = [
        f"{m['role'].upper()}: {m['content']}"
        for m in chat_history[-4:]
    ]
    history_block = "\n".join(recent_turns) if recent_turns else "None"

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
3. Use "measures" (array of strings) for numeric aggregations and "dimensions" (array of strings) for grouping. Never mix fact_finance and holt_winters_forecast measures in one query.
4. For historical time series, use "timeDimensions": [{{"dimension": "dim_date.order_date", "granularity": "month"}}]. For 2026 forecast time series, use "timeDimensions": [{{"dimension": "holt_winters_forecast.forecast_month", "granularity": "month"}}].
5. DO NOT add a "dateRange" inside "timeDimensions" unless the user explicitly specifies a time period (e.g., "in 2024", "last year").
6. When grouping by month in "timeDimensions", the returned column name in the data will be "dim_date.order_date.month" or "holt_winters_forecast.forecast_month.month".
7. Inside "chart_config", specify:
  - "type": "line" (for time series), "bar" (for category comparisons), or "none" (for single scalar KPIs).
  - "x": exact column name for the x-axis (e.g., "dim_date.order_date.month", "holt_winters_forecast.forecast_month.month", "dim_geography.region", or "dim_product.product_category").
  - "y": array of 1 to 2 exact measure names to plot.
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
) -> dict:
    """Self-corrects malformed Cube JSON payloads when Cube Core rejects a query."""
    prompt = f"""
The following Cube.js query failed validation against the schema. Fix the JSON query so it executes cleanly.

Available Schema:
{CUBE_SCHEMA}

User Question: {user_query}
Failed Payload: {json.dumps(failed_payload)}
Cube API Error: {error_message}

Return ONLY a valid JSON object with the root key "query".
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
You are a Senior Financial Data Analyst presenting results from a governed semantic layer in Ringgit Malaysia (RM).

User Question: "{user_query}"
Query Results ({len(raw_data)} total rows; showing up to 60):
{json.dumps(sample_data)}

Return a JSON object with exactly two keys:
1. "summary": A concise, executive-ready Markdown summary directly answering the question with specific numbers (formatted in RM), trends, or anomalies. Do not mention JSON or database internals.
2. "follow_ups": An array of 3 short, insightful follow-up questions the business user should explore next based on these findings.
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
# 5. SIDEBAR (SETTINGS & GLOBAL DASHBOARD FILTERS)
# =============================================================================
with st.sidebar:
    st.header("⚙️ GenBI Configuration")
    api_key = st.text_input(
        "Gemini API Key",
        value=get_default_api_key(),
        type="password",
        help="Loaded automatically from GEMINI_API_KEY env/secrets if configured.",
    )
    st.markdown("[Get a free Gemini API key](https://aistudio.google.com/app/apikey)")

    model_choice = st.selectbox(
        "Gemini Model",
        options=["gemini-3.5-flash-lite", "gemini-3.8-flash"],
        index=0,
    )

    st.divider()
    st.subheader("🎛️ Dashboard Filters")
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

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()


# =============================================================================
# 6. EXECUTIVE SUMMARY DASHBOARD (TAB 1)
# =============================================================================
def build_fact_filters() -> list[dict]:
    filters = []
    if selected_regions:
        filters.append({
            "member": "dim_geography.region",
            "operator": "equals",
            "values": selected_regions,
        })
    if selected_categories:
        filters.append({
            "member": "dim_product.product_category",
            "operator": "equals",
            "values": selected_categories,
        })
    return filters


def build_forecast_filters() -> list[dict]:
    if selected_categories:
        return [{
            "member": "holt_winters_forecast.product_category",
            "operator": "equals",
            "values": selected_categories,
        }]
    return [{
        "member": "holt_winters_forecast.product_category",
        "operator": "notEquals",
        "values": ["All Categories"],
    }]


def render_executive_dashboard():
    fact_filters = build_fact_filters()
    forecast_filters = build_forecast_filters()

    kpi_fact_payload = {
        "query": {
            "measures": [
                "fact_finance.total_revenue",
                "fact_finance.net_profit_margin_pct",
                "fact_finance.marketing_roi_pct",
            ],
            "filters": fact_filters,
        }
    }
    kpi_forecast_payload = {
        "query": {
            "measures": [
                "holt_winters_forecast.total_forecast_revenue",
            ],
            "filters": forecast_filters,
        }
    }
    hist_trend_payload = {
        "query": {
            "measures": ["fact_finance.total_revenue"],
            "timeDimensions": [{
                "dimension": "dim_date.order_date",
                "granularity": "month",
            }],
            "filters": fact_filters,
        }
    }
    fc_trend_payload = {
        "query": {
            "measures": ["holt_winters_forecast.total_forecast_revenue"],
            "timeDimensions": [{
                "dimension": "holt_winters_forecast.forecast_month",
                "granularity": "month",
            }],
            "filters": forecast_filters,
        }
    }
    cat_payload = {
        "query": {
            "measures": [
                "fact_finance.total_revenue",
                "fact_finance.total_net_profit",
            ],
            "dimensions": ["dim_product.product_category"],
            "filters": fact_filters,
        }
    }

    try:
        kpi_fact_df = fetch_cached_dashboard_df(json.dumps(kpi_fact_payload, sort_keys=True))
        kpi_fc_df = fetch_cached_dashboard_df(json.dumps(kpi_forecast_payload, sort_keys=True))
        hist_trend_df = fetch_cached_dashboard_df(json.dumps(hist_trend_payload, sort_keys=True))
        fc_trend_df = fetch_cached_dashboard_df(json.dumps(fc_trend_payload, sort_keys=True))
        cat_df = fetch_cached_dashboard_df(json.dumps(cat_payload, sort_keys=True))

        # Row 1: Executive KPI Cards
        actual_rev = float(kpi_fact_df.iloc[0].get("fact_finance.total_revenue") or 0) if not kpi_fact_df.empty else 0
        forecast_rev = float(kpi_fc_df.iloc[0].get("holt_winters_forecast.total_forecast_revenue") or 0) if not kpi_fc_df.empty else 0
        margin_pct = float(kpi_fact_df.iloc[0].get("fact_finance.net_profit_margin_pct") or 0) if not kpi_fact_df.empty else 0
        mkt_roi = float(kpi_fact_df.iloc[0].get("fact_finance.marketing_roi_pct") or 0) if not kpi_fact_df.empty else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Actual Revenue", f"RM {actual_rev:,.0f}")
        c2.metric("Forecasted Revenue (2026)", f"RM {forecast_rev:,.0f}")
        c3.metric("Net Profit Margin", f"{margin_pct:.1f}%")
        c4.metric("Marketing ROI", f"{mkt_roi:.1f}%")

        st.markdown("---")

        # Row 2: Two Interactive Plotly Charts
        left_col, right_col = st.columns([1.35, 1])

        with left_col:
            frames = []
            if not hist_trend_df.empty and "dim_date.order_date.month" in hist_trend_df.columns:
                frames.append(
                    hist_trend_df.rename(columns={
                        "dim_date.order_date.month": "Month",
                        "fact_finance.total_revenue": "Actual Revenue",
                    })
                )
            if not fc_trend_df.empty and "holt_winters_forecast.forecast_month.month" in fc_trend_df.columns:
                frames.append(
                    fc_trend_df.rename(columns={
                        "holt_winters_forecast.forecast_month.month": "Month",
                        "holt_winters_forecast.total_forecast_revenue": "Forecasted Revenue",
                    })
                )

            if frames:
                trend_df = (
                    pd.merge(frames[0], frames[1], on="Month", how="outer")
                    if len(frames) == 2
                    else frames[0]
                )
                trend_df = trend_df.sort_values("Month")
                y_series = [c for c in ["Actual Revenue", "Forecasted Revenue"] if c in trend_df.columns]

                fig_trend = px.line(
                    trend_df,
                    x="Month",
                    y=y_series,
                    title="Monthly Actual vs. Forecasted Revenue",
                    markers=True,
                    labels={
                        "Month": "Month",
                        "value": "Revenue (RM)",
                        "variable": "Series",
                    },
                )
                fig_trend.update_layout(
                    height=390,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_trend, use_container_width=True)

        with right_col:
            if not cat_df.empty and "dim_product.product_category" in cat_df.columns:
                cat_df = cat_df.sort_values("fact_finance.total_revenue", ascending=False)
                fig_cat = px.bar(
                    cat_df,
                    x="dim_product.product_category",
                    y=["fact_finance.total_revenue", "fact_finance.total_net_profit"],
                    title="Revenue & Net Profit by Product Category",
                    barmode="group",
                    labels={
                        "dim_product.product_category": "Product Category",
                        "value": "Amount (RM)",
                        "variable": "Metric",
                    },
                )
                fig_cat.update_layout(
                    height=390,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_cat, use_container_width=True)

        with st.expander("📋 View Underlying Category Breakdown Table"):
            st.dataframe(cat_df, use_container_width=True)

    except Exception as e:
        st.error(
            f"Could not connect to Cube Core at `{CUBE_API_URL}`. "
            f"Ensure your Cube server and Fabric SQL endpoint are running.\n\nDetails: `{e}`"
        )


# =============================================================================
# 7. INTERACTIVE GENBI CHATBOT (TAB 2)
# =============================================================================
def render_chat_message(msg: dict, msg_idx: int):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg.get("fig") is not None:
            st.plotly_chart(msg["fig"], use_container_width=True, key=f"chart_{msg_idx}")

        if msg.get("df") is not None and not msg["df"].empty:
            st.dataframe(msg["df"], use_container_width=True)
            st.download_button(
                label="⬇️ Download CSV",
                data=msg["df"].to_csv(index=False).encode("utf-8"),
                file_name=f"genbi_query_{msg_idx}.csv",
                mime="text/csv",
                key=f"dl_{msg_idx}",
            )

        if msg.get("cube_payload") is not None:
            with st.expander("🔍 View Cube Core Semantic Payload"):
                st.json(msg["cube_payload"])

        # Render clickable follow-up buttons only on the latest assistant message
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

    # Append & display user message
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    client = genai.Client(api_key=api_key)

    with st.chat_message("assistant"):
        try:
            with st.status("Running GenBI Semantic Pipeline...", expanded=True) as status:
                # PHASE 1: Semantic Text-to-JSON + Visualization Spec
                st.write("🧠 Translating question into governed Cube Core query...")
                plan = generate_query_and_viz(
                    client, model_choice, user_query, st.session_state.messages[:-1]
                )
                cube_payload = plan.get("cube_payload", {})
                chart_config = plan.get("chart_config", {})

                # PHASE 2: Execute against Cube Core (with 1 automatic self-repair retry)
                st.write("🗄️ Querying Microsoft Fabric via Cube Core...")
                try:
                    raw_data = execute_cube_query(cube_payload)
                except ValueError as first_err:
                    st.write("🔧 Adjusting query syntax and retrying...")
                    cube_payload = repair_cube_query(
                        client, model_choice, user_query, cube_payload, str(first_err)
                    )
                    raw_data = execute_cube_query(cube_payload)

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

                df = pd.DataFrame(raw_data)
                fig = build_plotly_chart(df, chart_config)

                # PHASE 3: Executive Summary & Follow-Up Generation
                st.write("💡 Generating financial insights...")
                insight_obj = generate_insight_and_followups(
                    client, model_choice, user_query, raw_data
                )
                summary_text = insight_obj.get("summary", "Analysis complete.")
                follow_ups = insight_obj.get("follow_ups", [])

                status.update(label="Analysis complete", state="complete", expanded=False)

            # Save assistant response to history and rerun so buttons/charts bind cleanly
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
# 8. MAIN APPLICATION LAYOUT
# =============================================================================
st.title("🤖 GenBI Financial Intelligence Assistant")
st.caption("Governed by Cube Core Semantic Layer • Powered by Microsoft Fabric & Gemini")

tab_dashboard, tab_chat = st.tabs(["📊 Executive Summary Dashboard", "💬 GenBI Conversational Assistant"])

with tab_dashboard:
    render_executive_dashboard()

with tab_chat:
    # Starter prompt pills for quick interactive exploration
    picked_pill = st.pills(
        "Quick Analysis Prompts:",
        options=STARTER_PROMPTS,
        selection_mode="single",
    )
    if picked_pill and picked_pill != st.session_state.get("last_pill"):
        st.session_state.last_pill = picked_pill
        st.session_state.pending_prompt = picked_pill
        st.rerun()

    # Render full conversation history
    for idx, message in enumerate(st.session_state.messages):
        render_chat_message(message, idx)

    # Accept input from either chat box or clicked starter/follow-up button
    typed_query = st.chat_input("Ask a business finance question (e.g., 'Show total revenue by region and product category')...")
    active_query = typed_query or st.session_state.pending_prompt

    if active_query:
        st.session_state.pending_prompt = None
        process_user_prompt(active_query)
