import os
import json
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
Cube Name: sales_forecast

Measures (Financial Aggregations):
- sales_forecast.total_actual_revenue
- sales_forecast.total_forecasted_revenue
- sales_forecast.total_revenue
- sales_forecast.total_profit
- sales_forecast.total_cost
- sales_forecast.total_marketing_spend
- sales_forecast.total_sales_target
- sales_forecast.total_units_sold
- sales_forecast.order_count

Measures (Ratios & Unit Economics):
- sales_forecast.profit_margin_pct
- sales_forecast.marketing_roi_pct
- sales_forecast.average_order_value
- sales_forecast.average_selling_price
- sales_forecast.unit_cost_avg
- sales_forecast.profit_per_unit
- sales_forecast.marketing_cost_per_order

Segments (Pre-defined Filters):
- sales_forecast.actuals_only
- sales_forecast.forecast_only
- sales_forecast.high_margin_orders

Time Dimensions:
- sales_forecast.order_date

Dimensions:
- sales_forecast.region
- sales_forecast.country
- sales_forecast.product_category
- sales_forecast.product_name
- sales_forecast.customer_segment
- sales_forecast.sales_representative
- sales_forecast.season
- sales_forecast.is_forecast
"""

STARTER_PROMPTS = [
    "Compare actual vs forecasted revenue by month",
    "Show total revenue and profit margin % by product category",
    "Which region has the highest marketing ROI %?",
    "Compare actuals vs forecast for 2026 across customer segments",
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
def execute_cube_query(payload: dict) -> list[dict]:
    """Executes a live POST request against Cube Core and surfaces detailed API errors."""
    response = requests.post(CUBE_API_URL, json=payload, timeout=30)
    if not response.ok:
        raise ValueError(f"Cube API HTTP {response.status_code}: {response.text}")
    return response.json().get("data", [])


@st.cache_data(ttl=300, show_spinner=False)
def fetch_cached_dashboard_df(payload_json: str) -> pd.DataFrame:
    """Caches Executive Summary queries for 5 minutes so chat turns stay fast."""
    data = execute_cube_query(json.loads(payload_json))
    df = pd.DataFrame(data)
    for col in df.columns:
        # Convert numeric strings returned by Cube SQL drivers into floats
        if col != "sales_forecast.order_date.month" and not col.endswith(("region", "country", "product_category", "product_name", "customer_segment", "season")):
            df[col] = pd.to_numeric(df[col], errors="ignore")
    return df


def format_col_label(col_name: str) -> str:
    """Turns 'sales_forecast.total_actual_revenue' into 'Total Actual Revenue'."""
    clean = col_name.replace("sales_forecast.", "").replace(".month", "").replace("_", " ")
    return clean.title()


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
3. Use "measures" (array of strings) for numeric aggregations and "dimensions" (array of strings) for grouping.
4. For time series, use "timeDimensions": [{{"dimension": "sales_forecast.order_date", "granularity": "month"}}].
5. DO NOT add a "dateRange" inside "timeDimensions" unless the user explicitly specifies a time period (e.g., "in 2026", "last year").
6. When grouping by month in "timeDimensions", the returned column name in the data will be "sales_forecast.order_date.month".
7. Inside "chart_config", specify:
   - "type": "line" (for time series), "bar" (for category comparisons), or "none" (for single scalar KPIs).
   - "x": exact column name for the x-axis (e.g., "sales_forecast.order_date.month" or "sales_forecast.region").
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
    # Cap rows passed to LLM context to stay fast and token-efficient
    sample_data = raw_data[:60]

    prompt = f"""
You are a Senior Financial Data Analyst presenting results from a governed semantic layer.

User Question: "{user_query}"
Query Results ({len(raw_data)} total rows; showing up to 60):
{json.dumps(sample_data)}

Return a JSON object with exactly two keys:
1. "summary": A concise, executive-ready Markdown summary directly answering the question with specific numbers, trends, or anomalies. Do not mention JSON or database internals.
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
def build_dashboard_filters() -> list[dict]:
    filters = []
    if selected_regions:
        filters.append({
            "member": "sales_forecast.region",
            "operator": "equals",
            "values": selected_regions,
        })
    if selected_categories:
        filters.append({
            "member": "sales_forecast.product_category",
            "operator": "equals",
            "values": selected_categories,
        })
    return filters


def render_executive_dashboard():
    filters = build_dashboard_filters()

    kpi_payload = {
        "query": {
            "measures": [
                "sales_forecast.total_actual_revenue",
                "sales_forecast.total_forecasted_revenue",
                "sales_forecast.profit_margin_pct",
                "sales_forecast.marketing_roi_pct",
            ],
            "filters": filters,
        }
    }
    trend_payload = {
        "query": {
            "measures": [
                "sales_forecast.total_actual_revenue",
                "sales_forecast.total_forecasted_revenue",
            ],
            "timeDimensions": [{
                "dimension": "sales_forecast.order_date",
                "granularity": "month",
            }],
            "filters": filters,
        }
    }
    cat_payload = {
        "query": {
            "measures": [
                "sales_forecast.total_revenue",
                "sales_forecast.total_profit",
            ],
            "dimensions": ["sales_forecast.product_category"],
            "filters": filters,
        }
    }

    try:
        kpi_df = fetch_cached_dashboard_df(json.dumps(kpi_payload, sort_keys=True))
        trend_df = fetch_cached_dashboard_df(json.dumps(trend_payload, sort_keys=True))
        cat_df = fetch_cached_dashboard_df(json.dumps(cat_payload, sort_keys=True))

        # Row 1: Executive KPI Cards
        if not kpi_df.empty:
            row = kpi_df.iloc[0]
            actual_rev = float(row.get("sales_forecast.total_actual_revenue") or 0)
            forecast_rev = float(row.get("sales_forecast.total_forecasted_revenue") or 0)
            margin_pct = float(row.get("sales_forecast.profit_margin_pct") or 0)
            mkt_roi = float(row.get("sales_forecast.marketing_roi_pct") or 0)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Actual Revenue", f"${actual_rev:,.0f}")
            c2.metric("Forecasted Revenue", f"${forecast_rev:,.0f}")
            c3.metric("Profit Margin", f"{margin_pct:.1f}%")
            c4.metric("Marketing ROI", f"{mkt_roi:.1f}%")

        st.markdown("---")

        # Row 2: Two Interactive Plotly Charts
        left_col, right_col = st.columns([1.35, 1])

        with left_col:
            if not trend_df.empty and "sales_forecast.order_date.month" in trend_df.columns:
                trend_df = trend_df.sort_values("sales_forecast.order_date.month")
                fig_trend = px.line(
                    trend_df,
                    x="sales_forecast.order_date.month",
                    y=[
                        "sales_forecast.total_actual_revenue",
                        "sales_forecast.total_forecasted_revenue",
                    ],
                    title="Monthly Actual vs. Forecasted Revenue",
                    markers=True,
                    labels={
                        "sales_forecast.order_date.month": "Month",
                        "value": "Revenue ($)",
                        "variable": "Series",
                    },
                )
                fig_trend.update_layout(
                    height=390,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_trend, use_container_width=True)

        with right_col:
            if not cat_df.empty and "sales_forecast.product_category" in cat_df.columns:
                cat_df = cat_df.sort_values("sales_forecast.total_revenue", ascending=False)
                fig_cat = px.bar(
                    cat_df,
                    x="sales_forecast.product_category",
                    y=["sales_forecast.total_revenue", "sales_forecast.total_profit"],
                    title="Revenue & Profit by Product Category",
                    barmode="group",
                    labels={
                        "sales_forecast.product_category": "Product Category",
                        "value": "Amount ($)",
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
    typed_query = st.chat_input("Ask a business finance question (e.g., 'Compare 2025 actuals vs 2026 forecast')...")
    active_query = typed_query or st.session_state.pending_prompt

    if active_query:
        st.session_state.pending_prompt = None
        process_user_prompt(active_query)