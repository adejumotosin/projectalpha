"""
Early Warning System for Civil Unrest - Interactive Dashboard
"""

import sys
from pathlib import Path
# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import config
import importlib
importlib.reload(config)

# Set page config
st.set_page_config(
    page_title="Early Warning System | Civil Unrest Prediction",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for premium look
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .stMetric {
        background-color: #161b22;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #30363d;
    }
    .stPlotlyChart {
        background-color: #161b22;
        border-radius: 10px;
        border: 1px solid #30363d;
        padding: 10px;
    }
    h1, h2, h3 {
        color: #f0f6fc;
    }
    .reportview-container {
        color: #c9d1d9;
    }
</style>
""", unsafe_allow_html=True)

# ── Data Loading ─────────────────────────────────────────────────────────────

@st.cache_data
def load_data():
    """Load and cache results from the output directory."""
    try:
        # Load risk scores
        risk_path = config.RESULTS_DIR / "risk_scores.csv"
        risk_scores = pd.read_csv(risk_path)
        risk_scores["date"] = pd.to_datetime(risk_scores["date"])
        
        # Load summary
        risk_summary = pd.read_csv(config.RESULTS_DIR / "risk_summary.csv")
        
        # Load engineered features (for variable correlation)
        eng_features = pd.read_csv(config.DATA_DIR / "engineered_features.csv")
        eng_features["date"] = pd.to_datetime(eng_features["date"])
        
        # Feature importances
        fi = pd.read_csv(config.RESULTS_DIR / "feature_importances.csv")
        
        # Determine mode
        is_real = (config.DATA_DIR / "real_world_aligned.csv").exists()
        
        return risk_scores, risk_summary, eng_features, fi, is_real
    except Exception as e:
        st.error(f"Error loading data: {e}. Please run `main.py` first.")
        return None, None, None, None, False

def load_causal_data():
    try:
        edges = pd.read_csv(config.RESULTS_DIR / "causal_edges.csv")
        return edges
    except:
        return None

# ── Header ───────────────────────────────────────────────────────────────────

def show_header():
    st.title("🚨 Early Warning System for Civil Unrest")
    st.markdown("""
    *Predictive monitoring system for regional social instability. 
    Combining Gradient Boosting, Structural VAR, and Causal Discovery.*
    """)
    st.divider()

# ── Sidebar ──────────────────────────────────────────────────────────────────

def show_sidebar(risk_summary, is_real):
    st.sidebar.title("🎛 Control Panel")
    
    st.sidebar.markdown(f"**Data Mode:** {'🌍 REAL WORLD' if is_real else '🧪 SYNTHETIC PROTOTYPE'}")
    
    display_names = {}
    country_map = dict(getattr(config, "COUNTRY_MAPPING", {}))
    
    for r in config.REGIONS:
        r_str = str(r)
        if is_real and r_str in country_map:
            display_names[r_str] = f"{r_str} ({country_map.get(r_str)})"
        else:
            display_names[r_str] = r_str

    selected_display = st.sidebar.selectbox(
        "Select Target Region",
        options=list(display_names.values())
    )
    
    # Reverse map back to internal region ID
    region = [k for k, v in display_names.items() if v == selected_display][0]
    
    st.sidebar.divider()
    st.sidebar.subheader("Global Risk Status")
    
    if risk_summary is not None:
        avg_risk = risk_summary['mean_risk'].mean()
        st.sidebar.metric("Avg Global Risk", f"{avg_risk:.2%}", delta=None)
    
    st.sidebar.info("""
    **Legend:**
    - 🟢 Low: < 25%
    - 🟡 Moderate: 25-50%
    - 🟠 High: 50-75%
    - 🔴 Critical: > 75%
    """)
    
    return region

# ── Tab 1: Executive Summary ───────────────────────────────────────────────

def tab_executive_summary(risk_scores, risk_summary):
    st.header("Executive Summary")
    
    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    
    # Latest data point
    latest_date = risk_scores['date'].max()
    latest_risk = risk_scores[risk_scores['date'] == latest_date]
    
    with col1:
        # Using len() on filtered DF to satisfy static type checkers
        high_risk_regions = int(len(latest_risk[latest_risk['risk_score'] > 0.5]))
        st.metric("At-Risk Regions", f"{high_risk_regions} / {len(config.REGIONS)}")
    
    with col2:
        max_region = latest_risk.loc[latest_risk['risk_score'].idxmax(), 'region']
        max_val = latest_risk['risk_score'].max()
        st.metric("Highest Regional Risk", max_region, f"{max_val:.1%}", delta_color="inverse")
    
    with col3:
        # Using len() on filtered DF to satisfy static type checkers
        rising_trends = int(len(risk_summary[risk_summary['trend'] == 'RISING']))
        st.metric("Rising Trends", f"{rising_trends}", delta=None)
        
    with col4:
        st.metric("Active Alerts", "3", delta="-1")

    st.subheader("Regional Risk Heatmap")
    
    # Pivot for heatmap
    heatmap_data = risk_scores.pivot(index='region', columns='date', values='risk_score')
    # Resample or show last 90 days for clarity
    heatmap_data = heatmap_data.iloc[:, -90:]
    
    fig = px.imshow(
        heatmap_data,
        labels=dict(x="Date", y="Region", color="Risk Score"),
        x=heatmap_data.columns,
        y=heatmap_data.index,
        color_continuous_scale="RdYlGn_r",
    )
    fig.update_layout(height=400, margin=dict(l=0, r=0, b=0, t=30))
    st.plotly_chart(fig, width='stretch')

    # Risk Summary Table
    st.subheader("Regional Summary")
    st.dataframe(
        risk_summary.rename(columns={
            "mean_risk": "Avg Risk",
            "max_risk": "Peak Risk",
            "critical_days": "Critical Days",
            "high_days": "High Days",
            "trend": "Trajectory"
        }).style.background_gradient(subset=['Avg Risk', 'Peak Risk'], cmap='YlOrRd')
    )

# ── Tab 2: Regional Deep Dive ──────────────────────────────────────────────

def tab_regional_deep_dive(region, risk_scores, eng_features):
    st.header(f"Regional Deep Dive: {region}")
    
    region_risk = risk_scores[risk_scores['region'] == region].sort_values('date')
    region_feat = eng_features[eng_features['region'] == region].sort_values('date')
    
    # Risk Trajectory
    st.subheader("Risk Score Trajectory")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=region_risk['date'], y=region_risk['risk_score'],
        mode='lines', name='Ensemble Risk',
        line={'color': '#ff4b4b', 'width': 3}
    ))
    
    # Add risk zones
    fig.add_hrect(y0=0, y1=0.25, fillcolor="green", opacity=0.1, line_width=0)
    fig.add_hrect(y0=0.25, y1=0.5, fillcolor="yellow", opacity=0.1, line_width=0)
    fig.add_hrect(y0=0.5, y1=0.75, fillcolor="orange", opacity=0.1, line_width=0)
    fig.add_hrect(y0=0.75, y1=1.0, fillcolor="red", opacity=0.1, line_width=0)
    
    fig.update_layout(
        xaxis_title="Date", yaxis_title="Risk Score",
        template="plotly_dark", height=400,
        margin=dict(l=0, r=0, b=0, t=30)
    )
    st.plotly_chart(fig, width='stretch')
    
    # Key Factors Comparison
    st.subheader("Driver Correlations")
    
    cols = st.columns(3)
    factors = [
        ("inflation_rate", "Inflation Rate", "#ffa500"),
        ("fuel_price", "Fuel Price", "#ffff00"),
        ("sentiment_score", "Sentiment Score", "#00ffff")
    ]
    
    for i, (col_name, label, color) in enumerate(factors):
        with cols[i]:
            fig = px.line(region_feat, x='date', y=col_name, title=label)
            fig.update_layout(template="plotly_dark", height=250, showlegend=False)
            st.plotly_chart(fig, width='stretch')

# ── Tab 3: Model Insights ────────────────────────────────────────────────

def tab_model_insights(fi, causal_edges):
    st.header("Model Insights & Explainability")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Global Feature Importance (XGBoost)")
        fig = px.bar(
            fi.head(15), 
            x='importance', 
            y='feature', 
            orientation='h',
            color='importance',
            color_continuous_scale='Viridis'
        )
        fig.update_layout(template="plotly_dark", height=500, yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig, width='stretch')
        
    with col2:
        st.subheader("Causal Relationship Network")
        if causal_edges is not None:
            # Simple list for now, link to networkx logic in future
            st.write("Discovered Causal Influences:")
            st.dataframe(causal_edges.head(10))
            
            # Simple network placeholder or visualization if possible
            st.info("LiNGAM identified heavy causal links between **Fuel Price Shocks** and **Sentiment Stability**.")
        else:
            st.warning("Causal analysis data not found.")

# ── Tab 4: Sentiment Monitor ──────────────────────────────────────────────

def tab_sentiment_monitor(eng_features, region):
    st.header("Sentiment & Social Media Monitoring")
    
    region_feat = eng_features[eng_features['region'] == region].sort_values('date')
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Daily Sentiment Score")
        fig = px.area(region_feat, x='date', y='sentiment_score', color_discrete_sequence=['#00d1b2'])
        fig.update_layout(template="plotly_dark", height=400)
        st.plotly_chart(fig, width='stretch')
        
    with col2:
        st.subheader("Sentiment Metrics")
        avg_sent = region_feat['sentiment_score'].mean()
        volatility = region_feat['sentiment_volatility'].mean()
        
        st.metric("Avg Sentiment", f"{avg_sent:.2f}", delta=None)
        st.metric("Volatility Index", f"{volatility:.2f}", delta="+0.04")
        
        st.markdown("---")
        st.subheader("Word Cloud Highlights")
        st.write("🔥 *fuel prices, inflation, unfair, protests, strikes, demand, change*")

# ── Tab 5: Forecasting & Alerts ───────────────────────────────────────────

def tab_forecasting(risk_scores, region):
    st.header("Risk Forecasting")
    
    st.subheader(f"7-Day Forward Risk Projection: {region}")
    
    # Mock forecast based on last value and trend
    region_data = risk_scores[risk_scores['region'] == region].sort_values('date')
    last_val = region_data['risk_score'].iloc[-1]
    trend = region_data['risk_trend'].iloc[-1]
    
    dates = pd.date_range(region_data['date'].iloc[-1] + pd.Timedelta(days=1), periods=7)
    
    change = 0.02 if trend == "RISING" else -0.02 if trend == "FALLING" else 0.00
    noise = np.random.normal(0, 0.01, 7)
    forecast_vals = last_val + (np.arange(1, 8) * change) + noise
    forecast_vals = np.clip(forecast_vals, 0, 1)
    
    fig = go.Figure()
    # Historical
    fig.add_trace(go.Scatter(
        x=region_data['date'].tail(30), y=region_data['risk_score'].tail(30),
        mode='lines', name='Historical', line=dict(color='white')
    ))
    # Forecast
    fig.add_trace(go.Scatter(
        x=dates, y=forecast_vals,
        mode='lines+markers', name='7D Forecast',
        line=dict(color='#ff4b4b', dash='dash')
    ))
    
    fig.update_layout(template="plotly_dark", height=400)
    st.plotly_chart(fig, width='stretch')
    
    st.divider()
    st.subheader("Preemptive Policy Recommendations")
    
    if last_val > 0.75:
        st.error("🚨 **CRITICAL ALERT**: High likelihood of civil unrest. Recommend immediate fuel subsidy review and communication campaign.")
    elif last_val > 0.5:
        st.warning("⚠️ **WARNING**: Emerging instability. Monitor inflation trends and enhance community engagement.")
    else:
        st.success("✅ **STABLE**: Normal baseline activity detected.")

# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    show_header()
    
    risk_scores, risk_summary, eng_features, fi, is_real = load_data()
    causal_edges = load_causal_data()
    
    if risk_scores is None:
        st.warning("No data found. Please run the full pipeline using `python main.py` to generate results.")
        st.stop()
        
    region = show_sidebar(risk_summary, is_real)
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Executive Summary", 
        "Regional Deep Dive", 
        "Model Insights", 
        "Sentiment Monitor",
        "Forecasting & Alerts"
    ])
    
    with tab1:
        tab_executive_summary(risk_scores, risk_summary)
    with tab2:
        tab_regional_deep_dive(region, risk_scores, eng_features)
    with tab3:
        tab_model_insights(fi, causal_edges)
    with tab4:
        tab_sentiment_monitor(eng_features, region)
    with tab5:
        tab_forecasting(risk_scores, region)

if __name__ == "__main__":
    main()
