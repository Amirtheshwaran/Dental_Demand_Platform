import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time
import os
import io
import anthropic

from data_processing import load_and_clean_data, calculate_demand_index
from model import run_clustering, run_anomaly_detection, get_recommendation_reasoning

# --- Page Configuration ---
st.set_page_config(
    page_title="Dental Demand Platform",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Apple-Inspired Design System CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global Typography & Matte Dark Canvas */
    html {
        scroll-behavior: smooth;
    }
    
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'SF Pro Text', 'Helvetica Neue', sans-serif;
        color: #f5f5f7;
        letter-spacing: -0.01em;
    }
    
    .stApp {
        background-color: #070709;
        background-image: linear-gradient(180deg, #0f0f13 0%, #070709 300px);
        background-attachment: fixed;
    }

    /* Subtle Keyframe Entrance Animation */
    @keyframes appleFadeIn {
        from {
            opacity: 0;
            transform: translateY(8px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    .apple-card {
        animation: appleFadeIn 0.35s cubic-bezier(0.16, 1, 0.3, 1) forwards;
    }

    /* Apple-Grade Header Banner (Subtle frosted glass, no neon gradients) */
    .hero-banner {
        background: rgba(20, 20, 24, 0.7);
        backdrop-filter: blur(24px);
        -webkit-backdrop-filter: blur(24px);
        padding: 2.2rem 2.4rem;
        border-radius: 1.25rem;
        margin-bottom: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    }
    
    .hero-eyebrow {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #86868b;
        margin-bottom: 0.45rem;
    }

    .hero-title {
        font-size: 2.4rem;
        font-weight: 700;
        color: #f5f5f7;
        letter-spacing: -0.03em;
        margin-bottom: 0.45rem;
        line-height: 1.15;
    }

    .hero-subtitle {
        color: #a1a1a6;
        font-size: 1.05rem;
        font-weight: 400;
        line-height: 1.5;
        max-width: 860px;
    }

    /* Apple Frosted Glass Metric Cards */
    div[data-testid="metric-container"] {
        background: rgba(22, 22, 26, 0.75);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 1.4rem 1.6rem;
        border-radius: 1rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        transition: transform 0.2s cubic-bezier(0.16, 1, 0.3, 1), border-color 0.2s ease, box-shadow 0.2s ease;
    }

    div[data-testid="metric-container"]:hover {
        transform: translateY(-2px);
        border-color: rgba(255, 255, 255, 0.18);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }

    div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
    }

    div[data-testid="stMetricLabel"] {
        color: #86868b !important;
        font-size: 0.85rem !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    /* Apple-Style Segmented Pill Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        padding: 0.35rem;
        background: rgba(24, 24, 28, 0.8);
        border-radius: 999px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(20px);
        width: fit-content;
        margin-bottom: 1.5rem;
    }

    .stTabs [data-baseweb="tab"] {
        height: 38px;
        background-color: transparent;
        border-radius: 999px;
        padding: 0.4rem 1.3rem;
        font-weight: 500;
        font-size: 0.92rem;
        color: #86868b;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
        border: none !important;
    }

    .stTabs [data-baseweb="tab"]:hover {
        color: #f5f5f7;
        background-color: rgba(255, 255, 255, 0.05);
    }

    .stTabs [aria-selected="true"] {
        background-color: #2c2c30 !important;
        color: #ffffff !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.35);
        font-weight: 600;
    }

    /* Expander Cards */
    div[data-testid="stExpander"] details {
        border-radius: 0.9rem !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        background: rgba(18, 18, 22, 0.6) !important;
        margin-bottom: 0.75rem;
    }

    div[data-testid="stExpander"] details summary {
        background-color: rgba(24, 24, 28, 0.5) !important;
        color: #f5f5f7 !important;
        padding: 1rem 1.25rem !important;
        font-weight: 500;
        border-radius: 0.9rem;
    }

    /* Apple-Style Buttons */
    .stButton>button {
        background: #0071e3 !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 999px !important;
        font-weight: 500 !important;
        font-size: 0.95rem !important;
        padding: 0.55rem 1.5rem !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 2px 6px rgba(0, 113, 227, 0.25) !important;
    }

    .stButton>button:hover {
        background: #0077ed !important;
        transform: scale(1.01) !important;
        box-shadow: 0 4px 14px rgba(0, 113, 227, 0.4) !important;
    }

    /* Clean Card Container */
    .apple-container {
        background: rgba(18, 18, 22, 0.65);
        padding: 1.5rem;
        border-radius: 1.15rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.04);
        margin-top: 1rem;
        backdrop-filter: blur(16px);
    }

    /* Section Subheadings */
    h1, h2, h3 {
        color: #f5f5f7 !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em !important;
    }

    /* Sidebar Refinements */
    section[data-testid="stSidebar"] {
        background-color: #0b0b0e !important;
        border-right: 1px solid rgba(255, 255, 255, 0.07);
    }

    .sidebar-badge {
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        background: rgba(0, 113, 227, 0.15);
        color: #2997ff;
        border: 1px solid rgba(0, 113, 227, 0.3);
        border-radius: 999px;
        padding: 0.2rem 0.65rem;
        margin-bottom: 0.75rem;
    }
</style>
""", unsafe_allow_html=True)


# --- State Management & Data Loading ---
st.sidebar.markdown('<span class="sidebar-badge">ENTERPRISE SYSTEM</span>', unsafe_allow_html=True)
st.sidebar.title("Dental Demand")
st.sidebar.caption("Commercial network planning powered by CDC PLACES data.")

BENCHMARK_PATH = os.path.join(os.path.dirname(__file__), "data", "cdc_places_county_benchmark.csv")

data_mode = st.sidebar.radio(
    "Data Source",
    ["CDC 2025 Benchmark (Bundled CSV)", "Upload Custom CSV"],
    index=0,
    help="Use the built-in CDC 2025 benchmark dataset (50 states, DC, and PR) or upload your own CDC PLACES CSV."
)

@st.cache_data(show_spinner=False)
def get_cleaned_data_v3(file_obj_or_path):
    return load_and_clean_data(file_obj_or_path)

df_raw = None

if data_mode == "CDC 2025 Benchmark (Bundled CSV)":
    if os.path.exists(BENCHMARK_PATH):
        with st.spinner("Loading CDC National Benchmark..."):
            df_raw = get_cleaned_data_v3(BENCHMARK_PATH)
        st.sidebar.caption(f"Loaded {len(df_raw):,} county/jurisdiction rows from the bundled CDC 2025 benchmark CSV.")
    else:
        st.sidebar.error("Benchmark file not found. Please upload a custom CSV.")
else:
    uploaded_file = st.sidebar.file_uploader("Upload CDC Data (CSV)", type=["csv"])
    if uploaded_file:
        with st.spinner("Processing Data Pipeline..."):
            df_raw = get_cleaned_data_v3(uploaded_file)
    else:
        st.markdown("""
            <div class="hero-banner">
                <div class="hero-eyebrow">HEALTHCARE MARKET INTELLIGENCE</div>
                <div class="hero-title">Dental Network Expansion Platform</div>
                <div class="hero-subtitle">Optimize network footprints using CDC PLACES health surveillance data and unsupervised machine learning models.</div>
            </div>
        """, unsafe_allow_html=True)
        st.info("👈 Please upload your CDC PLACES CSV in the sidebar, or switch to 'CDC 2025 Benchmark' to explore immediately.", icon="📁")
        st.stop()

if df_raw is None or df_raw.empty:
    st.error("The selected dataset could not be processed. Please check file format.")
    st.stop()

# --- Strategic Market Lens (Market Sizing: Rate vs Volume) ---
st.sidebar.divider()
st.sidebar.subheader("Strategic Lens")
market_lens_choice = st.sidebar.radio(
    "Optimization Metric",
    ["Prevalence Rate (%)", "Need Volume (Estimated Patients)"],
    index=0,
    help="Prevalence Rate targets highest clinical concentration. Need Volume targets largest total addressable market size."
)
is_volume_mode = ("Volume" in market_lens_choice)
lens_target = 'volume' if is_volume_mode else 'rate'

# --- Global Weights & Filters ---
st.sidebar.divider()
st.sidebar.subheader("Demand Scoring Weights")
weight_prev = st.sidebar.slider("Prevalence / Volume Weight", 0.0, 1.0, 0.4, 0.1)
weight_pop = st.sidebar.slider("Pop 65+ Weight", 0.0, 1.0, 0.3, 0.1)
weight_inc = st.sidebar.slider("Income Weight", 0.0, 1.0, 0.2, 0.1)
weight_dens = st.sidebar.slider("Density Weight", 0.0, 1.0, 0.1, 0.1)

weights = {
    'prevalence': weight_prev,
    'pop65': weight_pop,
    'income': weight_inc,
    'density': weight_dens
}

# Dynamic filter based on active lens
if not is_volume_mode:
    min_filter_val = st.sidebar.slider("Min Prevalence Filter (%)", 0.0, 50.0, 10.0, 1.0)
    df_filtered_source = df_raw[df_raw['Prevalence'] >= min_filter_val]
else:
    min_volume_val = st.sidebar.slider("Min Patient Volume Filter", 0, 50000, 1000, 1000)
    df_filtered_source = df_raw[df_raw.get('Estimated_Patients_In_Need', 0) >= min_volume_val]

st.sidebar.divider()
raw_vs_ai = st.sidebar.toggle("Raw Metrics vs AI Segments", value=False)

st.sidebar.divider()
st.sidebar.subheader("AI Assistant Setup")
api_key = st.sidebar.text_input("Claude API Key", type="password", help="Paste your Anthropic API key to activate the strategic analyst.")

# --- Process Pipeline ---
df_scored = calculate_demand_index(df_filtered_source, weights, target_lens=lens_target)
df_filtered = df_scored.copy()

if df_filtered.empty:
    st.warning("No counties match your current filter criteria.")
    st.stop()

# ML Inference (Unsupervised K-Means & Isolation Forest)
df_final = run_clustering(df_filtered, n_clusters=4)
df_final = run_anomaly_detection(df_final)

# Sorting for Top Markets by County
if is_volume_mode and 'Estimated_Patients_In_Need' in df_final.columns:
    df_top = df_final.sort_values(by="Estimated_Patients_In_Need", ascending=False).drop_duplicates(subset=['State', 'County']).head(50)
else:
    df_top = df_final.sort_values(by="Demand_Index", ascending=False).drop_duplicates(subset=['State', 'County']).head(50)

# --- Apple-Grade Hero Header ---
lens_subtitle = "Volume Focus: Optimized for total addressable patient volume." if is_volume_mode else "Concentration Focus: Optimized for peak tooth-loss disease rates."
st.markdown(f"""
    <div class="hero-banner">
        <div class="hero-eyebrow">COMMERCIAL DECISION PLATFORM · CDC PLACES 2025</div>
        <div class="hero-title">Strategic Network Expansion</div>
        <div class="hero-subtitle">{lens_subtitle} Demographic risk analysis, 2D K-Means clustering, and Isolation Forest anomaly detection.</div>
    </div>
""", unsafe_allow_html=True)

# --- Apple Segmented Tabs ---
tab_overview, tab_ai, tab_recs, tab_chat = st.tabs(["Overview", "AI Insights", "Expansion Targets", "Strategic Assistant"])

# Apple Monochromatic Data Palette (Navy/Steel to Electric Blue)
APPLE_BLUE_SCALE = [
    [0.0, "#0e1626"],
    [0.2, "#14315c"],
    [0.4, "#1d4ed8"],
    [0.6, "#2563eb"],
    [0.8, "#38bdf8"],
    [1.0, "#93c5fd"]
]

with tab_overview:
    # 4 Executive KPI Metric Cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Markets", f"{len(df_final):,}")
    
    if is_volume_mode:
        total_patients = int(df_final['Estimated_Patients_In_Need'].sum()) if 'Estimated_Patients_In_Need' in df_final.columns else 0
        c2.metric("Total In-Need Patients", f"{total_patients:,.0f}")
    else:
        avg_prev = df_final['Prevalence'].mean()
        c2.metric("Mean Prevalence Rate", f"{avg_prev:.1f}%")
        
    top_market = df_top.iloc[0]['County'] if not df_top.empty else "N/A"
    top_state = df_top.iloc[0]['State'] if not df_top.empty and 'State' in df_top.columns else ""
    top_name = f"{top_market}, {top_state}".strip(", ")
    
    if is_volume_mode:
        top_vol = int(df_top.iloc[0].get('Estimated_Patients_In_Need', 0)) if not df_top.empty else 0
        c3.metric("Top Opportunity Market", top_name, f"{top_vol:,} patients")
    else:
        top_score = df_top.iloc[0]['Demand_Index'] if not df_top.empty else 0
        top_rate = df_top.iloc[0]['Prevalence'] if not df_top.empty else 0
        c3.metric("Highest Need Market", top_name, f"{top_rate:.1f}% rate (Score: {top_score:.1f})")
        
    c4.metric("Market Lens", "Patient Volume" if is_volume_mode else "Clinical Rate", "Unsupervised ML Active")

    st.write("")

    col_map, col_bar = st.columns([2, 1])
    
    with col_map:
        st.markdown('<div class="apple-container">', unsafe_allow_html=True)
        st.subheader("Geographic Demand Distribution")
        
        map_metric = 'Estimated_Patients_In_Need' if is_volume_mode else 'Demand_Index'
        map_title = "Estimated Patients in Need" if is_volume_mode else "Demand Index"
        
        if 'FIPS' in df_final.columns:
            agg_dict = {'Demand_Index': 'mean', 'Prevalence': 'mean', 'County': 'first'}
            if 'Estimated_Patients_In_Need' in df_final.columns:
                agg_dict['Estimated_Patients_In_Need'] = 'mean'
                
            df_map = df_final.groupby('FIPS', as_index=False).agg(agg_dict)
            
            hover_cols = ["Prevalence", "Demand_Index"]
            if 'Estimated_Patients_In_Need' in df_map.columns:
                hover_cols.append("Estimated_Patients_In_Need")
                
            fig_map = px.choropleth(
                df_map,
                geojson="https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json",
                locations='FIPS',
                color=map_metric,
                color_continuous_scale=APPLE_BLUE_SCALE,
                scope="usa",
                hover_name="County",
                hover_data=hover_cols,
                template="plotly_dark"
            )
            fig_map.update_geos(
                bgcolor="rgba(0,0,0,0)",
                showcoastlines=True,
                coastlinecolor="rgba(255,255,255,0.12)",
                showland=True,
                landcolor="rgba(20,20,24,0.6)"
            )
            fig_map.update_layout(
                margin={"r":0,"t":0,"l":0,"b":0},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                coloraxis_colorbar=dict(
                    title=dict(text=map_title, font=dict(color="#a1a1a6", size=11)),
                    tickfont=dict(color="#86868b", size=10)
                )
            )
            st.plotly_chart(fig_map, use_container_width=True)
        elif 'State' in df_final.columns:
            df_state = df_final.groupby('State')[map_metric].mean().reset_index()
            fig_map = px.choropleth(
                df_state,
                locations='State',
                locationmode="USA-states",
                color=map_metric,
                scope="usa",
                color_continuous_scale=APPLE_BLUE_SCALE,
                template="plotly_dark"
            )
            fig_map.update_geos(
                bgcolor="rgba(0,0,0,0)",
                showcoastlines=True,
                coastlinecolor="rgba(255,255,255,0.12)",
                showland=True,
                landcolor="rgba(20,20,24,0.6)"
            )
            fig_map.update_layout(
                margin={"r":0,"t":0,"l":0,"b":0},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_map, use_container_width=True)
            
        st.markdown('</div>', unsafe_allow_html=True)

    with col_bar:
        st.markdown('<div class="apple-container">', unsafe_allow_html=True)
        bar_title = "Top Markets by Patient Volume" if is_volume_mode else "Top Markets by Clinical Need"
        st.subheader(bar_title)
        
        x_axis_metric = 'Estimated_Patients_In_Need' if is_volume_mode else 'Demand_Index'
        df_top_plot = df_top.head(10).copy()
        
        fig_bar = px.bar(
            df_top_plot,
            x=x_axis_metric,
            y="County",
            orientation='h',
            color=x_axis_metric,
            color_continuous_scale=APPLE_BLUE_SCALE,
            template="plotly_dark"
        )
        fig_bar.update_layout(
            yaxis={'categoryorder':'total ascending', 'tickfont': dict(color="#a1a1a6")},
            xaxis={'tickfont': dict(color="#86868b")},
            margin={"r":0,"t":25,"l":0,"b":0},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)


with tab_ai:
    if not raw_vs_ai:
        col_c1, col_c2 = st.columns(2)
        
        with col_c1:
            st.markdown('<div class="apple-container">', unsafe_allow_html=True)
            st.subheader("Market Clusters (K-Means)")
            st.caption("Counties segmented using authentic demographic & epidemiological features.")
            
            x_col = "Prevalence"
            if "Median_Income" in df_final.columns:
                y_col = "Median_Income"
            elif "TotalPopulation" in df_final.columns:
                y_col = "TotalPopulation"
            else:
                y_col = "Demand_Index"
            
            if x_col in df_final.columns and y_col in df_final.columns:
                use_log = (y_col == "TotalPopulation")
                
                # Apple clean pastel palette
                apple_palette = ["#38bdf8", "#34d399", "#f59e0b", "#a78bfa"]
                
                fig_cluster = px.scatter(
                    df_final,
                    x=x_col,
                    y=y_col,
                    color="Cluster_Name",
                    hover_name="County",
                    size="Demand_Index",
                    log_y=use_log,
                    color_discrete_sequence=apple_palette,
                    template="plotly_dark"
                )
                fig_cluster.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    margin={"t":10, "b":10},
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1,
                        font=dict(color="#86868b", size=10)
                    )
                )
                st.plotly_chart(fig_cluster, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
                
        with col_c2:
            st.markdown('<div class="apple-container">', unsafe_allow_html=True)
            st.subheader("Market Anomalies (Isolation Forest)")
            st.caption("Unsupervised anomaly detection surfaces statistically unusual markets.")
            
            if 'Anomaly_Score' in df_final.columns and df_final['Is_Anomaly'].sum() > 0:
                df_anom = df_final[df_final['Is_Anomaly']].sort_values(by="Anomaly_Score", ascending=False).head(10)
                
                if not df_anom.empty:
                    fig_anom = px.bar(
                        df_anom,
                        x='Anomaly_Score',
                        y='County',
                        orientation='h',
                        color='Anomaly_Score',
                        color_continuous_scale=APPLE_BLUE_SCALE,
                        template="plotly_dark"
                    )
                    fig_anom.update_layout(
                        yaxis={'categoryorder':'total ascending', 'tickfont': dict(color="#a1a1a6")},
                        xaxis={'tickfont': dict(color="#86868b")},
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        margin={"t":10, "b":10},
                        coloraxis_showscale=False
                    )
                    st.plotly_chart(fig_anom, use_container_width=True)
                else:
                    st.info("No significant statistical outliers detected in this subset.")
            else:
                st.info("Isolation Forest requires multiple numeric features to detect outliers.")
            st.markdown('</div>', unsafe_allow_html=True)
            
        # Cluster Profile Executive Table
        st.markdown('<div class="apple-container">', unsafe_allow_html=True)
        st.subheader("Cluster Profile Breakdown")
        st.caption("Summary characteristics for strategic footprint planning.")
        
        if 'Cluster_Name' in df_final.columns:
            cluster_summary = df_final.groupby('Cluster_Name').agg(
                Counties=('County', 'count'),
                Avg_Prevalence=('Prevalence', lambda s: f"{s.mean():.1f}%"),
                Avg_Population=('TotalPopulation', lambda s: f"{s.mean():,.0f}" if not s.isna().all() else "N/A"),
                Total_Patients_In_Need=('Estimated_Patients_In_Need', lambda s: f"{s.sum():,.0f}" if 'Estimated_Patients_In_Need' in df_final.columns else "N/A")
            ).reset_index()
            st.dataframe(cluster_summary, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.warning("AI Insights are toggled off in the sidebar.")


with tab_recs:
    col_btn, col_export = st.columns([1, 1])
    with col_btn:
        generate = st.button("Generate Strategy Dossier", use_container_width=True)
        
    with col_export:
        # One-click CSV export of top targets
        export_cols = [c for c in ['County', 'State', 'Demand_Index', 'Prevalence', 'Estimated_Patients_In_Need', 'TotalPopulation', 'Cluster_Name', 'Is_Anomaly'] if c in df_final.columns]
        csv_data = df_top[export_cols].to_csv(index=False)
        st.download_button(
            label="Download Expansion Targets (CSV)",
            data=csv_data,
            file_name="dental_expansion_targets.csv",
            mime="text/csv",
            use_container_width=True
        )

    if generate:
        with st.spinner("Compiling Strategic Dossier..."):
            time.sleep(0.4)
            
        st.subheader("Top Priority Expansion Targets")
        top_5 = df_top.head(5)
        
        for idx, row in top_5.iterrows():
            c_name = row['County']
            s_name = row.get('State', '')
            d_score = row.get('Demand_Index', 0)
            in_need = int(row.get('Estimated_Patients_In_Need', 0))
            
            header_text = f"📍 {c_name}, {s_name} — Demand Score: {d_score:.1f}"
            if in_need > 0:
                header_text += f" | ~{in_need:,} In-Need Patients"
                
            with st.expander(header_text, expanded=True):
                r1, r2, r3 = st.columns(3)
                r1.metric("Strategic Segment", row.get('Cluster_Name', 'Standard Tier'))
                
                size = "Flagship Clinic" if d_score > 80 else ("Regional Practice" if d_score > 55 else "Community Clinic")
                r2.metric("Recommended Footprint", size)
                
                is_anomaly = row.get('Is_Anomaly', False)
                r3.metric("Anomaly Flag", "Statistical Outlier" if is_anomaly else "Baseline Market")
                
                st.markdown("**Strategic Rationale:**")
                st.info(get_recommendation_reasoning(row))
    else:
        st.info("Click 'Generate Strategy Dossier' above to view detailed site-by-site expansion briefings.")

    st.divider()
    with st.expander("Explore Full Analyzed Dataset (Interactive Table)"):
        st.dataframe(df_final, use_container_width=True)


with tab_chat:
    st.header("Executive Strategic Assistant")
    st.caption("Interact with your real health data to query geographic patterns and expansion opportunities.")
    
    if not api_key:
        st.warning("Please paste your Claude API Key in the left sidebar to activate the interactive analyst.")
    else:
        st.markdown('<div class="apple-container">', unsafe_allow_html=True)
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = [{"role": "assistant", "content": "Welcome. I am ready to analyze your active dental demand dataset. Which markets or regional trends would you like to explore?"}]
            
        for msg in st.session_state.chat_history:
            st.chat_message(msg["role"]).write(msg["content"])
            
        user_query = st.chat_input("E.g., Which county has the highest patient volume?")
        
        if user_query:
            st.chat_message("user").write(user_query)
            st.session_state.chat_history.append({"role": "user", "content": user_query})
            
            with st.spinner("Analyzing active data..."):
                try:
                    summary = f"Total Markets: {len(df_final)}\nMean Prevalence: {df_final['Prevalence'].mean():.2f}%\n"
                    top_5_summary = df_top.head(5)[['County', 'State', 'Demand_Index', 'Prevalence', 'Estimated_Patients_In_Need', 'Cluster_Name']].to_string()
                    prompt = f"Data Summary:\n{summary}\nTop Demands:\n{top_5_summary}\n\nQuestion:\n{user_query}\n\nProvide a concise executive answer based strictly on this real dataset."
                    
                    client = anthropic.Anthropic(api_key=api_key)
                    response = client.messages.create(
                        model="claude-sonnet-4-6",
                        max_tokens=1000,
                        messages=[{"role": "user", "content": prompt}]
                    )
                    
                    st.chat_message("assistant").write(response.content[0].text)
                    st.session_state.chat_history.append({"role": "assistant", "content": response.content[0].text})
                except Exception as e:
                    st.error(f"Analysis error: {e}")
        st.markdown('</div>', unsafe_allow_html=True)
