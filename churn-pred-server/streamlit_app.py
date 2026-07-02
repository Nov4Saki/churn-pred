import streamlit as st
import pandas as pd
import sqlite3
import os
import requests
import json
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="ChurnGuard Monitoring & Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styles for premium look
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1rem;
        color: #64748B;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.05);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #0F172A;
    }
    .metric-label {
        font-size: 0.875rem;
        color: #64748B;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# Database path helper
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(BASE_DIR, 'churnguard.db')
REGISTRY_PATH = os.path.join(BASE_DIR, 'models', 'registry.json')
FASTAPI_URL = "http://localhost:5000"

def get_db_connection():
    return sqlite3.connect(DATABASE_PATH)

def load_predictions():
    if not os.path.exists(DATABASE_PATH):
        return pd.DataFrame()
    try:
        conn = get_db_connection()
        df = pd.read_sql_query("""
            SELECT customer_id, prediction, probability, risk_level, created_at, batch_id 
            FROM predictions 
            ORDER BY id DESC
        """, conn)
        conn.close()
        return df
    except Exception as e:
        st.error(f"Error loading database: {e}")
        return pd.DataFrame()

def load_registry():
    if os.path.exists(REGISTRY_PATH):
        try:
            with open(REGISTRY_PATH, 'r') as f:
                return json.load(f)
        except Exception:
            pass
    return {"models": []}

# Sidebar
st.sidebar.image("https://img.icons8.com/color/96/shield.png", width=80)
st.sidebar.markdown("<h2 style='margin-top:0;'>ChurnGuard AI</h2>", unsafe_allow_html=True)
st.sidebar.markdown("Monitoring & Retraining Interface")
st.sidebar.divider()

page = st.sidebar.radio("Navigation", ["Dashboard", "Customer Risk Segments", "Model Registry & Retraining"])

df_preds = load_predictions()
registry_data = load_registry()

# Main Header
st.markdown("<h1 class='main-title'>🛡️ ChurnGuard Monitoring</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Real-time churn prediction tracking, risk segmentation, and active model lifecycle management.</p>", unsafe_allow_html=True)

if page == "Dashboard":
    st.header("System Overview")
    
    if df_preds.empty:
        st.warning("No predictions found in the database. Please run batch predictions or initialize the app first.")
    else:
        # Calculate KPI values
        total_preds = len(df_preds)
        high_risk_df = df_preds[df_preds['risk_level'].str.lower() == 'high']
        high_risk_count = len(high_risk_df)
        churn_rate = (df_preds['prediction'].sum() / total_preds) * 100 if total_preds > 0 else 0.0
        
        # Display KPIs in columns
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Total Predictions Served</div>
                <div class='metric-value'>{total_preds:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Predicted Churn Rate</div>
                <div class='metric-value'>{churn_rate:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>High Risk Customers</div>
                <div class='metric-value' style='color:#DC2626;'>{high_risk_count:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            active_model = None
            for m in registry_data.get("models", []):
                if m.get("status") == "deployed":
                    active_model = m
                    break
            model_ver = active_model.get("version", "N/A") if active_model else "v2.0"
            model_algo = active_model.get("algorithm", "XGBoost") if active_model else "XGBoost"
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Active Model version</div>
                <div class='metric-value' style='color:#2563EB;'>{model_ver} ({model_algo})</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Charts section
        col_chart1, col_chart2 = st.columns(2)
        with col_chart1:
            st.subheader("Risk Distribution")
            # Count values
            risk_counts = df_preds['risk_level'].value_counts()
            # standard sort Order: High, Medium, Low
            ordered_risk = pd.Series(dtype=int)
            for r in ['High', 'Medium', 'Low']:
                # handle casing
                matched = [idx for idx in risk_counts.index if idx.lower() == r.lower()]
                if matched:
                    ordered_risk[r] = risk_counts[matched[0]]
                else:
                    ordered_risk[r] = 0
            st.bar_chart(ordered_risk)
            
        with col_chart2:
            st.subheader("Monthly Prediction Trend")
            # Parse dates
            df_preds['created_dt'] = pd.to_datetime(df_preds['created_at'])
            trend_df = df_preds.groupby(df_preds['created_dt'].dt.strftime('%Y-%m-%d')).size()
            st.line_chart(trend_df)
            
        st.subheader("Recent Batches")
        batch_summary = df_preds.groupby('batch_id').agg(
            total_predictions=('customer_id', 'count'),
            churned_count=('prediction', 'sum'),
            latest_run=('created_at', 'max')
        ).reset_index().sort_values(by='latest_run', ascending=False)
        st.dataframe(batch_summary, use_container_width=True)

elif page == "Customer Risk Segments":
    st.header("End User Delivery: Actionable Customer Insights")
    st.markdown("Use this view to analyze customer segments and export high-risk targets for marketing campaigns.")
    
    if df_preds.empty:
        st.warning("No customers available in the database.")
    else:
        # Filtering controls
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            risk_filter = st.multiselect("Filter by Risk Level", options=list(df_preds['risk_level'].unique()), default=["High", "Medium"])
        with col_f2:
            batch_filter = st.selectbox("Filter by Prediction Batch", options=["All"] + list(df_preds['batch_id'].unique()))
            
        filtered_df = df_preds.copy()
        if risk_filter:
            filtered_df = filtered_df[filtered_df['risk_level'].isin(risk_filter)]
        if batch_filter != "All":
            filtered_df = filtered_df[filtered_df['batch_id'] == batch_filter]
            
        st.subheader(f"Filtered Results ({len(filtered_df)} customers)")
        st.dataframe(filtered_df, use_container_width=True)
        
        # Download action for marketing/retention teams
        csv_data = filtered_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export Selected Segment as CSV",
            data=csv_data,
            file_name=f"churn_risk_segment_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            help="Download the filtered customer list for targeted outreach."
        )
        
        # Display insights
        high_risk_only = filtered_df[filtered_df['risk_level'].str.lower() == 'high']
        if not high_risk_only.empty:
            st.info(f"💡 **Retention Action Plan**: Marketing teams should prioritize the {len(high_risk_only)} high-risk customers listed above with retention rewards (e.g. customized data/voice packages or plan discounts).")

elif page == "Model Registry & Retraining":
    st.header("Model Performance & Retraining Pipeline")
    
    # Active Model Card
    active_model = None
    for m in registry_data.get("models", []):
        if m.get("status") == "deployed":
            active_model = m
            break
            
    if active_model:
        st.subheader("Active Model Baseline Metrics")
        col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
        col_m1.metric("Algorithm", active_model.get("algorithm", "XGBoost"))
        col_m2.metric("Accuracy", f"{active_model['metrics'].get('accuracy')}%")
        col_m3.metric("F1 Score", f"{active_model['metrics'].get('f1')}%")
        col_m4.metric("ROC-AUC", f"{active_model['metrics'].get('roc_auc')}")
        col_m5.metric("Last Retrained", active_model.get("lastTrained", "Today"))
    else:
        st.info("No active model registry metadata found. Highlighting fallback metrics.")
        
    st.divider()
    
    # Trigger Retraining Section
    st.subheader("Trigger Monthly Retraining Pipeline")
    st.markdown("Initiate a champion-challenger evaluation. The system evaluates XGBoost, Random Forest, and ANN (MLP), tunes hyperparameters, and only promotes the new model if it beats the current active model.")
    
    col_t1, col_t2, col_t3 = st.columns(3)
    with col_t1:
        algorithm_choice = st.selectbox("Target Algorithm", ["All (Auto-select Best)", "XGBoost", "RandomForest", "ANN"])
        tuning_choice = st.selectbox("Hyperparameter Tuning Method", ["random", "grid", "none"])
    with col_t2:
        iterations = st.slider("Iterations / Estimators (XGB/RF)", min_value=10, max_value=200, value=50, step=10)
        max_depth = st.slider("Max Depth (XGB/RF)", min_value=2, max_value=12, value=5, step=1)
    with col_t3:
        learning_rate = st.slider("Learning Rate (XGB)", min_value=0.01, max_value=0.5, value=0.1, step=0.01)
        st.markdown("<br>", unsafe_allow_html=True)
        retrain_btn = st.button("🚀 Start Retraining Job", use_container_width=True)
        
    if retrain_btn:
        with st.spinner("Submitting retraining job to FastAPI backend..."):
            try:
                payload = {
                    "tuningMethod": tuning_choice,
                    "iterations": iterations,
                    "maxDepth": max_depth,
                    "learningRate": learning_rate
                }
                if algorithm_choice != "All (Auto-select Best)":
                    payload["algorithm"] = algorithm_choice
                    
                resp = requests.post(f"{FASTAPI_URL}/api/start-retraining", json=payload)
                if resp.status_code == 200:
                    st.success("Retraining job queued successfully! You can track the progress under history below.")
                else:
                    st.error(f"Failed to start retraining: {resp.json().get('detail', 'Unknown error')}")
            except Exception as e:
                st.error(f"Error connecting to server: {e}. Is the FastAPI server running?")
                
    st.divider()
    
    # Model History Registry
    st.subheader("Model Registry History")
    models_history = registry_data.get("models", [])
    if not models_history:
        st.warning("No model training history available in the registry.")
    else:
        history_table = []
        for idx, m in enumerate(models_history):
            history_table.append({
                "Version": m.get("version"),
                "Algorithm": m.get("algorithm"),
                "Trained At": m.get("lastTrained"),
                "Duration": m.get("duration"),
                "Accuracy (%)": m["metrics"].get("accuracy"),
                "F1 (%)": m["metrics"].get("f1"),
                "ROC-AUC": m["metrics"].get("roc_auc"),
                "Status": m.get("status")
            })
        st.dataframe(pd.DataFrame(history_table), use_container_width=True)
