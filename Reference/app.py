import os
import pickle
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import tensorflow as tf
from datetime import datetime

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    layout="wide",
    page_title="Pump Diagnostics | Industrial AI Platform",
    page_icon="⚙️",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS FOR PROFESSIONAL STYLING
# ============================================================
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    
    [data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: 600;
    }
    
    h1 {
        color: #1e3a8a;
        font-weight: 700;
        padding-bottom: 10px;
        border-bottom: 3px solid #3b82f6;
    }
    
    h2 {
        color: #1e40af;
        font-weight: 600;
        margin-top: 30px;
    }
    
    h3 {
        color: #1e40af;
        font-weight: 600;
    }
    
    .reportview-container .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    [data-testid="stSidebar"] {
        background-color: #1e293b;
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #e2e8f0;
    }
    
    .stAlert {
        border-radius: 8px;
    }
    
    .stButton>button {
        width: 100%;
        border-radius: 6px;
        font-weight: 600;
    }
    
    [data-testid="stDataFrame"] {
        border-radius: 8px;
    }
    
    .streamlit-expanderHeader {
        font-size: 18px;
        font-weight: 600;
        background-color: #ffffff;
        border-radius: 8px;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        background-color: #e2e8f0;
        border-radius: 8px 8px 0 0;
        font-weight: 600;
        color: #1e293b;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #3b82f6;
        color: white !important;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #cbd5e1;
        color: #0f172a;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# BASE PATHS
# ============================================================
# Get current project folder (where app.py exists)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# models folder inside project
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Sklearn + TF models same folder
SKLEARN_MODEL_DIR = MODEL_DIR
TF_MODEL_DIR = MODEL_DIR
TF_HELPER_DIR = MODEL_DIR
# ============================================================
# FEATURE ORDER (19 FEATURES ONLY)
# ============================================================
FEATURE_ORDER_19 = [
    'Parameter-1', 'Parameter-2', 'Parameter-3',
    'Parameter-4', 'Parameter-5', 'Parameter-6', 'Parameter-7', 'Parameter-8', 'Parameter-9', 'Parameter-10', 'Parameter-11',
    'Parameter-12', 'Parameter-13', 'Parameter-14', 'Parameter-15', 'Parameter-16', 'Parameter-17', 'Parameter-18', 'Parameter-19'
]

LABEL_MAP = {
    0: 'Normal Mode',
    1: 'Seal Failure',
    2: 'Bearing Fault',
    3: 'Shaft Misalignment',
    4: 'Impeller Unbalance',
    5: 'Cavitation'
}

FAULT_SEVERITY = {
    'Normal Mode': 0,
    'Seal Failure': 3,
    'Bearing Fault': 4,
    'Shaft Misalignment': 4,
    'Impeller Unbalance': 3,
    'Cavitation': 5
}

FAULT_COLORS = {
    'Normal Mode': '#10b981',
    'Seal Failure': '#f59e0b',
    'Bearing Fault': '#ef4444',
    'Shaft Misalignment': '#ef4444',
    'Impeller Unbalance': '#f59e0b',
    'Cavitation': '#dc2626'
}

MAINTENANCE_MAP = {
    "Bearing Fault": {
        "action": "Bearing inspection, lubrication, vibration recheck",
        "priority": "High",
        "estimated_time": "4-6 hours",
        "cost_impact": "Medium"
    },
    "Shaft Misalignment": {
        "action": "Laser alignment, coupling check",
        "priority": "High",
        "estimated_time": "6-8 hours",
        "cost_impact": "Medium-High"
    },
    "Impeller Unbalance": {
        "action": "Dynamic balancing, hydraulic inspection",
        "priority": "Medium",
        "estimated_time": "8-10 hours",
        "cost_impact": "High"
    },
    "Cavitation": {
        "action": "Suction pressure check, NPSH review",
        "priority": "Critical",
        "estimated_time": "2-4 hours",
        "cost_impact": "Low-Medium"
    },
    "Seal Failure": {
        "action": "Seal replacement, leakage inspection",
        "priority": "Medium",
        "estimated_time": "3-4 hours",
        "cost_impact": "Low"
    }
}

# ============================================================
# UTILITY FUNCTIONS
# ============================================================
def pump_health_index(df):
    """Calculate comprehensive health index"""
    normal_pct = (df["Predicted_Label"] == 0).mean()
    avg_conf = df["Confidence"].mean()
    
    severity_score = 0
    if len(df) > 0:
        for idx, row in df.iterrows():
            fault = row["Predicted_Fault"]
            severity_score += FAULT_SEVERITY.get(fault, 0)
        severity_score = 1 - (severity_score / (len(df) * 5))
    
    health_score = (0.4 * normal_pct + 0.3 * avg_conf + 0.3 * severity_score)
    return round(health_score * 100, 2)

def get_health_status(health_index):
    """Return status and color based on health index"""
    if health_index >= 85:
        return "Excellent", "#10b981"
    elif health_index >= 70:
        return "Good", "#3b82f6"
    elif health_index >= 50:
        return "Fair", "#f59e0b"
    else:
        return "Critical", "#ef4444"

def parse_time_column(df):
    """Parse Time column and return dataframe with datetime"""
    if 'Time' in df.columns:
        try:
            df['Time'] = pd.to_datetime(df['Time'], format='%d/%m/%Y %H:%M:%S', errors='coerce')
            if df['Time'].isna().any():
                df['Time'] = pd.to_datetime(df['Time'], errors='coerce')
            return df, True
        except:
            return df, False
    return df, False

def create_time_series_plot(df, features, title):
    """Create time series plot for selected features"""
    fig = go.Figure()
    
    for feature in features:
        if feature in df.columns:
            fig.add_trace(go.Scatter(
                x=df['Time'],
                y=df[feature],
                mode='lines',
                name=feature,
                line=dict(width=2)
            ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Time',
        yaxis_title='Value',
        height=500,
        hovermode='x unified',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig

def create_fault_timeline(df):
    """Create timeline showing faults over time"""
    fault_df = df[df['Predicted_Label'] != 0].copy()
    
    if len(fault_df) == 0:
        return None
    
    fig = px.scatter(
        fault_df,
        x='Time',
        y='Predicted_Fault',
        color='Predicted_Fault',
        color_discrete_map=FAULT_COLORS,
        size='Confidence',
        hover_data=['Confidence'],
        title='Fault Detection Timeline'
    )
    
    fig.update_layout(
        height=400,
        yaxis_title='Fault Type',
        xaxis_title='Time'
    )
    
    return fig

@st.cache_resource
def load_sklearn_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_tf_model(model_path, scaler_path, classes_path):
    model = tf.keras.models.load_model(model_path)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    with open(classes_path, "rb") as f:
        classes = pickle.load(f)
    return model, scaler, classes

def validate_csv_format(df):
    """Validate that CSV has the required 19 features"""
    required_features = set(FEATURE_ORDER_19)
    available_features = set(df.columns)
    
    # Check if all required features are present
    missing_features = required_features - available_features
    
    if missing_features:
        raise ValueError(
            f"Missing required features: {', '.join(sorted(missing_features))}. "
            f"Expected columns: Time (optional), {', '.join(FEATURE_ORDER_19)}, Label (optional)"
        )
    
    return True

def predict_df(model, X, model_type, scaler=None, classes=None):
    if model_type == "sklearn":
        probs = model.predict_proba(X)
        preds = model.predict(X)
    else:
        X_scaled = scaler.transform(X)
        probs = model.predict(X_scaled)
        preds = np.argmax(probs, axis=1)
    return preds, probs

# ============================================================
# HEADER & BRANDING
# ============================================================
col1, col2, col3 = st.columns([1, 3, 1])
with col2:
    st.markdown("""
    <div style='text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 10px; margin-bottom: 30px;'>
        <h1 style='color: white; margin: 0; border: none;'>⚙️ INDUSTRIAL PUMP DIAGNOSTICS</h1>
        <p style='color: #e0e7ff; margin: 5px 0 0 0; font-size: 16px;'>AI-Powered Predictive Maintenance Platform</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# SIDEBAR CONFIGURATION
# ============================================================
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")
    
    st.markdown("### 🤖 Model Selection")
    
    model_type = st.selectbox(
        "Model Type",
        ["Sklearn (.pkl)", "TensorFlow (.h5/.keras)"],
        help="Select the type of model to use"
    )
    
    # --------------------------------------------------------
    # LOAD SKLEARN MODEL (XGBOOST)
    # --------------------------------------------------------
    if model_type == "Sklearn (.pkl)":
        model_path_19 = os.path.join(SKLEARN_MODEL_DIR, "param_xgbmodel_19features.pkl")

        if os.path.exists(model_path_19):
            selected_model = "param_xgbmodel_19features.pkl"
            active_model = load_sklearn_model(model_path_19)
            active_model_type = "sklearn"
            tf_scaler = tf_classes = None
            st.success("✅ Loaded: param_xgbmodel_19features.pkl")
        else:
            st.error(f"❌ Not found: {model_path_19}")
            active_model = None

    # --------------------------------------------------------
    # LOAD TENSORFLOW MODEL
    # --------------------------------------------------------
    else:
        model_path_tf19 = os.path.join(TF_MODEL_DIR, "param_tf_19_model.keras")
        scaler_path_tf19 = os.path.join(TF_HELPER_DIR, "param_tf_19_scaler.pkl")
        classes_path_tf19 = os.path.join(TF_HELPER_DIR, "param_tf_19_classes.pkl")
        
        if os.path.exists(model_path_tf19):
            selected_model = "param_tf_19_model.keras"
            active_model, tf_scaler, tf_classes = load_tf_model(
                model_path_tf19,
                scaler_path_tf19,
                classes_path_tf19
            )
            active_model_type = "tensorflow"
            st.success("✅ Loaded: param_tf_19_model.keras")
        else:
            st.error(f"❌ Not found: {model_path_tf19}")
            active_model = None
    
    st.markdown("---")
    
    st.markdown("### 📊 Dashboard Mode")
    comparison_mode = st.radio(
        "Mode",
        ["Single Machine Analysis", "Fleet Comparison"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    st.markdown("### 📋 Session Info")
    st.info(f"""
    **Date:** {datetime.now().strftime('%Y-%m-%d')}  
    **Time:** {datetime.now().strftime('%H:%M:%S')}  
    **Features:** 19 (Parameter-1 → Parameter-19)  
    **Model:** {selected_model if active_model else 'Not loaded'}
    """)

# Check if model loaded
if active_model is None:
    st.error("⚠️ No model loaded. Check models folder inside project.")
    st.stop()


# ============================================================
# FLEET COMPARISON MODE
# ============================================================
if comparison_mode == "Fleet Comparison":
    
    st.markdown("## 📤 Data Upload")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.info("📁 Upload CSV files with 19 features: Parameter-1, Parameter-2, Parameter-3, Parameter-4-Parameter-18, Parameter-5-Parameter-19. Time and Label columns are optional.")
    
    uploaded_files = st.file_uploader(
        "Select CSV files",
        type=["csv"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )
    
    if uploaded_files and len(uploaded_files) >= 2:
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        machine_results = {}
        has_time_data = False
        
        for idx, uploaded in enumerate(uploaded_files):
            progress = (idx + 1) / len(uploaded_files)
            progress_bar.progress(progress)
            status_text.text(f"Processing {uploaded.name}...")
            
            default_name = f"Pump-{idx+1:02d}"
            
            df_raw = pd.read_csv(uploaded)
            df_raw, has_time = parse_time_column(df_raw)
            
            if has_time:
                has_time_data = True
            
            # Validate CSV format
            try:
                validate_csv_format(df_raw)
            except ValueError as e:
                st.error(f"Error in {uploaded.name}: {str(e)}")
                continue
            
            # Extract 19 features
            X = df_raw[FEATURE_ORDER_19]
            
            preds, probs = predict_df(active_model, X, active_model_type, tf_scaler, tf_classes)
            
            df_out = df_raw.copy()
            if "Label" in df_out.columns:
                df_out["Fault"] = df_out["Label"].map(LABEL_MAP)
            
            df_out["Predicted_Label"] = preds
            df_out["Predicted_Fault"] = df_out["Predicted_Label"].map(LABEL_MAP)
            df_out["Confidence"] = probs.max(axis=1)
            
            health = pump_health_index(df_out)
            
            dist = df_out["Predicted_Fault"].value_counts().reset_index()
            dist.columns = ["Fault", "Count"]
            dist["Percentage"] = (dist["Count"] / dist["Count"].sum() * 100).round(2)
            
            machine_results[default_name] = {
                'df': df_out,
                'health': health,
                'dist': dist,
                'avg_confidence': df_out["Confidence"].mean(),
                'total_samples': len(df_out),
                'fault_count': len(df_out[df_out["Predicted_Label"] != 0]),
                'has_time': has_time
            }
        
        progress_bar.empty()
        status_text.empty()
        
        st.success(f"✅ Successfully processed {len(machine_results)} machines with 19-feature format")
        
        if has_time_data:
            st.info("⏰ Time-series data detected! Use 'Time Series Analysis' and 'Combined Analysis' tabs for temporal visualizations.")
        
        # ====================================================
        # TAB NAVIGATION
        # ====================================================
        if has_time_data:
            tab1, tab2, tab3 = st.tabs(["📊 Diagnostic Dashboard", "⏰ Time Series Analysis", "🔄 Combined Analysis"])
        else:
            tab1 = st.container()
            tab2 = None
            tab3 = None
        
        with tab1:
            # EXECUTIVE SUMMARY
            st.markdown("---")
            st.markdown("## 📊 Executive Summary Dashboard")
            
            col1, col2, col3, col4 = st.columns(4)
            
            avg_health = np.mean([r['health'] for r in machine_results.values()])
            total_faults = sum([r['fault_count'] for r in machine_results.values()])
            critical_machines = sum([1 for r in machine_results.values() if r['health'] < 50])
            avg_confidence = np.mean([r['avg_confidence'] for r in machine_results.values()])
            
            with col1:
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 10px; text-align: center;'>
                    <p style='color: white; margin: 0; font-size: 14px;'>Fleet Avg Health</p>
                    <h2 style='color: white; margin: 10px 0; border: none;'>{avg_health:.1f}%</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); padding: 20px; border-radius: 10px; text-align: center;'>
                    <p style='color: white; margin: 0; font-size: 14px;'>Total Faults Detected</p>
                    <h2 style='color: white; margin: 10px 0; border: none;'>{total_faults}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #fa709a 0%, #fee140 100%); padding: 20px; border-radius: 10px; text-align: center;'>
                    <p style='color: white; margin: 0; font-size: 14px;'>Critical Machines</p>
                    <h2 style='color: white; margin: 10px 0; border: none;'>{critical_machines}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); padding: 20px; border-radius: 10px; text-align: center;'>
                    <p style='color: white; margin: 0; font-size: 14px;'>Avg Confidence</p>
                    <h2 style='color: white; margin: 10px 0; border: none;'>{avg_confidence*100:.1f}%</h2>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # FLEET HEALTH OVERVIEW
            st.markdown("## 🏭 Fleet Health Overview")
            
            comparison_data = []
            for machine_name, results in machine_results.items():
                status, color = get_health_status(results['health'])
                comparison_data.append({
                    'Machine': machine_name,
                    'Health Index': results['health'],
                    'Status': status,
                    'Confidence': results['avg_confidence'] * 100,
                    'Faults': results['fault_count'],
                    'Samples': results['total_samples']
                })
            
            comparison_df = pd.DataFrame(comparison_data).sort_values('Health Index', ascending=False)
            
            # Health Index Chart
            fig_health = go.Figure()
            
            colors = [get_health_status(h)[1] for h in comparison_df['Health Index']]
            
            fig_health.add_trace(go.Bar(
                x=comparison_df['Machine'],
                y=comparison_df['Health Index'],
                marker=dict(color=colors, line=dict(color='rgba(0,0,0,0.3)', width=2)),
                text=comparison_df['Health Index'].apply(lambda x: f"{x:.1f}%"),
                textposition='outside',
                hovertemplate='<b>%{x}</b><br>Health: %{y:.1f}%<extra></extra>'
            ))
            
            fig_health.add_hline(y=85, line_dash="dash", line_color="green", annotation_text="Excellent", annotation_position="right")
            fig_health.add_hline(y=70, line_dash="dash", line_color="blue", annotation_text="Good", annotation_position="right")
            fig_health.add_hline(y=50, line_dash="dash", line_color="orange", annotation_text="Critical", annotation_position="right")
            
            fig_health.update_layout(
                title="Fleet Health Index Comparison",
                xaxis_title="Machine ID",
                yaxis_title="Health Index (%)",
                height=400,
                showlegend=False
            )
            
            st.plotly_chart(fig_health, use_container_width=True)
            
            # METRICS TABLE
            st.markdown("### 📋 Detailed Fleet Metrics")
            
            def color_health(val):
                if val >= 85:
                    color = '#10b981'
                elif val >= 70:
                    color = '#3b82f6'
                elif val >= 50:
                    color = '#f59e0b'
                else:
                    color = '#ef4444'
                return f'background-color: {color}; color: white; font-weight: bold'
            
            styled_df = comparison_df.style.applymap(color_health, subset=['Health Index'])
            st.dataframe(styled_df, use_container_width=True, height=300)
            
            # FAULT DISTRIBUTION
            st.markdown("---")
            st.markdown("## 🔍 Fault Distribution Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                all_faults = pd.DataFrame()
                for machine_name, results in machine_results.items():
                    temp = results['dist'].copy()
                    temp['Machine'] = machine_name
                    all_faults = pd.concat([all_faults, temp], ignore_index=True)
                
                fault_summary = all_faults.groupby('Fault')['Count'].sum().reset_index()
                fault_summary = fault_summary.sort_values('Count', ascending=False)
                
                fig_pie = px.pie(
                    fault_summary,
                    values='Count',
                    names='Fault',
                    title='Overall Fault Distribution',
                    color='Fault',
                    color_discrete_map=FAULT_COLORS,
                    hole=0.4
                )
                fig_pie.update_traces(textposition='inside', textinfo='percent+label')
                fig_pie.update_layout(height=400)
                st.plotly_chart(fig_pie, use_container_width=True)
            
            with col2:
                fault_by_machine = all_faults.pivot_table(
                    index='Machine',
                    columns='Fault',
                    values='Count',
                    fill_value=0
                )
                
                fig_stacked = go.Figure()
                for fault in fault_by_machine.columns:
                    fig_stacked.add_trace(go.Bar(
                        name=fault,
                        x=fault_by_machine.index,
                        y=fault_by_machine[fault],
                        marker_color=FAULT_COLORS.get(fault, '#gray')
                    ))
                
                fig_stacked.update_layout(
                    barmode='stack',
                    title='Fault Distribution by Machine',
                    xaxis_title='Machine',
                    yaxis_title='Number of Faults',
                    height=400,
                    legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02)
                )
                st.plotly_chart(fig_stacked, use_container_width=True)
            
            # HEATMAP
            st.markdown("### 🗺️ Fault Intensity Heatmap")
            
            fault_matrix_data = []
            all_fault_types = sorted(list(set(all_faults['Fault'])))
            
            for machine_name in machine_results.keys():
                row_data = [machine_name]
                machine_dist = machine_results[machine_name]['dist']
                dist_dict = dict(zip(machine_dist['Fault'], machine_dist['Percentage']))
                
                for fault in all_fault_types:
                    row_data.append(dist_dict.get(fault, 0))
                
                fault_matrix_data.append(row_data)
            
            fault_matrix_df = pd.DataFrame(fault_matrix_data, columns=['Machine'] + all_fault_types)
            
            fig_heatmap = go.Figure(data=go.Heatmap(
                z=fault_matrix_df.iloc[:, 1:].values,
                x=all_fault_types,
                y=fault_matrix_df['Machine'],
                colorscale='RdYlGn_r',
                text=fault_matrix_df.iloc[:, 1:].values,
                texttemplate='%{text:.1f}%',
                textfont={"size": 10},
                colorbar=dict(title="Percentage (%)")
            ))
            
            fig_heatmap.update_layout(
                title='Fault Percentage Distribution Heatmap',
                xaxis_title='Fault Type',
                yaxis_title='Machine',
                height=400
            )
            
            st.plotly_chart(fig_heatmap, use_container_width=True)
            
            # PERFORMANCE RANKING
            st.markdown("---")
            st.markdown("## 🏆 Performance Ranking & Maintenance Priority")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("### 🥇 Best Performer")
                best = comparison_df.iloc[0]
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #10b981 0%, #059669 100%); padding: 20px; border-radius: 10px;'>
                    <h2 style='color: white; margin: 0; border: none;'>{best['Machine']}</h2>
                    <p style='color: white; margin: 10px 0 0 0; font-size: 24px; font-weight: bold;'>{best['Health Index']:.1f}%</p>
                    <p style='color: #d1fae5; margin: 5px 0 0 0;'>Status: {best['Status']}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown("### ⚠️ Needs Attention")
                worst = comparison_df.iloc[-1]
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%); padding: 20px; border-radius: 10px;'>
                    <h2 style='color: white; margin: 0; border: none;'>{worst['Machine']}</h2>
                    <p style='color: white; margin: 10px 0 0 0; font-size: 24px; font-weight: bold;'>{worst['Health Index']:.1f}%</p>
                    <p style='color: #fecaca; margin: 5px 0 0 0;'>Faults: {int(worst['Faults'])}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown("### 📈 Fleet Average")
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%); padding: 20px; border-radius: 10px;'>
                    <h2 style='color: white; margin: 0; border: none;'>All Machines</h2>
                    <p style='color: white; margin: 10px 0 0 0; font-size: 24px; font-weight: bold;'>{avg_health:.1f}%</p>
                    <p style='color: #bfdbfe; margin: 5px 0 0 0;'>Avg Confidence: {avg_confidence*100:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
            
            # MAINTENANCE PRIORITY
            st.markdown("### 🛠️ Maintenance Priority Queue")
            
            priority_df = comparison_df.copy()
            priority_df = priority_df.sort_values('Health Index')
            
            def get_priority_level(health):
                if health < 50:
                    return "🔴 Critical"
                elif health < 70:
                    return "🟠 High"
                elif health < 85:
                    return "🟡 Medium"
                else:
                    return "🟢 Low"
            
            priority_df['Priority'] = priority_df['Health Index'].apply(get_priority_level)
            priority_df['Estimated Downtime'] = priority_df['Faults'].apply(lambda x: f"{x*2}-{x*3}h" if x > 0 else "0h")
            
            st.dataframe(
                priority_df[['Priority', 'Machine', 'Health Index', 'Faults', 'Status', 'Estimated Downtime']],
                use_container_width=True,
                height=300
            )
            
            # INDIVIDUAL MACHINES
            st.markdown("---")
            st.markdown("## 🔧 Individual Machine Diagnostics")
            
            for machine_name, results in machine_results.items():
                with st.expander(f"📍 {machine_name} - Health: {results['health']:.1f}%", expanded=False):
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Health Index", f"{results['health']:.1f}%", 
                                 delta=f"{results['health'] - avg_health:.1f}% vs fleet avg")
                    with col2:
                        st.metric("Confidence", f"{results['avg_confidence']*100:.1f}%")
                    with col3:
                        st.metric("Total Samples", results['total_samples'])
                    with col4:
                        st.metric("Fault Count", results['fault_count'])
                    
                    col_a, col_b = st.columns(2)
                    
                    with col_a:
                        fig_machine_dist = px.bar(
                            results['dist'],
                            x='Fault',
                            y='Count',
                            color='Fault',
                            color_discrete_map=FAULT_COLORS,
                            title=f'Fault Distribution - {machine_name}'
                        )
                        fig_machine_dist.update_layout(showlegend=False, height=300)
                        st.plotly_chart(fig_machine_dist, use_container_width=True)
                    
                    with col_b:
                        dominant_fault = results['dist'].iloc[0]['Fault']
                        
                        if dominant_fault != 'Normal Mode':
                            maint_info = MAINTENANCE_MAP.get(dominant_fault, {})
                            st.markdown("**🛠️ Maintenance Required**")
                            st.markdown(f"""
                            - **Action:** {maint_info.get('action', 'Inspection needed')}
                            - **Priority:** {maint_info.get('priority', 'Medium')}
                            - **Est. Time:** {maint_info.get('estimated_time', 'TBD')}
                            - **Cost Impact:** {maint_info.get('cost_impact', 'Medium')}
                            """)
                        else:
                            st.success("✅ No immediate maintenance required")
                    
                    st.markdown("**📊 Sample Data Preview**")
                    st.dataframe(results['df'].head(10), use_container_width=True)
            
            # DOWNLOAD SECTION
            st.markdown("---")
            st.markdown("## 📥 Export Reports")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.download_button(
                    "📊 Fleet Summary Report",
                    comparison_df.to_csv(index=False).encode("utf-8"),
                    f"fleet_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    "text/csv",
                    use_container_width=True
                )
            
            with col2:
                combined_df = pd.DataFrame()
                for machine_name, results in machine_results.items():
                    temp_df = results['df'].copy()
                    temp_df['Machine_ID'] = machine_name
                    combined_df = pd.concat([combined_df, temp_df], ignore_index=True)
                
                st.download_button(
                    "📋 Detailed Diagnostics",
                    combined_df.to_csv(index=False).encode("utf-8"),
                    f"detailed_diagnostics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    "text/csv",
                    use_container_width=True
                )
            
            with col3:
                exec_summary = f"""
EXECUTIVE SUMMARY - PUMP FLEET DIAGNOSTICS
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*60}

FLEET OVERVIEW:
- Total Machines Analyzed: {len(machine_results)}
- Fleet Average Health: {avg_health:.1f}%
- Total Faults Detected: {total_faults}
- Critical Machines: {critical_machines}
- Average Confidence: {avg_confidence*100:.1f}%

TOP PERFORMER:
- Machine: {comparison_df.iloc[0]['Machine']}
- Health Index: {comparison_df.iloc[0]['Health Index']:.1f}%
- Status: {comparison_df.iloc[0]['Status']}

REQUIRES IMMEDIATE ATTENTION:
- Machine: {comparison_df.iloc[-1]['Machine']}
- Health Index: {comparison_df.iloc[-1]['Health Index']:.1f}%
- Fault Count: {int(comparison_df.iloc[-1]['Faults'])}

MAINTENANCE PRIORITIES:
"""
                for idx, row in priority_df.iterrows():
                    exec_summary += f"\n{row['Priority']} - {row['Machine']} (Health: {row['Health Index']:.1f}%)"
                
                st.download_button(
                    "📄 Executive Summary",
                    exec_summary.encode("utf-8"),
                    f"executive_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    "text/plain",
                    use_container_width=True
                )
        
        # TIME SERIES TAB
        if tab2 is not None:
            with tab2:
                st.markdown("## ⏰ Time Series Analysis")
                
                selected_machine = st.selectbox(
                    "Select Machine for Time Series Analysis",
                    list(machine_results.keys())
                )
                
                machine_data = machine_results[selected_machine]
                
                if not machine_data['has_time']:
                    st.warning(f"⚠️ No time data available for {selected_machine}")
                else:
                    df_time = machine_data['df']
                    
                    st.markdown(f"### 📈 Sensor Data Over Time - {selected_machine}")
                    
                    # Feature selection for 19 features
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        show_basic = st.checkbox("Basic Features (Parameter-1, Parameter-2, Parameter-3)", value=True, key="fleet_basic")
                    with col2:
                        show_freq = st.checkbox("ABC Features (Parameter-4-Parameter-18)", key="fleet_freq_1")
                    with col3:
                        show_mag = st.checkbox("XYZ Features (Parameter-5-Parameter-19)", key="fleet_mag_1")
                    
                    # Basic Features Plot
                    if show_basic:
                        basic_features = [f for f in ['Parameter-1', 'Parameter-2', 'Parameter-3'] if f in df_time.columns]
                        if basic_features:
                            fig_basic = create_time_series_plot(df_time, basic_features, "Basic Features Over Time")
                            st.plotly_chart(fig_basic, use_container_width=True)
                    
                    # ABC Features
                    if show_freq:
                        st.markdown("**ABC Features**")
    
                        freq_features = [
                            "Parameter-4","Parameter-6","Parameter-8","Parameter-10",
                            "Parameter-12","Parameter-14","Parameter-16","Parameter-18"
                        ]
                        
                        available_f = [f for f in freq_features if f in df_time.columns]
                        
                        if available_f:
                            selected_f = st.multiselect(
                                "Select ABC features",
                                available_f,
                                default=available_f[:4],
                                key="fleet_freq_2"
                            )
                            
                            if selected_f:
                                fig_f = create_time_series_plot(df_time, selected_f, "ABC Features Over Time")
                                st.plotly_chart(fig_f, use_container_width=True)
                    
                    # XYZ Features
                    if show_mag:
                        st.markdown("**XYZ Features**")
    
                        mag_features = [
                            "Parameter-5","Parameter-7","Parameter-9","Parameter-11",
                            "Parameter-13","Parameter-15","Parameter-17","Parameter-19"
                        ]
                        
                        available_m = [f for f in mag_features if f in df_time.columns]
                        
                        if available_m:
                            selected_m = st.multiselect(
                                "Select XYZ features",
                                available_m,
                                default=available_m[:4],
                                key="fleet_mag_2"
                            )
                            
                            if selected_m:
                                fig_m = create_time_series_plot(df_time, selected_m, "XYZ Features Over Time")
                                st.plotly_chart(fig_m, use_container_width=True)
                    
                    # Common visualizations
                    st.markdown("---")
                    st.markdown("#### 🔴 Fault Detection Timeline")
                    
                    fig_timeline = create_fault_timeline(df_time)
                    if fig_timeline:
                        st.plotly_chart(fig_timeline, use_container_width=True)
                    else:
                        st.success("✅ No faults detected during this time period!")
                    
                    st.markdown("#### 📊 Prediction Confidence Over Time")
                    fig_conf_time = go.Figure()
                    fig_conf_time.add_trace(go.Scatter(
                        x=df_time['Time'],
                        y=df_time['Confidence'],
                        mode='lines',
                        fill='tozeroy',
                        line=dict(color='#3b82f6', width=2),
                        name='Confidence'
                    ))
                    fig_conf_time.add_hline(y=0.85, line_dash="dash", line_color="green", 
                                           annotation_text="High Confidence", annotation_position="right")
                    fig_conf_time.update_layout(
                        title="Model Confidence Over Time",
                        xaxis_title="Time",
                        yaxis_title="Confidence",
                        height=400
                    )
                    st.plotly_chart(fig_conf_time, use_container_width=True)
                    
                    st.markdown("---")
                    st.markdown("#### 🎯 Custom Feature Selection")
                    
                    all_numeric_cols = df_time.select_dtypes(include=[np.number]).columns.tolist()
                    all_numeric_cols = [c for c in all_numeric_cols if c not in ['Predicted_Label', 'Confidence', 'Label']]
                    
                    selected_custom = st.multiselect(
                        "Select any features to plot together",
                        all_numeric_cols,
                        default=[],
                        key="fleet_custom_select",
                        help="Choose multiple features to visualize on the same plot"
                    )
                    
                    if selected_custom:
                        fig_custom = create_time_series_plot(df_time, selected_custom, "Custom Feature Selection Over Time")
                        st.plotly_chart(fig_custom, use_container_width=True)
        
        # COMBINED ANALYSIS TAB
        if tab3 is not None:
            with tab3:
                st.markdown("## 🔄 Combined Multi-Machine Analysis")
                st.info("📊 Compare sensor patterns across multiple machines to identify performance differences and anomalies.")
                
                machines_with_time = [name for name, data in machine_results.items() if data['has_time']]
                
                if len(machines_with_time) < 2:
                    st.warning("⚠️ At least 2 machines with time data are required for combined analysis.")
                else:
                    st.markdown("### 🎯 Select Machines to Compare")
                    
                    selected_machines = st.multiselect(
                        "Choose machines for comparison",
                        machines_with_time,
                        default=machines_with_time[:min(3, len(machines_with_time))],
                        help="Select 2-5 machines to compare their sensor patterns"
                    )
                    
                    if len(selected_machines) >= 2:
                        st.markdown(f"**Comparing: {', '.join(selected_machines)}**")
                        
                        colors_map = ['#3b82f6', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6']
                        
                        st.markdown("---")
                        st.markdown("### 📈 Select Features to Compare")
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            compare_basic = st.checkbox("Basic Features", value=True, key="compare_basic")
                        with col2:
                            compare_freq = st.checkbox("ABC (F)", key="compare_freq")
                        with col3:
                            compare_mag = st.checkbox("XYZ (M)", key="compare_mag")
                        
                        # Basic Features Comparison
                        if compare_basic:
                            st.markdown("#### 📊 Basic Features Comparison")
                            
                            basic_feats = ['Parameter-1', 'Parameter-2', 'Parameter-3']
                            available_basic = [f for f in basic_feats if f in machine_results[selected_machines[0]]['df'].columns]
                            
                            if available_basic:
                                for feat in available_basic:
                                    fig_comp = go.Figure()
                                    
                                    for idx, machine in enumerate(selected_machines):
                                        df_machine = machine_results[machine]['df']
                                        color = colors_map[idx % len(colors_map)]
                                        
                                        if feat in df_machine.columns:
                                            fig_comp.add_trace(go.Scatter(
                                                x=df_machine['Time'],
                                                y=df_machine[feat],
                                                name=machine,
                                                line=dict(color=color, width=2),
                                                mode='lines'
                                            ))
                                    
                                    fig_comp.update_layout(
                                        height=400,
                                        title=f"{feat} - Multi-Machine Comparison",
                                        xaxis_title="Time",
                                        yaxis_title=feat,
                                        hovermode='x unified'
                                    )
                                    st.plotly_chart(fig_comp, use_container_width=True)
                        
                        # ================= ABC Comparison =================
                        if compare_freq:
                            st.markdown("---")
                            st.markdown("#### 📊 ABC Features Comparison")
                            
                            freq_list = [
                                "Parameter-4","Parameter-6","Parameter-8","Parameter-10",
                                "Parameter-12","Parameter-14","Parameter-16","Parameter-18"
                            ]

                            selected_freq_feat = st.selectbox(
                                "Select ABC feature to compare",
                                freq_list,
                                key="freq_compare_select"
                            )
                            
                            fig_freq_comp = go.Figure()
                            
                            for idx, machine in enumerate(selected_machines):
                                df_machine = machine_results[machine]['df']
                                color = colors_map[idx % len(colors_map)]
                                
                                if selected_freq_feat in df_machine.columns:
                                    fig_freq_comp.add_trace(go.Scatter(
                                        x=df_machine['Time'],
                                        y=df_machine[selected_freq_feat],
                                        name=machine,
                                        line=dict(color=color, width=2)
                                    ))
                            
                            fig_freq_comp.update_layout(
                                height=500,
                                title=f"{selected_freq_feat} - Multi-Machine Comparison",
                                xaxis_title="Time",
                                yaxis_title=selected_freq_feat,
                                hovermode='x unified'
                            )
                            st.plotly_chart(fig_freq_comp, use_container_width=True)


                        # ================= XYZ Comparison =================
                        if compare_mag:
                            st.markdown("---")
                            st.markdown("#### 📊 XYZ Features Comparison")
                            
                            mag_list = [
                                "Parameter-5","Parameter-7","Parameter-9","Parameter-11",
                                "Parameter-13","Parameter-15","Parameter-17","Parameter-19"
                            ]
                            
                            selected_mag_feat = st.selectbox(
                                "Select XYZ feature to compare",
                                mag_list,
                                key="mag_compare_select"
                            )
                            
                            fig_mag_comp = go.Figure()
                            
                            for idx, machine in enumerate(selected_machines):
                                df_machine = machine_results[machine]['df']
                                color = colors_map[idx % len(colors_map)]
                                
                                if selected_mag_feat in df_machine.columns:
                                    fig_mag_comp.add_trace(go.Scatter(
                                        x=df_machine['Time'],
                                        y=df_machine[selected_mag_feat],
                                        name=machine,
                                        line=dict(color=color, width=2)
                                    ))
                            
                            fig_mag_comp.update_layout(
                                height=500,
                                title=f"{selected_mag_feat} - Multi-Machine Comparison",
                                xaxis_title="Time",
                                yaxis_title=selected_mag_feat,
                                hovermode='x unified'
                            )
                            st.plotly_chart(fig_mag_comp, use_container_width=True)

                            
                        # Custom Feature Comparison
                        st.markdown("---")
                        st.markdown("#### 🎯 Custom Feature Comparison")
                        
                        common_features = None
                        for machine in selected_machines:
                            df_m = machine_results[machine]['df']
                            numeric_cols = df_m.select_dtypes(include=[np.number]).columns.tolist()
                            numeric_cols = [c for c in numeric_cols if c not in ['Predicted_Label', 'Confidence', 'Label']]
                            
                            if common_features is None:
                                common_features = set(numeric_cols)
                            else:
                                common_features = common_features.intersection(set(numeric_cols))
                        
                        common_features = sorted(list(common_features))
                        
                        if common_features:
                            selected_feature = st.selectbox(
                                "Select a feature to compare across machines",
                                common_features,
                                key="combined_feature_select"
                            )
                            
                            fig_custom_compare = go.Figure()
                            
                            for idx, machine in enumerate(selected_machines):
                                df_machine = machine_results[machine]['df']
                                color = colors_map[idx % len(colors_map)]
                                
                                fig_custom_compare.add_trace(
                                    go.Scatter(
                                        x=df_machine['Time'],
                                        y=df_machine[selected_feature],
                                        name=machine,
                                        line=dict(color=color, width=2),
                                        mode='lines'
                                    )
                                )
                            
                            fig_custom_compare.update_layout(
                                height=500,
                                title=f"{selected_feature} - Multi-Machine Comparison",
                                xaxis_title="Time",
                                yaxis_title=selected_feature,
                                hovermode='x unified'
                            )
                            
                            st.plotly_chart(fig_custom_compare, use_container_width=True)
                            
                            # Statistics
                            st.markdown(f"**📊 {selected_feature} Statistics**")
                            feature_stats = []
                            for machine in selected_machines:
                                df_m = machine_results[machine]['df']
                                feature_stats.append({
                                    'Machine': machine,
                                    'Mean': df_m[selected_feature].mean(),
                                    'Std Dev': df_m[selected_feature].std(),
                                    'Min': df_m[selected_feature].min(),
                                    'Max': df_m[selected_feature].max()
                                })
                            
                            stats_df = pd.DataFrame(feature_stats)
                            st.dataframe(stats_df, use_container_width=True)
                        
                        # Health Comparison
                        st.markdown("---")
                        st.markdown("### 💊 Health Indicators Comparison")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.markdown("**Confidence Over Time**")
                            fig_conf_compare = go.Figure()
                            
                            for idx, machine in enumerate(selected_machines):
                                df_machine = machine_results[machine]['df']
                                color = colors_map[idx % len(colors_map)]
                                
                                fig_conf_compare.add_trace(
                                    go.Scatter(
                                        x=df_machine['Time'],
                                        y=df_machine['Confidence'],
                                        name=machine,
                                        line=dict(color=color, width=2)
                                    )
                                )
                            
                            fig_conf_compare.add_hline(y=0.85, line_dash="dash", line_color="green", annotation_text="High Confidence")
                            fig_conf_compare.update_layout(height=400, xaxis_title="Time", yaxis_title="Confidence", hovermode='x unified')
                            st.plotly_chart(fig_conf_compare, use_container_width=True)
                        
                        with col2:
                            st.markdown("**Fault Count Comparison**")
                            
                            fault_timeline_data = []
                            for machine in selected_machines:
                                df_machine = machine_results[machine]['df']
                                fault_timeline_data.append({
                                    'Machine': machine,
                                    'Total Faults': (df_machine['Predicted_Label'] != 0).sum(),
                                    'Fault Rate (%)': ((df_machine['Predicted_Label'] != 0).sum() / len(df_machine) * 100)
                                })
                            
                            fault_comparison_df = pd.DataFrame(fault_timeline_data)
                            
                            fig_fault_bar = px.bar(
                                fault_comparison_df,
                                x='Machine',
                                y='Total Faults',
                                color='Machine',
                                text='Total Faults',
                                title="Total Faults Detected"
                            )
                            fig_fault_bar.update_traces(textposition='outside')
                            fig_fault_bar.update_layout(showlegend=False, height=400)
                            st.plotly_chart(fig_fault_bar, use_container_width=True)
                        
                        # Radar Chart
                        st.markdown("---")
                        st.markdown("### 🔬 Performance Radar Comparison")
                        
                        deviation_metrics = []
                        for machine in selected_machines:
                            df_m = machine_results[machine]['df']
                            
                            deviation_metrics.append({
                                'Machine': machine,
                                'Health Index': machine_results[machine]['health'],
                                'Avg Confidence': machine_results[machine]['avg_confidence'] * 100,
                                'Normal %': (df_m['Predicted_Label'] == 0).mean() * 100
                            })
                        
                        deviation_df = pd.DataFrame(deviation_metrics)
                        
                        fig_radar = go.Figure()
                        categories = ['Health Index', 'Avg Confidence', 'Normal %']
                        
                        for idx, machine in enumerate(selected_machines):
                            machine_data = deviation_df[deviation_df['Machine'] == machine].iloc[0]
                            color = colors_map[idx % len(colors_map)]
                            
                            fig_radar.add_trace(go.Scatterpolar(
                                r=[machine_data['Health Index'], machine_data['Avg Confidence'], machine_data['Normal %']],
                                theta=categories,
                                fill='toself',
                                name=machine,
                                line=dict(color=color)
                            ))
                        
                        fig_radar.update_layout(
                            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                            showlegend=True,
                            title="Machine Performance Radar Comparison",
                            height=500
                        )
                        st.plotly_chart(fig_radar, use_container_width=True)
                        
                        st.markdown("**📋 Comparative Summary**")
                        st.dataframe(deviation_df, use_container_width=True)
                    
                    else:
                        st.warning("Please select at least 2 machines for comparison.")

# ============================================================
# SINGLE MACHINE MODE
# ============================================================
else:
    st.markdown("## 🔍 Single Machine Analysis")
    
    uploaded = st.file_uploader("Upload machine sensor data (CSV)", type=["csv"])
    
    if uploaded:
        df_raw = pd.read_csv(uploaded)
        df_raw, has_time = parse_time_column(df_raw)
        
        col1, col2 = st.columns([3, 1])
        with col1:
            st.info(f"📁 Loaded: **{uploaded.name}** | Rows: {len(df_raw):,}")
            if has_time:
                st.success("⏰ Time-series data detected!")
        with col2:
            machine_id = st.text_input("Machine ID", value="PUMP-01")
        
        # Validate CSV format
        try:
            validate_csv_format(df_raw)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        
        # Extract 19 features
        X = df_raw[FEATURE_ORDER_19]
        
        preds, probs = predict_df(active_model, X, active_model_type, tf_scaler, tf_classes)
        
        df_out = df_raw.copy()
        if "Label" in df_out.columns:
            df_out["Fault"] = df_out["Label"].map(LABEL_MAP)
        
        df_out["Predicted_Label"] = preds
        df_out["Predicted_Fault"] = df_out["Predicted_Label"].map(LABEL_MAP)
        df_out["Confidence"] = probs.max(axis=1)
        
        health = pump_health_index(df_out)
        status, status_color = get_health_status(health)
        
        # TAB NAVIGATION
        if has_time:
            tab1, tab2 = st.tabs(["📊 Diagnostic Dashboard", "⏰ Time Series Analysis"])
        else:
            tab1 = st.container()
            tab2 = None
        
        with tab1:
            st.markdown("---")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown(f"""
                <div style='background: {status_color}; padding: 20px; border-radius: 10px; text-align: center;'>
                    <p style='color: white; margin: 0; font-size: 14px;'>Health Index</p>
                    <h2 style='color: white; margin: 10px 0; border: none;'>{health:.1f}%</h2>
                    <p style='color: rgba(255,255,255,0.8); margin: 0; font-size: 12px;'>{status}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                avg_conf = df_out["Confidence"].mean()
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%); padding: 20px; border-radius: 10px; text-align: center;'>
                    <p style='color: white; margin: 0; font-size: 14px;'>Avg Confidence</p>
                    <h2 style='color: white; margin: 10px 0; border: none;'>{avg_conf*100:.1f}%</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                fault_count = len(df_out[df_out["Predicted_Label"] != 0])
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); padding: 20px; border-radius: 10px; text-align: center;'>
                    <p style='color: white; margin: 0; font-size: 14px;'>Faults Detected</p>
                    <h2 style='color: white; margin: 10px 0; border: none;'>{fault_count}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%); padding: 20px; border-radius: 10px; text-align: center;'>
                    <p style='color: white; margin: 0; font-size: 14px;'>Total Samples</p>
                    <h2 style='color: white; margin: 10px 0; border: none;'>{len(df_out):,}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            st.markdown("## 📊 Fault Distribution Analysis")
            
            dist = df_out["Predicted_Fault"].value_counts().reset_index()
            dist.columns = ["Fault", "Count"]
            dist["Percentage"] = (dist["Count"] / dist["Count"].sum() * 100).round(2)
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig_bar = px.bar(dist, x='Fault', y='Count', color='Fault', color_discrete_map=FAULT_COLORS, text='Percentage')
                fig_bar.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
                fig_bar.update_layout(showlegend=False, height=400, title='Fault Type Distribution')
                st.plotly_chart(fig_bar, use_container_width=True)
            
            with col2:
                fig_pie = px.pie(dist, values='Count', names='Fault', color='Fault', color_discrete_map=FAULT_COLORS, hole=0.5)
                fig_pie.update_traces(textposition='inside', textinfo='percent+label')
                fig_pie.update_layout(height=400, title='Fault Proportion')
                st.plotly_chart(fig_pie, use_container_width=True)
            
            st.markdown("## 📈 Confidence Distribution")
            fig_conf_hist = px.histogram(df_out, x='Confidence', nbins=50, title='Prediction Confidence Distribution', 
                                        labels={'Confidence': 'Confidence Score'}, color_discrete_sequence=['#3b82f6'])
            fig_conf_hist.update_layout(height=300)
            st.plotly_chart(fig_conf_hist, use_container_width=True)
            
            st.markdown("---")
            st.markdown("## 🛠️ Maintenance Recommendations")
            
            dominant_fault = dist.iloc[0]['Fault']
            
            if dominant_fault != 'Normal Mode':
                maint_info = MAINTENANCE_MAP.get(dominant_fault, {})
                col1, col2 = st.columns(2)
                
                with col1:
                    st.error(f"**⚠️ Dominant Fault: {dominant_fault}**")
                    st.markdown(f"""
                    **Recommended Actions:**  
                    - {maint_info.get('action', 'General inspection required')}
                    
                    **Priority:** {maint_info.get('priority', 'Medium')}  
                    **Est. Time:** {maint_info.get('estimated_time', 'TBD')}  
                    **Cost Impact:** {maint_info.get('cost_impact', 'Medium')}
                    """)
                
                with col2:
                    st.warning("**📋 Action Checklist:**")
                    st.markdown("""
                    - [ ] Schedule maintenance window
                    - [ ] Prepare replacement parts
                    - [ ] Assign qualified technician
                    - [ ] Document findings
                    - [ ] Update maintenance log
                    - [ ] Re-test after intervention
                    """)
            else:
                st.success("✅ **Machine Operating Normally**")
            
            st.markdown("---")
            st.markdown("## 📋 Detailed Predictions")
            st.dataframe(df_out.head(100), use_container_width=True, height=400)
        
        # TIME SERIES TAB
        if tab2 is not None:
            with tab2:
                st.markdown("## ⏰ Time Series Analysis")
                st.markdown(f"### 📈 Sensor Data Over Time - {machine_id}")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    show_basic = st.checkbox("Basic Features", value=True, key="single_basic")
                with col2:
                    show_freq = st.checkbox("ABC", key="single_freq")
                with col3:
                    show_mag = st.checkbox("XYZ", key="single_mag")
                
                # BASIC
                if show_basic:
                    basic_features = ["Parameter-1","Parameter-2","Parameter-3"]
                    available_basic = [f for f in basic_features if f in df_out.columns]
                    
                    if available_basic:
                        fig = create_time_series_plot(df_out, available_basic, "Basic Features Over Time")
                        st.plotly_chart(fig, use_container_width=True)
                
                # ABC
                if show_freq:
                    freq_features = [
                        "Parameter-4","Parameter-6","Parameter-8","Parameter-10",
                        "Parameter-12","Parameter-14","Parameter-16","Parameter-18"
                    ]
                    
                    available_f = [f for f in freq_features if f in df_out.columns]
                    
                    if available_f:
                        selected_f = st.multiselect(
                            "Select ABC features",
                            available_f,
                            default=available_f[:4],
                            key="single_freq_select"
                        )
                        
                        if selected_f:
                            fig = create_time_series_plot(df_out, selected_f, "ABC Features Over Time")
                            st.plotly_chart(fig, use_container_width=True)
                
                # XYZ
                if show_mag:
                    mag_features = [
                        "Parameter-5","Parameter-7","Parameter-9","Parameter-11",
                        "Parameter-13","Parameter-15","Parameter-17","Parameter-19"
                    ]
                    
                    available_m = [f for f in mag_features if f in df_out.columns]
                    
                    if available_m:
                        selected_m = st.multiselect(
                            "Select XYZ features",
                            available_m,
                            default=available_m[:4],
                            key="single_mag_select"
                        )
                        
                        if selected_m:
                            fig = create_time_series_plot(df_out, selected_m, "XYZ Features Over Time")
                            st.plotly_chart(fig, use_container_width=True)
                
                # Common visualizations
                st.markdown("---")
                st.markdown("#### 🔴 Fault Detection Timeline")
                fig_timeline = create_fault_timeline(df_out)
                if fig_timeline:
                    st.plotly_chart(fig_timeline, use_container_width=True)
                else:
                    st.success("✅ No faults detected!")
                
                st.markdown("#### 📊 Confidence Over Time")
                fig_conf = go.Figure()
                fig_conf.add_trace(go.Scatter(
                    x=df_out['Time'],
                    y=df_out['Confidence'],
                    mode='lines',
                    fill='tozeroy',
                    line=dict(color='#3b82f6', width=2)
                ))
                fig_conf.add_hline(y=0.85, line_dash="dash", line_color="green", annotation_text="High Confidence")
                fig_conf.update_layout(title="Confidence Over Time", xaxis_title="Time", yaxis_title="Confidence", height=400)
                st.plotly_chart(fig_conf, use_container_width=True)
                
                st.markdown("---")
                st.markdown("#### 🎯 Custom Feature Selection")
                all_numeric = df_out.select_dtypes(include=[np.number]).columns.tolist()
                all_numeric = [c for c in all_numeric if c not in ['Predicted_Label', 'Confidence', 'Label']]
                selected_custom = st.multiselect("Select features to plot", all_numeric, default=[], key="single_custom")
                if selected_custom:
                    fig = create_time_series_plot(df_out, selected_custom, "Custom Features Over Time")
                    st.plotly_chart(fig, use_container_width=True)
        
        # Download
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        with col2:
            st.download_button(
                "📥 Download Full Report",
                df_out.to_csv(index=False).encode("utf-8"),
                f"{machine_id}_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "text/csv",
                use_container_width=True
            )

# FOOTER
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #64748b; padding: 20px;'>
    <p><strong>Industrial Pump Diagnostics Platform</strong> | Powered by AI & Machine Learning</p>
    <p style='font-size: 12px;'>© 2024 Predictive Maintenance Division | Confidential</p>
</div>
""", unsafe_allow_html=True)
