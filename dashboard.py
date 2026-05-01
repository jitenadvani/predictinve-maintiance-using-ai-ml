import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import base64
from pandas.io.formats.style import Styler
from plotly.subplots import make_subplots
from datetime import datetime
import json
from pathlib import Path

from src.config import ensure_user_directories, get_user_data_dir
from src.inference import run_inference
from src.model_registry import build_model_registry
from src.storage import list_datasets
from src.training import list_artifacts, load_artifact
from src.txt_converter import filter_time_window, parse_vibration_text, reorder_columns_19, to_datetime_series

DISPLAY_DECIMALS = 2


def round_display_df(df: pd.DataFrame, decimals: int = DISPLAY_DECIMALS) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame) or df.empty:
        return df
    out = df.copy()
    numeric_cols = out.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        out[numeric_cols] = out[numeric_cols].round(decimals)
    return out


def round_display_styler(styler: Styler, decimals: int = DISPLAY_DECIMALS) -> Styler:
    try:
        base_df = styler.data
        if isinstance(base_df, pd.DataFrame):
            numeric_cols = base_df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols):
                fmt = {col: f"{{:.{decimals}f}}" for col in numeric_cols}
                return styler.format(fmt)
    except Exception:
        return styler
    return styler


_orig_st_dataframe = st.dataframe
_orig_st_table = st.table


def _st_dataframe_rounded(data, *args, **kwargs):
    if isinstance(data, pd.DataFrame):
        data = round_display_df(data)
    elif isinstance(data, Styler):
        data = round_display_styler(data)
    return _orig_st_dataframe(data, *args, **kwargs)


def _st_table_rounded(data, *args, **kwargs):
    if isinstance(data, pd.DataFrame):
        data = round_display_df(data)
    elif isinstance(data, Styler):
        data = round_display_styler(data)
    return _orig_st_table(data, *args, **kwargs)


st.dataframe = _st_dataframe_rounded
st.table = _st_table_rounded

if not st.session_state.get("_dashboard_embedded_mode", False):
    st.set_page_config(
        layout="wide",
        page_title="Pump Diagnostics | Industrial AI Platform",
        page_icon="",
        initial_sidebar_state="expanded"
    )

# ============================================================
# GLOBAL DARK CSS (ONE PLACE ONLY)
# ============================================================
st.markdown("""
<style>

/* FORCE DARK BACKGROUND */
section.main, section.main > div {
    background-color: #0f172a !important;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background-color: #020617;
}

/* HEADINGS */
h1, h2, h3 {
    color: #93c5fd;
}

/* LOGIN WRAPPER (FIX VIEW ISSUE) */
.login-wrapper {
    max-width: 900px;
    margin: auto;
}

/* LOGIN CARD */
.login-card {
    background-color: #020617;
    padding: 40px;
    border-radius: 15px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.5);
}

/* LOGIN TEXT */
.login-title {
    color: #93c5fd;
}

.login-subtitle {
    color: #94a3b8;
}

/* BUTTON */
.stButton > button {
    background-color: #2563eb;
    color: white;
    font-weight: 600;
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)

# Responsive adjustments for smaller screens.
st.markdown(
    """
    <style>
    @media (max-width: 1366px) {
        .stApp [data-testid="block-container"] {
            padding-left: 0.7rem;
            padding-right: 0.7rem;
            padding-top: 0.5rem;
        }
        .stApp [data-testid="stHorizontalBlock"] {
            gap: 0.35rem !important;
        }
        .stApp [data-testid="stMetric"] {
            padding: 0.35rem 0.45rem !important;
        }
    }
    @media (max-width: 1100px) {
        .stApp [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
        }
        .stApp [data-testid="column"] {
            flex: 1 1 100% !important;
            min-width: 100% !important;
            width: 100% !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================
if 'pump_names' not in st.session_state:
    st.session_state.pump_names = {}
if "alert_mode_enabled" not in st.session_state:
    st.session_state.alert_mode_enabled = True
if "alert_visual_enabled" not in st.session_state:
    st.session_state.alert_visual_enabled = True
if "alert_sound_enabled" not in st.session_state:
    st.session_state.alert_sound_enabled = True

# ============================================================
# USER CONTEXT (LOGIN HANDLED BY MAIN APP)
# ============================================================
def resolve_current_user() -> str:
    auth_user = st.session_state.get("auth_user")
    if isinstance(auth_user, dict):
        login_id = str(auth_user.get("login_id", "")).strip()
        if login_id:
            return login_id
    username = str(st.session_state.get("username", "")).strip()
    if username:
        return username
    return "local_user"


current_user = resolve_current_user()
st.session_state.username = current_user
ensure_user_directories(current_user)


def dashboard_pref_file(user_id: str) -> Path:
    # Primary shared prefs file used by main app and embedded dashboard.
    return get_user_data_dir(user_id) / "dashboard_prefs.json"


def legacy_dashboard_pref_file(user_id: str) -> Path:
    # Backward-compat file from older dashboard versions.
    return get_user_data_dir(user_id) / "dashboard_model_prefs.json"


def load_dashboard_prefs(user_id: str) -> dict:
    primary = dashboard_pref_file(user_id)
    legacy = legacy_dashboard_pref_file(user_id)
    pinned: list[str] = []
    seen: set[str] = set()

    for pref in [primary, legacy]:
        if not pref.exists():
            continue
        try:
            data = json.loads(pref.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            for p in data.get("pinned_artifacts", []) or []:
                p_str = str(p)
                if p_str and p_str not in seen:
                    seen.add(p_str)
                    pinned.append(p_str)
        except Exception:
            continue

    return {"pinned_artifacts": pinned}


def save_dashboard_prefs(user_id: str, prefs: dict) -> None:
    primary = dashboard_pref_file(user_id)
    legacy = legacy_dashboard_pref_file(user_id)
    primary.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(prefs, indent=2)
    primary.write_text(content, encoding="utf-8")
    # Write legacy too so older fallback/native paths stay in sync.
    legacy.write_text(content, encoding="utf-8")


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
    
    .reportview-container .main .block-container,
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        min-height: calc(100vh - 72px);
        display: flex;
        flex-direction: column;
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
    
    .ops-static-footer {
        margin-top: auto;
        padding: 12px 14px;
        border: 1px solid #334155;
        border-radius: 10px;
        background: #020617;
        color: #e2e8f0;
        font-size: 12px;
    }
    .ops-static-footer .ops-row {
        display: flex;
        justify-content: space-between;
        gap: 12px;
        flex-wrap: wrap;
    }
    .ops-static-footer .ops-note {
        color: #94a3b8;
        margin-top: 4px;
    }
</style>
""", unsafe_allow_html=True)



# ============================================================
# FEATURE ORDERS & MAPPINGS
# ============================================================
FEATURE_ORDER_19 = [
    f'Parameter-{i}' for i in range(1, 20)
]

LABEL_MAP = {
    0:'Normal Mode',
    1:'Seal Failure',
    2:'Bearing Fault',
    3:'Shaft Misalignment',
    4:'Impeller Unbalance',
    5:'Cavitation'
}
REVERSE_LABEL_MAP = {v.lower(): k for k, v in LABEL_MAP.items()}

FAULT_SEVERITY = {
    'Normal Mode': 0,
    'Seal Failure': 3,
    'Bearing Fault': 4,
    'Shaft Misalignment': 4,
    'Impeller Unbalance': 3,
    'Cavitation': 5
}

FAULT_COLORS = {
    'Normal Mode': '#22c55e',
    'Seal Failure': '#f59e0b',
    'Bearing Fault': '#ef4444',
    'Shaft Misalignment': '#8b5cf6',
    'Impeller Unbalance': '#06b6d4',
    'Cavitation': '#ec4899',
    'Unknown/Anomaly': '#6b7280',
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


def render_ops_alert_banner(
    *,
    title: str,
    message: str,
    event_key: str,
    duration_ms: int = 5000,
) -> None:
    if not bool(st.session_state.get("alert_mode_enabled", True)):
        return
    visual_enabled = bool(st.session_state.get("alert_visual_enabled", True))
    sound_enabled = bool(st.session_state.get("alert_sound_enabled", True))
    if not visual_enabled and not sound_enabled:
        return

    last_key = st.session_state.get("_dashboard_inline_alert_last_key")
    if str(last_key) == str(event_key):
        return
    st.session_state["_dashboard_inline_alert_last_key"] = str(event_key)

    duration_ms = max(600, int(duration_ms))
    cycles = max(2, int(round(duration_ms / 450)))
    banner_id = f"ops-inline-alert-{abs(hash(event_key))}"

    audio_html = ""
    alert_file = Path("nl_alert.mp3")
    if sound_enabled and alert_file.exists():
        try:
            audio_b64 = base64.b64encode(alert_file.read_bytes()).decode("ascii")
            audio_id = f"ops-inline-audio-{abs(hash(event_key))}"
            audio_html = (
                f"<audio id='{audio_id}' autoplay preload='auto' style='display:none;'>"
                f"<source src='data:audio/mpeg;base64,{audio_b64}' type='audio/mpeg'>"
                f"</audio>"
                f"<script>"
                f"setTimeout(function(){{"
                f"var a=document.getElementById('{audio_id}');"
                f"if(a){{try{{a.pause();a.currentTime=0;}}catch(e){{}}}}"
                f"}}, {duration_ms});"
                f"</script>"
            )
        except Exception:
            audio_html = ""

    if not visual_enabled:
        if audio_html:
            st.markdown(audio_html, unsafe_allow_html=True)
        return

    st.markdown(
        f"""
        <style>
        @keyframes opsAlertBlink {{
            0% {{ opacity: 0.08; }}
            50% {{ opacity: 0.95; }}
            100% {{ opacity: 0.08; }}
        }}
        .ops-alert-wrap {{
            border: 2px solid #7f1d1d;
            border-radius: 12px;
            margin-bottom: 10px;
            padding: 16px 14px;
            color: #ffffff;
            background:
                radial-gradient(circle at center, rgba(255,255,255,0.14) 0%, rgba(255,255,255,0.03) 35%, rgba(0,0,0,0.0) 65%),
                rgba(127, 29, 29, 0.94);
            animation: opsAlertBlink 0.45s linear {cycles};
            box-shadow: 0 0 0 1px rgba(248,113,113,0.35), 0 10px 22px rgba(0,0,0,0.35);
        }}
        .ops-alert-title {{
            font-size: 15px;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            margin-bottom: 4px;
        }}
        .ops-alert-msg {{
            font-size: 13px;
            line-height: 1.35;
        }}
        </style>
        <div id="{banner_id}" class="ops-alert-wrap">
            <div class="ops-alert-title">{title}</div>
            <div class="ops-alert-msg">{message}</div>
        </div>
        <script>
        setTimeout(function(){{
            var el = document.getElementById('{banner_id}');
            if (el) {{
                el.remove();
            }}
        }}, {duration_ms});
        </script>
        {audio_html}
        """,
        unsafe_allow_html=True,
    )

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


def _parse_uploaded_source(
    uploaded_file,
    key_prefix: str,
    allow_txt_window: bool = False,
) -> tuple[pd.DataFrame | None, bool, str | None]:
    """Parse CSV/TXT upload to dashboard-ready dataframe with optional TXT time-window filtering."""
    file_name = str(getattr(uploaded_file, "name", "input"))
    ext = Path(file_name).suffix.lower()

    if ext == ".csv":
        try:
            df_raw = pd.read_csv(uploaded_file)
        except Exception as exc:
            return None, False, f"Failed to read CSV `{file_name}`: {exc}"
        df_raw, has_time = parse_time_column(df_raw)
        return df_raw, has_time, None

    if ext != ".txt":
        return None, False, f"Unsupported file type for `{file_name}`. Use CSV or TXT."

    try:
        txt_content = uploaded_file.getvalue().decode("utf-8", errors="ignore")
        df_parsed = parse_vibration_text(txt_content)
    except Exception as exc:
        return None, False, f"Failed to parse TXT `{file_name}`: {exc}"

    if df_parsed.empty:
        return None, False, f"No valid vibration blocks found in TXT `{file_name}`."

    df_raw = reorder_columns_19(df_parsed)

    if allow_txt_window and "Time" in df_raw.columns:
        parsed_time = to_datetime_series(df_raw["Time"])
        valid_time = parsed_time.notna()
        if valid_time.any():
            df_raw = df_raw.loc[valid_time].reset_index(drop=True)
            parsed_time = parsed_time.loc[valid_time].reset_index(drop=True)
            tmin = parsed_time.min()
            tmax = parsed_time.max()
            with st.expander(f"TXT range selection: {file_name}", expanded=False):
                use_window = st.checkbox(
                    "Select specific time range from this TXT",
                    value=False,
                    key=f"{key_prefix}_txt_use_window",
                )
                if use_window:
                    selection_mode = st.radio(
                        "Time range selection",
                        ["Slider", "Date/Time"],
                        horizontal=True,
                        key=f"{key_prefix}_txt_range_mode",
                    )
                    if selection_mode == "Slider":
                        start_idx, end_idx = st.slider(
                            "Select sample index range",
                            min_value=0,
                            max_value=max(len(df_raw) - 1, 0),
                            value=(0, max(len(df_raw) - 1, 0)),
                            key=f"{key_prefix}_txt_slider",
                        )
                        start_dt = parsed_time.iloc[start_idx].to_pydatetime()
                        end_dt = parsed_time.iloc[end_idx].to_pydatetime()
                        st.caption(
                            f"Selected range: {start_dt:%d/%m/%Y %H:%M:%S} -> {end_dt:%d/%m/%Y %H:%M:%S}"
                        )
                    else:
                        c1, c2 = st.columns(2)
                        with c1:
                            start_date = st.date_input(
                                "Start date",
                                value=tmin.date(),
                                min_value=tmin.date(),
                                max_value=tmax.date(),
                                key=f"{key_prefix}_txt_start_date",
                            )
                            start_time = st.time_input(
                                "Start time",
                                value=tmin.time(),
                                key=f"{key_prefix}_txt_start_time",
                            )
                        with c2:
                            end_date = st.date_input(
                                "End date",
                                value=tmax.date(),
                                min_value=tmin.date(),
                                max_value=tmax.date(),
                                key=f"{key_prefix}_txt_end_date",
                            )
                            end_time = st.time_input(
                                "End time",
                                value=tmax.time(),
                                key=f"{key_prefix}_txt_end_time",
                            )
                        start_dt = datetime.combine(start_date, start_time)
                        end_dt = datetime.combine(end_date, end_time)
                    if start_dt > end_dt:
                        st.warning(f"Start is after end in `{file_name}`; using full available range.")
                        start_dt, end_dt = tmin.to_pydatetime(), tmax.to_pydatetime()
                    start_py = pd.Timestamp(start_dt).to_pydatetime()
                    end_py = pd.Timestamp(end_dt).to_pydatetime()
                    df_raw = filter_time_window(df_raw, start_py, end_py)

    df_raw, has_time = parse_time_column(df_raw)
    return df_raw, has_time, None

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
    """Create timeline showing normal + fault states over time."""
    if 'Time' not in df.columns or 'Predicted_Fault' not in df.columns:
        return None

    timeline_df = df.copy()
    timeline_df = timeline_df.dropna(subset=['Time']).copy()
    if timeline_df.empty:
        return None

    timeline_df['Predicted_Fault'] = timeline_df['Predicted_Fault'].apply(to_dashboard_fault_name)
    hover_cols = ['Confidence'] if 'Confidence' in timeline_df.columns else []
    fig = px.scatter(
        timeline_df,
        x='Time',
        y='Predicted_Fault',
        color='Predicted_Fault',
        color_discrete_map=FAULT_COLORS,
        size='Confidence' if 'Confidence' in timeline_df.columns else None,
        hover_data=hover_cols,
        title='Operating State Timeline (Normal + Fault)'
    )
    
    fig.update_layout(
        height=400,
        yaxis_title='State',
        xaxis_title='Time'
    )
    
    return fig

def model_family_label(raw: str) -> str:
    value = str(raw).strip().lower()
    if value == "tensorflow":
        return "TensorFlow"
    if value == "neural_network":
        return "Neural Network"
    if value == "unsupervised":
        return "Unsupervised"
    return "Supervised"


def to_dashboard_fault_name(value) -> str:
    text = str(value).strip()
    try:
        idx = int(float(text))
        return LABEL_MAP.get(idx, text)
    except Exception:
        normalized = text.lower()
        if normalized in {"normal_mode", "normal mode", "normal"}:
            return "Normal Mode"
        if normalized in {"seal failure", "seal_failure"}:
            return "Seal Failure"
        if normalized in {"bearing", "bearing fault", "bearing_fault"}:
            return "Bearing Fault"
        if normalized in {"shaft misalignment", "shaft_misalignment"}:
            return "Shaft Misalignment"
        if normalized in {"unbalance_impeller", "impeller unbalance", "impeller_unbalance"}:
            return "Impeller Unbalance"
        if normalized in {"cavitation"}:
            return "Cavitation"
        if normalized in {"anomaly", "unknown"}:
            return "Unknown/Anomaly"
        return text if text else "Unknown/Anomaly"


def to_dashboard_fault_code(value) -> int:
    text = to_dashboard_fault_name(value)
    try:
        return int(float(text))
    except Exception:
        lowered = text.lower()
        if lowered in REVERSE_LABEL_MAP:
            return int(REVERSE_LABEL_MAP[lowered])
        if lowered in {"normal_mode", "normal mode", "normal"}:
            return 0
        if lowered in {"seal failure"}:
            return 1
        if lowered in {"bearing", "bearing fault"}:
            return 2
        if lowered in {"shaft misalignment"}:
            return 3
        if lowered in {"unbalance_impeller", "impeller unbalance"}:
            return 4
        if lowered in {"cavitation"}:
            return 5
        if lowered in {"anomaly", "unknown"}:
            return -1
        return -1


def infer_with_selected_artifact(artifact: dict, df_raw: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    expected_features = [str(c) for c in artifact.get("feature_columns", [])]
    if not expected_features:
        return None, "Selected model artifact has no `feature_columns`."

    missing = [c for c in expected_features if c not in df_raw.columns]
    if missing:
        return None, f"Missing required columns: {missing[:20]}"

    try:
        pred_df = run_inference(artifact, df_raw)
    except Exception as exc:
        return None, f"Inference failed: {exc}"

    out = pred_df.copy()
    out["Predicted_Label"] = out["predicted_label"].apply(to_dashboard_fault_code)
    out["Predicted_Fault"] = out["predicted_label"].apply(to_dashboard_fault_name)
    out["Confidence"] = pd.to_numeric(out.get("confidence", np.nan), errors="coerce").fillna(0.5)
    return out[["Predicted_Label", "Predicted_Fault", "Confidence"]], None

# ============================================================
# HEADER & BRANDING
# ============================================================
col1, col2 = st.columns([1, 4])
with col1:
    st.markdown(f"""
    <div style='padding: 10px;'>
        <p style='color: #64748b; margin: 0;'><strong>User:</strong> {st.session_state.username}</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div style='text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 10px; margin-bottom: 30px;'>
        <h1 style='color: white; margin: 0; border: none;'> INDUSTRIAL PUMP DIAGNOSTICS</h1>
        <p style='color: #e0e7ff; margin: 5px 0 0 0; font-size: 16px;'>AI-Powered Predictive Maintenance Platform</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# MODEL CONFIGURATION (DASHBOARD SIDEBAR)
# ============================================================
registry_df = build_model_registry(
    list_artifacts(current_user),
    list_datasets(current_user),
    current_user,
)
if registry_df.empty:
    st.error("No model artifacts found. Train or import models first.")
    st.stop()

view_df = registry_df.copy()
if "custom_name" in view_df.columns:
    view_df["model_display"] = view_df["custom_name"].fillna(view_df["model_name"])
else:
    view_df["model_display"] = view_df["model_name"]
view_df = view_df.sort_values(by="created_at_dt", ascending=False, na_position="last").reset_index(drop=True)

prefs = load_dashboard_prefs(current_user)
pinned_paths = [str(p) for p in prefs.get("pinned_artifacts", [])]
valid_paths = set(view_df["artifact_path"].astype(str).tolist())
pinned_paths = [p for p in pinned_paths if p in valid_paths]
prefs["pinned_artifacts"] = pinned_paths
save_dashboard_prefs(current_user, prefs)

st.markdown("### Model Manager")
if st.button("Reset model filters", key="ops_dash_reset_filters"):
    st.session_state["ops_dash_dataset_filter"] = "all"
    st.session_state["ops_dash_category_filter"] = "all"
    st.session_state["ops_dash_source_filter"] = "all"
    st.session_state["ops_dash_sort_by"] = "latest"
    st.session_state["ops_dash_favorites_only"] = False
    st.session_state["ops_dash_quick_fav_only"] = False
    st.rerun()

filter_cols = st.columns([1.4, 1.2, 1.0, 1.0, 0.9])
dataset_options = ["all"] + sorted(view_df["dataset_name"].dropna().astype(str).unique().tolist())
dataset_filter = filter_cols[0].selectbox("Dataset filter", dataset_options, index=0, key="ops_dash_dataset_filter")
category = filter_cols[1].selectbox(
    "Model category",
    ["all", "supervised", "tensorflow", "neural_network", "unsupervised"],
    index=0,
    key="ops_dash_category_filter",
)
source_filter = filter_cols[2].selectbox(
    "Model source",
    ["all", "trained", "imported"],
    index=0,
    key="ops_dash_source_filter",
)
sort_by = filter_cols[3].selectbox(
    "Sort models by",
    ["latest", "f1_macro", "accuracy", "model_source"],
    index=0,
    key="ops_dash_sort_by",
)
favorites_only = filter_cols[4].checkbox("Favorites only", value=False, key="ops_dash_favorites_only")

filtered_df = view_df.copy()
if dataset_filter != "all":
    filtered_df = filtered_df[filtered_df["dataset_name"] == dataset_filter]
if category != "all":
    filtered_df = filtered_df[filtered_df["model_family"] == category]
if source_filter != "all":
    filtered_df = filtered_df[filtered_df["model_source"] == source_filter]
if favorites_only:
    filtered_df = filtered_df[filtered_df["artifact_path"].astype(str).isin(pinned_paths)]

sort_col = "created_at_dt" if sort_by == "latest" else sort_by
filtered_df = filtered_df.sort_values(by=sort_col, ascending=False, na_position="last").reset_index(drop=True)
st.caption(f"Models in registry: {len(view_df)} | Models after filters: {len(filtered_df)}")
if filtered_df.empty:
    st.warning("No model available for selected filters. Showing all models instead.")
    filtered_df = view_df.sort_values(by=sort_col, ascending=False, na_position="last").reset_index(drop=True)
    if filtered_df.empty:
        st.error("No model artifacts available.")
        st.stop()

st.markdown("#### Filtered Models")
st.dataframe(
    filtered_df[
        [
            "model_display",
            "model_family",
            "model_source",
            "dataset_name",
            "model_version",
            "f1_macro",
            "accuracy",
            "created_at",
        ]
    ],
    use_container_width=True,
    hide_index=True,
)

add_fav_options = {
    (
        f"{r['model_display']} | ds={r['dataset_name']} | "
        f"src={r['model_source']} | v{int(r['model_version']):03d} | F1={float(r.get('f1_macro', 0.0)):.2f}"
    ): str(r["artifact_path"])
    for _, r in filtered_df.iterrows()
}
add_fav_keys = st.multiselect(
    "Add models to favorites from filtered list",
    list(add_fav_options.keys()),
    default=[],
    key="ops_dash_add_favorites",
)
if st.button("Add Selected to Favorites", key="ops_dash_add_favorites_btn", disabled=not add_fav_keys):
    add_paths = [add_fav_options[k] for k in add_fav_keys]
    for p in add_paths:
        if p not in pinned_paths:
            pinned_paths.append(p)
    prefs["pinned_artifacts"] = pinned_paths
    save_dashboard_prefs(current_user, prefs)
    st.success(f"Added {len(add_paths)} model(s) to favorites.")
    st.rerun()

active_artifact_key = "ops_dash_active_artifact_path"

with st.sidebar:
    st.markdown("## Operations Controls")
    comparison_mode = st.radio("Mode", ["Single Machine Analysis", "Fleet Comparison"], key="ops_dash_mode")
    quick_fav_only = st.checkbox(
        "Show only favorites in instant switch",
        value=False,
        key="ops_dash_quick_fav_only",
    )

    switch_df = filtered_df.copy()
    if quick_fav_only:
        switch_df = switch_df[switch_df["artifact_path"].astype(str).isin(pinned_paths)].reset_index(drop=True)
        if switch_df.empty:
            st.caption("No favorites for current filters. Showing all filtered models.")
            switch_df = filtered_df.copy()

    option_to_path = {}
    option_labels = []
    for _, row in switch_df.iterrows():
        try:
            f1_txt = f"{float(row.get('f1_macro', np.nan)):.2f}"
        except Exception:
            f1_txt = "NA"
        label = (
            f"{row['model_display']} | ds={row['dataset_name']} | "
            f"src={row['model_source']} | F1={f1_txt} | {Path(str(row['artifact_path'])).name}"
        )
        option_labels.append(label)
        option_to_path[label] = str(row["artifact_path"])

    available_paths = list(option_to_path.values())
    current_active_path = str(st.session_state.get(active_artifact_key, ""))
    if current_active_path not in available_paths:
        current_active_path = available_paths[0]
        st.session_state[active_artifact_key] = current_active_path

    current_label = option_labels[0]
    for lbl, path in option_to_path.items():
        if path == current_active_path:
            current_label = lbl
            break

    selected_label = st.selectbox(
        "Instant model switch",
        option_labels,
        index=option_labels.index(current_label),
        key="ops_dash_active_model_label",
    )

selected_artifact_path = option_to_path[selected_label]
if selected_artifact_path != st.session_state.get(active_artifact_key):
    st.session_state[active_artifact_key] = selected_artifact_path
selected_artifact_path = str(st.session_state[active_artifact_key])

is_favorite = selected_artifact_path in pinned_paths
favorite_button_text = "Add Selected Model to Favorites" if not is_favorite else "Remove Selected Model from Favorites"
if st.button(favorite_button_text, key="ops_dash_toggle_favorite_main"):
    if is_favorite:
        pinned_paths = [p for p in pinned_paths if p != selected_artifact_path]
    else:
        pinned_paths.append(selected_artifact_path)
    prefs["pinned_artifacts"] = pinned_paths
    save_dashboard_prefs(current_user, prefs)
    st.rerun()

st.markdown("#### Favorite Models")
if pinned_paths:
    fav_df = view_df[view_df["artifact_path"].astype(str).isin(pinned_paths)].copy()
    fav_df = fav_df.sort_values(by="created_at_dt", ascending=False, na_position="last")
    fav_df["artifact_file"] = fav_df["artifact_path"].apply(lambda p: Path(str(p)).name)
    fav_show_cols = [
        c
        for c in ["model_display", "dataset_name", "model_family", "model_source", "f1_macro", "artifact_file"]
        if c in fav_df.columns
    ]
    st.dataframe(fav_df[fav_show_cols], use_container_width=True, hide_index=True)

    fav_options = {
        (
            f"{r['model_display']} | ds={r['dataset_name']} | "
            f"src={r['model_source']} | {Path(str(r['artifact_path'])).name}"
        ): str(r["artifact_path"])
        for _, r in fav_df.iterrows()
    }
    remove_keys = st.multiselect(
        "Edit favorites (remove)",
        list(fav_options.keys()),
        default=[],
        key="ops_dash_remove_favorites",
    )
    if st.button(
        "Remove selected favorites",
        disabled=not remove_keys,
        key="ops_dash_remove_favorites_btn",
    ):
        remove_paths = {fav_options[k] for k in remove_keys}
        pinned_paths = [p for p in pinned_paths if p not in remove_paths]
        prefs["pinned_artifacts"] = pinned_paths
        save_dashboard_prefs(current_user, prefs)
        st.rerun()
    st.caption(f"Favorites saved: {len(pinned_paths)}")
else:
    st.caption("No favorites saved yet.")

try:
    active_artifact = load_artifact(selected_artifact_path)
except Exception as exc:
    st.error(f"Failed to load artifact: {exc}")
    st.stop()

selected_model = Path(selected_artifact_path).name
selected_row = view_df[view_df["artifact_path"].astype(str) == str(selected_artifact_path)].head(1)
selected_row = selected_row.iloc[0] if not selected_row.empty else None

extra_meta = ""
if selected_row is not None:
    try:
        f1_text = f"{float(selected_row['f1_macro']):.2f}"
    except Exception:
        f1_text = "NA"
    extra_meta = (
        f"Family: {model_family_label(selected_row['model_family'])} | "
        f"Dataset: {selected_row['dataset_name']} | "
        f"F1: {f1_text}"
    )
st.caption(f"Active model: `{selected_model}` | {extra_meta}")
# ============================================================
# FLEET COMPARISON MODE
# ============================================================
if comparison_mode == "Fleet Comparison":
    
    st.markdown("##  Data Upload & Configuration")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.info(
            " Upload CSV or TXT files containing sensor data for each pump. "
            "TXT files can be optionally time-filtered before analysis."
        )
    
    with col2:
        num_pumps = st.number_input(
            "How many pumps to compare?",
            min_value=2,
            max_value=20,
            value=2,
            step=1,
            help="Enter the number of pumps you want to analyze"
        )
    
    uploaded_files = st.file_uploader(
        f"Select {num_pumps} CSV/TXT files",
        type=["csv", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )
    
    if uploaded_files:
        if len(uploaded_files) != num_pumps:
            st.warning(f" Please upload exactly {num_pumps} CSV files. Currently uploaded: {len(uploaded_files)}")
        else:
            # Pump naming section
            st.markdown("###  Name Your Pumps")
            st.info("Assign custom names to your pumps for easy identification")
            
            pump_name_cols = st.columns(min(4, num_pumps))
            
            for idx, uploaded in enumerate(uploaded_files):
                col_idx = idx % 4
                with pump_name_cols[col_idx]:
                    default_name = f"Pump-{idx+1:02d}"
                    pump_name = st.text_input(
                        f"File: {uploaded.name[:20]}...",
                        value=default_name,
                        key=f"pump_name_{idx}",
                        help=f"Original file: {uploaded.name}"
                    )
                    st.session_state.pump_names[idx] = pump_name

            txt_window_enable = st.checkbox(
                "For TXT files: choose specific time window before analysis",
                value=False,
                key="fleet_txt_window_enable",
            )
            prepared_inputs: dict[int, dict[str, object]] = {}
            parse_errors: list[str] = []
            for idx, uploaded in enumerate(uploaded_files):
                df_in, has_time, parse_err = _parse_uploaded_source(
                    uploaded,
                    key_prefix=f"fleet_upload_{idx}",
                    allow_txt_window=txt_window_enable,
                )
                if parse_err:
                    parse_errors.append(parse_err)
                    continue
                prepared_inputs[idx] = {"df": df_in, "has_time": bool(has_time)}
            if parse_errors:
                for err in parse_errors:
                    st.error(err)
            
            st.markdown("---")
            fleet_file_signature = "|".join(
                f"{f.name}:{getattr(f, 'size', 0)}:{prepared_inputs.get(i, {}).get('df').shape[0] if i in prepared_inputs else 'ERR'}"
                for i, f in enumerate(uploaded_files)
            )
            fleet_file_signature = f"{fleet_file_signature}|txt_window={txt_window_enable}"
            fleet_model_signature = str(selected_artifact_path)
            previous_file_signature = str(st.session_state.get("fleet_file_signature", ""))
            previous_model_signature = str(st.session_state.get("fleet_model_signature", ""))
            had_previous_results = bool(st.session_state.get("fleet_machine_results"))
            signature_changed = (
                previous_file_signature != fleet_file_signature
                or previous_model_signature != fleet_model_signature
            )
            if signature_changed:
                model_changed_only = (
                    previous_file_signature == fleet_file_signature
                    and bool(previous_model_signature)
                    and previous_model_signature != fleet_model_signature
                )
                st.session_state["fleet_file_signature"] = fleet_file_signature
                st.session_state["fleet_model_signature"] = fleet_model_signature
                st.session_state["fleet_analysis_ready"] = bool(model_changed_only and had_previous_results)
                st.session_state.pop("fleet_machine_results", None)
                st.session_state.pop("fleet_has_time_data", None)
                if model_changed_only and had_previous_results:
                    st.info("Active model changed. Re-running fleet analysis with the selected model.")

            start_analysis = st.button(
                " Start Analysis",
                type="primary",
                use_container_width=True,
                disabled=(len(prepared_inputs) != len(uploaded_files)),
            )
            if start_analysis:
                st.session_state["fleet_analysis_ready"] = True
                st.session_state["fleet_model_signature"] = fleet_model_signature

            if start_analysis or st.session_state.get("fleet_analysis_ready", False):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                previous_machine_results = st.session_state.get("fleet_machine_results", {})
                previous_has_time_data = bool(st.session_state.get("fleet_has_time_data", False))
                machine_results = {}
                has_time_data = False
                reuse_previous = (
                    not start_analysis
                    and bool(previous_machine_results)
                    and str(st.session_state.get("fleet_model_signature", "")) == fleet_model_signature
                )
                
                if reuse_previous:
                    machine_results = previous_machine_results
                    has_time_data = previous_has_time_data
                else:
                    for idx, uploaded in enumerate(uploaded_files):
                        progress = (idx + 1) / len(uploaded_files)
                        progress_bar.progress(progress)
                        
                        pump_name = st.session_state.pump_names.get(idx, f"Pump-{idx+1:02d}")
                        status_text.text(f"Processing {pump_name} ({uploaded.name})...")

                        payload = prepared_inputs.get(idx)
                        if payload is None:
                            st.error(f"Skipping {uploaded.name}: input parse failed.")
                            continue
                        df_raw = payload["df"].copy()
                        has_time = bool(payload.get("has_time", False))
                        
                        if has_time:
                            has_time_data = True
                        
                        pred_cols, pred_err = infer_with_selected_artifact(active_artifact, df_raw)
                        if pred_err:
                            st.error(f"Failed to process {pump_name}: {pred_err}")
                            continue
                        
                        df_out = df_raw.copy()
                        if "Label" in df_out.columns:
                            df_out["Fault"] = df_out["Label"].map(LABEL_MAP)
                        df_out = pd.concat([df_out.reset_index(drop=True), pred_cols.reset_index(drop=True)], axis=1)
                        
                        health = pump_health_index(df_out)
                        
                        dist = df_out["Predicted_Fault"].value_counts().reset_index()
                        dist.columns = ["Fault", "Count"]
                        dist["Percentage"] = (dist["Count"] / dist["Count"].sum() * 100).round(2)
                        
                        machine_results[pump_name] = {
                            'df': df_out,
                            'health': health,
                            'dist': dist,
                            'avg_confidence': df_out["Confidence"].mean(),
                            'total_samples': len(df_out),
                            'fault_count': len(df_out[df_out["Predicted_Label"] != 0]),
                            'has_time': has_time,
                            'original_file': uploaded.name
                        }
                
                progress_bar.empty()
                status_text.empty()
                if len(machine_results) == 0 and previous_machine_results:
                    machine_results = previous_machine_results
                    has_time_data = previous_has_time_data
                st.session_state["fleet_machine_results"] = machine_results
                st.session_state["fleet_has_time_data"] = has_time_data
                st.session_state["fleet_model_signature"] = fleet_model_signature
                
                if len(machine_results) > 0:
                    critical_items = [
                        (name, float(results.get("health", 100.0)))
                        for name, results in machine_results.items()
                        if float(results.get("health", 100.0)) < 50.0
                    ]
                    if critical_items:
                        preview = ", ".join([f"{name} ({health:.2f}%)" for name, health in critical_items[:3]])
                        if len(critical_items) > 3:
                            preview += f" ... +{len(critical_items) - 3} more"
                        alert_key = (
                            f"ops_fleet|{fleet_model_signature}|{fleet_file_signature}|"
                            + "|".join(sorted([f"{name}:{health:.2f}" for name, health in critical_items]))
                        )
                        render_ops_alert_banner(
                            title="CRITICAL FLEET ALERT",
                            message=f"{len(critical_items)} pump(s) below 50 Health Index: {preview}",
                            event_key=alert_key,
                            duration_ms=6000,
                        )
                        st.error(f"Critical condition detected in {len(critical_items)} pump(s).")

                    st.success(f" Successfully processed {len(machine_results)} pumps!")
                    
                    # Display pump mapping
                    st.markdown("###  Pump Mapping")
                    mapping_df = pd.DataFrame([
                        {
                            'Pump Name': name,
                            'Original File': results['original_file'],
                            'Samples': results['total_samples'],
                            'Health': f"{results['health']:.2f}%"
                        }
                        for name, results in machine_results.items()
                    ])
                    st.dataframe(mapping_df, use_container_width=True, hide_index=True)
                    
                    if has_time_data:
                        st.info(" Time-series data detected! Use 'Time Series Analysis' tab for temporal visualizations.")
                    
                    # TAB NAVIGATION
                    if has_time_data:
                        tab1, tab2, tab3 = st.tabs([" Diagnostic Dashboard", " Time Series Analysis", " Combined Analysis"])
                    else:
                        tab1 = st.container()
                        tab2 = None
                        tab3 = None
                    
                    with tab1:
                        st.markdown("---")
                        st.markdown("##  Executive Summary Dashboard")
                        
                        col1, col2, col3, col4 = st.columns(4)
                        
                        avg_health = np.mean([r['health'] for r in machine_results.values()])
                        total_faults = sum([r['fault_count'] for r in machine_results.values()])
                        critical_machines = sum([1 for r in machine_results.values() if r['health'] < 50])
                        avg_confidence = np.mean([r['avg_confidence'] for r in machine_results.values()])
                        
                        with col1:
                            st.markdown(f"""
                            <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 10px; text-align: center;'>
                                <p style='color: white; margin: 0; font-size: 14px;'>Fleet Avg Health</p>
                                <h2 style='color: white; margin: 10px 0; border: none;'>{avg_health:.2f}%</h2>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        with col2:
                            st.markdown(f"""
                            <div style='background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); padding: 20px; border-radius: 10px; text-align: center;'>
                                <p style='color: white; margin: 0; font-size: 14px;'>Total Faults</p>
                                <h2 style='color: white; margin: 10px 0; border: none;'>{total_faults}</h2>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        with col3:
                            st.markdown(f"""
                            <div style='background: linear-gradient(135deg, #fa709a 0%, #fee140 100%); padding: 20px; border-radius: 10px; text-align: center;'>
                                <p style='color: white; margin: 0; font-size: 14px;'>Critical Pumps</p>
                                <h2 style='color: white; margin: 10px 0; border: none;'>{critical_machines}</h2>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        with col4:
                            st.markdown(f"""
                            <div style='background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); padding: 20px; border-radius: 10px; text-align: center;'>
                                <p style='color: white; margin: 0; font-size: 14px;'>Avg Confidence</p>
                                <h2 style='color: white; margin: 10px 0; border: none;'>{avg_confidence*100:.2f}%</h2>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        st.markdown("<br>", unsafe_allow_html=True)
                        
                        # FLEET HEALTH OVERVIEW
                        st.markdown("##  Fleet Health Overview")
                        
                        comparison_data = []
                        for machine_name, results in machine_results.items():
                            status, color = get_health_status(results['health'])
                            comparison_data.append({
                                'Pump': machine_name,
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
                            x=comparison_df['Pump'],
                            y=comparison_df['Health Index'],
                            marker=dict(color=colors, line=dict(color='rgba(0,0,0,0.3)', width=2)),
                            text=comparison_df['Health Index'].apply(lambda x: f"{x:.2f}%"),
                            textposition='outside',
                            hovertemplate='<b>%{x}</b><br>Health: %{y:.2f}%<extra></extra>'
            ))
            
                            
                        # CONTINUATION FROM PART 1 - Fleet Comparison Tab1 visualizations

                        fig_health.update_layout(
                            title="Fleet Health Index Comparison",
                            xaxis_title="Pump ID",
                            yaxis_title="Health Index (%)",
                            height=400,
                            showlegend=False
                        )
                        
                        fig_health.add_hline(y=85, line_dash="dash", line_color="green", annotation_text="Excellent", annotation_position="right")
                        fig_health.add_hline(y=70, line_dash="dash", line_color="blue", annotation_text="Good", annotation_position="right")
                        fig_health.add_hline(y=50, line_dash="dash", line_color="orange", annotation_text="Critical", annotation_position="right")
                        
                        st.plotly_chart(fig_health, use_container_width=True)
                        
                        # METRICS TABLE
                        st.markdown("###  Detailed Fleet Metrics")
                        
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
                        st.markdown("##  Fault Distribution Analysis")
                        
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
                                    marker_color=FAULT_COLORS.get(fault, 'gray')
                                ))
                            
                            fig_stacked.update_layout(
                                barmode='stack',
                                title='Fault Distribution by Pump',
                                xaxis_title='Pump',
                                yaxis_title='Number of Faults',
                                height=400,
                                legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02)
                            )
                            st.plotly_chart(fig_stacked, use_container_width=True)
                        
                        # HEATMAP
                        st.markdown("###  Fault Intensity Heatmap")
                        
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
                            texttemplate='%{text:.2f}%',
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
                        st.markdown("##  Performance Ranking & Maintenance Priority")
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.markdown("###  Best Performer")
                            best = comparison_df.iloc[0]
                            st.markdown(f"""
                            <div style='background: linear-gradient(135deg, #10b981 0%, #059669 100%); padding: 20px; border-radius: 10px;'>
                                <h2 style='color: white; margin: 0; border: none;'>{best['Pump']}</h2>
                                <p style='color: white; margin: 10px 0 0 0; font-size: 24px; font-weight: bold;'>{best['Health Index']:.2f}%</p>
                                <p style='color: #d1fae5; margin: 5px 0 0 0;'>Status: {best['Status']}</p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        with col2:
                            st.markdown("###  Needs Attention")
                            worst = comparison_df.iloc[-1]
                            st.markdown(f"""
                            <div style='background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%); padding: 20px; border-radius: 10px;'>
                                <h2 style='color: white; margin: 0; border: none;'>{worst['Pump']}</h2>
                                <p style='color: white; margin: 10px 0 0 0; font-size: 24px; font-weight: bold;'>{worst['Health Index']:.2f}%</p>
                                <p style='color: #fecaca; margin: 5px 0 0 0;'>Faults: {int(worst['Faults'])}</p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        with col3:
                            st.markdown("###  Fleet Average")
                            st.markdown(f"""
                            <div style='background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%); padding: 20px; border-radius: 10px;'>
                                <h2 style='color: white; margin: 0; border: none;'>All Pumps</h2>
                                <p style='color: white; margin: 10px 0 0 0; font-size: 24px; font-weight: bold;'>{avg_health:.2f}%</p>
                                <p style='color: #bfdbfe; margin: 5px 0 0 0;'>Avg Confidence: {avg_confidence*100:.2f}%</p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        # MAINTENANCE PRIORITY
                        st.markdown("###  Maintenance Priority Queue")
                        
                        priority_df = comparison_df.copy()
                        priority_df = priority_df.sort_values('Health Index')
                        
                        def get_priority_level(health):
                            if health < 50:
                                return " Critical"
                            elif health < 70:
                                return " High"
                            elif health < 85:
                                return " Medium"
                            else:
                                return " Low"
                        
                        priority_df['Priority'] = priority_df['Health Index'].apply(get_priority_level)
                        priority_df['Estimated Downtime'] = priority_df['Faults'].apply(lambda x: f"{x*2}-{x*3}h" if x > 0 else "0h")
                        
                        st.dataframe(
                            priority_df[['Priority', 'Pump', 'Health Index', 'Faults', 'Status', 'Estimated Downtime']],
                            use_container_width=True,
                            height=300
                        )
                        
                        # INDIVIDUAL MACHINES
                        st.markdown("---")
                        st.markdown("##  Individual Pump Diagnostics")
                        
                        for machine_name, results in machine_results.items():
                            with st.expander(f" {machine_name} - Health: {results['health']:.2f}%", expanded=False):
                                
                                col1, col2, col3, col4 = st.columns(4)
                                
                                with col1:
                                    st.metric("Health Index", f"{results['health']:.2f}%", 
                                             delta=f"{results['health'] - avg_health:.2f}% vs fleet avg")
                                with col2:
                                    st.metric("Confidence", f"{results['avg_confidence']*100:.2f}%")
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
                                        st.markdown("** Maintenance Required**")
                                        st.markdown(f"""
                                        - **Action:** {maint_info.get('action', 'Inspection needed')}
                                        - **Priority:** {maint_info.get('priority', 'Medium')}
                                        - **Est. Time:** {maint_info.get('estimated_time', 'TBD')}
                                        - **Cost Impact:** {maint_info.get('cost_impact', 'Medium')}
                                        """)
                                    else:
                                        st.success(" No immediate maintenance required")
                                
                                st.markdown("** Sample Data Preview**")
                                st.dataframe(results['df'].head(10), use_container_width=True)
                        
                        # DOWNLOAD SECTION
                        st.markdown("---")
                        st.markdown("##  Export Reports")
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.download_button(
                                " Fleet Summary Report",
                                comparison_df.to_csv(index=False).encode("utf-8"),
                                f"fleet_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                "text/csv",
                                use_container_width=True
                            )
                        
                        with col2:
                            combined_df = pd.DataFrame()
                            for machine_name, results in machine_results.items():
                                temp_df = results['df'].copy()
                                temp_df['Pump_ID'] = machine_name
                                combined_df = pd.concat([combined_df, temp_df], ignore_index=True)
                            
                            st.download_button(
                                " Detailed Diagnostics",
                                combined_df.to_csv(index=False).encode("utf-8"),
                                f"detailed_diagnostics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                "text/csv",
                                use_container_width=True
                            )
                        
                        with col3:
                            exec_summary = f"""
EXECUTIVE SUMMARY - PUMP FLEET DIAGNOSTICS
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Analyzed by: {st.session_state.username}
{'='*60}

FLEET OVERVIEW:
- Total Pumps Analyzed: {len(machine_results)}
- Fleet Average Health: {avg_health:.2f}%
- Total Faults Detected: {total_faults}
- Critical Pumps: {critical_machines}
- Average Confidence: {avg_confidence*100:.2f}%

PUMP MAPPING:
"""
                            for name, results in machine_results.items():
                                exec_summary += f"\n- {name}: {results['original_file']}"
                            
                            exec_summary += f"""

TOP PERFORMER:
- Pump: {comparison_df.iloc[0]['Pump']}
- Health Index: {comparison_df.iloc[0]['Health Index']:.2f}%
- Status: {comparison_df.iloc[0]['Status']}

REQUIRES IMMEDIATE ATTENTION:
- Pump: {comparison_df.iloc[-1]['Pump']}
- Health Index: {comparison_df.iloc[-1]['Health Index']:.2f}%
- Fault Count: {int(comparison_df.iloc[-1]['Faults'])}

MAINTENANCE PRIORITIES:
"""
                            for idx, row in priority_df.iterrows():
                                exec_summary += f"\n{row['Priority']} - {row['Pump']} (Health: {row['Health Index']:.2f}%)"
                            
                            st.download_button(
                                " Executive Summary",
                                exec_summary.encode("utf-8"),
                                f"executive_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                                "text/plain",
                                use_container_width=True
                            )
                    
                    # TIME SERIES TAB
                    if tab2 is not None:
                        with tab2:
                            st.markdown("##  Time Series Analysis")
                            
                            selected_machine = st.selectbox(
                                "Select Pump for Time Series Analysis",
                                list(machine_results.keys())
                            )
                            
                            machine_data = machine_results[selected_machine]
                            
                            if not machine_data['has_time']:
                                st.warning(f" No time data available for {selected_machine}")
                            else:
                                df_time = machine_data['df']
                                
                                st.markdown(f"###  Sensor Data Over Time - {selected_machine}")
                                
                                st.markdown("#### Select Feature Groups to Visualize")
                                
                                col1, col2 = st.columns(2)
                                
                                with col1:
                                    show_parameters = st.checkbox("Parameter Trends", value=True, key="fleet_params")
                                with col2:
                                    param_selection = st.multiselect(
                                        "Select parameters to display",
                                        [f for f in df_time.columns if f.startswith("Parameter-")],
                                        default=[f for f in df_time.columns if f.startswith("Parameter-")][:3] if any(f.startswith("Parameter-") for f in df_time.columns) else [],
                                        key="fleet_param_select"
                                    )
                                
                                if show_parameters and param_selection:
                                    available_params = [f for f in param_selection if f in df_time.columns]
                                    if available_params:
                                        fig_params = create_time_series_plot(df_time, available_params, "Parameter Trends Over Time")
                                        st.plotly_chart(fig_params, use_container_width=True)
                                elif show_parameters:
                                    st.info("No parameter data available for visualization")
                                    
                                    freq_col1, freq_col2 = st.columns(2)
                                    
                                    with freq_col1:
                                        st.markdown("**All F Features (Frequencies)**")
                                        f_features = [f'F{i}_{ax}' for i in range(1, 9) for ax in ['X', 'Y', 'Z']]
                                        available_f = [f for f in f_features if f in df_time.columns]
                                        
                                        if available_f:
                                            selected_f = st.multiselect("Select F features", available_f, default=available_f[:3], key="fleet_f_select")
                                            if selected_f:
                                                fig_f = create_time_series_plot(df_time, selected_f, "Frequency Features Over Time")
                                                st.plotly_chart(fig_f, use_container_width=True)
                                    
                                    with freq_col2:
                                        st.markdown("**All M Features (Magnitudes)**")
                                        m_features = [f'M{i}_{ax}' for i in range(1, 9) for ax in ['X', 'Y', 'Z']]
                                        available_m = [f for f in m_features if f in df_time.columns]
                                        
                                        if available_m:
                                            selected_m = st.multiselect("Select M features", available_m, default=available_m[:3], key="fleet_m_select")
                                            if selected_m:
                                                fig_m = create_time_series_plot(df_time, selected_m, "Magnitude Features Over Time")
                                                st.plotly_chart(fig_m, use_container_width=True)
                                
                                st.markdown("---")
                                st.markdown("####  Fault Detection Timeline")
                                
                                fig_timeline = create_fault_timeline(df_time)
                                if fig_timeline:
                                    st.plotly_chart(fig_timeline, use_container_width=True)
                                else:
                                    st.success(" No faults detected during this time period!")
                                
                                st.markdown("####  Prediction Confidence Over Time")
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
                                st.markdown("####  Custom Feature Selection")
                                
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
                                    safe_selected = [c for c in selected_custom if c in df_time.columns]
                                    if safe_selected:
                                        fig_custom = create_time_series_plot(df_time, safe_selected, "Custom Feature Selection Over Time")
                                        st.plotly_chart(fig_custom, use_container_width=True)
                                    else:
                                        st.info("Selected features are not available in this file.")
                                    
                                    
                                    
                                    # PART 3 - Combined Analysis Tab & Single Machine Mode

                    # COMBINED ANALYSIS TAB
                    if tab3 is not None:
                        with tab3:
                            st.markdown("##  Combined Multi-Pump Analysis")
                            st.info(" Compare sensor patterns across multiple pumps to identify performance differences and anomalies.")
                            
                            # Get pumps with time data
                            pumps_with_time = [name for name, data in machine_results.items() if data['has_time']]
                            
                            if len(pumps_with_time) < 2:
                                st.warning(" At least 2 pumps with time data are required for combined analysis.")
                            else:
                                st.markdown("###  Select Pumps to Compare")
                                
                                selected_pumps = st.multiselect(
                                    "Choose pumps for comparison",
                                    pumps_with_time,
                                    default=pumps_with_time[:min(3, len(pumps_with_time))],
                                    help="Select 2-5 pumps to compare their sensor patterns"
                                )
                                
                                if len(selected_pumps) >= 2:
                                    st.markdown(f"**Comparing: {', '.join(selected_pumps)}**")
                                    
                                    # Feature selection for comparison
                                    st.markdown("---")
                                    st.markdown("###  Select Features to Compare")
                                    
                                    col1, col2, col3, col4 = st.columns(4)
                                    
                                    with col1:
                                        compare_p13 = st.checkbox("Parameter 1-3", value=True, key="compare_p13")
                                    with col2:
                                        compare_p49 = st.checkbox("Parameter 4-9", key="compare_p49")
                                    with col3:
                                        compare_p1019 = st.checkbox("Parameter 10-19", key="compare_p1019")
                                    with col4:
                                        compare_custom = st.checkbox("Custom Features", key="compare_custom_check")
                                    
                                    colors_map = ['#3b82f6', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6']

                                    def _plot_parameter_group(title: str, params: list[str]) -> None:
                                        st.markdown(f"####  {title}")
                                        fig_group = go.Figure()
                                        for idx, pump in enumerate(selected_pumps):
                                            df_pump = machine_results[pump]['df']
                                            color = colors_map[idx % len(colors_map)]
                                            for param in params:
                                                if param in df_pump.columns:
                                                    fig_group.add_trace(
                                                        go.Scatter(
                                                            x=df_pump['Time'],
                                                            y=df_pump[param],
                                                            name=f"{pump} - {param}",
                                                            line=dict(color=color, width=2),
                                                            mode='lines',
                                                        )
                                                    )
                                        if not fig_group.data:
                                            st.info("No matching parameter columns found for this comparison.")
                                            return
                                        fig_group.update_layout(
                                            height=450,
                                            title=f"{title} Across Pumps",
                                            xaxis_title="Time",
                                            yaxis_title="Value",
                                            hovermode='x unified',
                                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                                        )
                                        st.plotly_chart(fig_group, use_container_width=True)

                                    if compare_p13:
                                        _plot_parameter_group("Parameter 1-3 Comparison", ["Parameter-1", "Parameter-2", "Parameter-3"])

                                    if compare_p49:
                                        st.markdown("---")
                                        _plot_parameter_group(
                                            "Parameter 4-9 Comparison",
                                            [f"Parameter-{i}" for i in range(4, 10)],
                                        )

                                    if compare_p1019:
                                        st.markdown("---")
                                        _plot_parameter_group(
                                            "Parameter 10-19 Comparison",
                                            [f"Parameter-{i}" for i in range(10, 20)],
                                        )
                                    
                                    # Custom Feature Comparison
                                    if compare_custom:
                                        st.markdown("---")
                                        st.markdown("####  Custom Feature Comparison")
                                        
                                        # Get common features across selected pumps
                                        common_features = None
                                        for pump in selected_pumps:
                                            df_m = machine_results[pump]['df']
                                            numeric_cols = df_m.select_dtypes(include=[np.number]).columns.tolist()
                                            numeric_cols = [c for c in numeric_cols if c not in ['Predicted_Label', 'Confidence', 'Label']]
                                            
                                            if common_features is None:
                                                common_features = set(numeric_cols)
                                            else:
                                                common_features = common_features.intersection(set(numeric_cols))
                                        
                                        common_features = sorted(list(common_features)) if common_features is not None else []
                                        
                                        if common_features:
                                            selected_feature = st.selectbox(
                                                "Select a feature to compare across pumps",
                                                common_features,
                                                key="combined_feature_select"
                                            )
                                            
                                            fig_custom_compare = go.Figure()
                                            
                                            for idx, pump in enumerate(selected_pumps):
                                                df_pump = machine_results[pump]['df']
                                                color = colors_map[idx % len(colors_map)]
                                                
                                                if selected_feature in df_pump.columns and 'Time' in df_pump.columns:
                                                    fig_custom_compare.add_trace(
                                                        go.Scatter(
                                                            x=df_pump['Time'],
                                                            y=df_pump[selected_feature],
                                                            name=pump,
                                                            line=dict(color=color, width=2),
                                                            mode='lines'
                                                        )
                                                    )
                                            
                                            fig_custom_compare.update_layout(
                                                height=500,
                                                title=f"{selected_feature} - Multi-Pump Comparison",
                                                xaxis_title="Time",
                                                yaxis_title=selected_feature,
                                                hovermode='x unified',
                                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                                            )
                                            
                                            st.plotly_chart(fig_custom_compare, use_container_width=True)
                                            
                                            # Statistics for selected feature
                                            st.markdown(f"** {selected_feature} Statistics**")
                                            feature_stats = []
                                            for pump in selected_pumps:
                                                df_m = machine_results[pump]['df']
                                                if selected_feature in df_m.columns:
                                                    feature_stats.append({
                                                        'Pump': pump,
                                                        'Mean': df_m[selected_feature].mean(),
                                                        'Std Dev': df_m[selected_feature].std(),
                                                        'Min': df_m[selected_feature].min(),
                                                        'Max': df_m[selected_feature].max(),
                                                        'Range': df_m[selected_feature].max() - df_m[selected_feature].min()
                                                    })
                                            
                                            stats_df = pd.DataFrame(feature_stats)
                                            st.dataframe(stats_df, use_container_width=True)
                                        else:
                                            st.warning("No common features found across selected pumps.")
                                    
                                    # Health & Confidence Comparison Over Time
                                    st.markdown("---")
                                    st.markdown("###  Health Indicators Comparison")
                                    
                                    col1, col2 = st.columns(2)
                                    
                                    with col1:
                                        st.markdown("**Confidence Over Time**")
                                        fig_conf_compare = go.Figure()
                                        
                                        for idx, pump in enumerate(selected_pumps):
                                            df_pump = machine_results[pump]['df']
                                            color = colors_map[idx % len(colors_map)]
                                            
                                            fig_conf_compare.add_trace(
                                                go.Scatter(
                                                    x=df_pump['Time'],
                                                    y=df_pump['Confidence'],
                                                    name=pump,
                                                    line=dict(color=color, width=2),
                                                    mode='lines'
                                                )
                                            )
                                        
                                        fig_conf_compare.add_hline(y=0.85, line_dash="dash", line_color="green", 
                                                                  annotation_text="High Confidence")
                                        
                                        fig_conf_compare.update_layout(
                                            height=400,
                                            xaxis_title="Time",
                                            yaxis_title="Confidence",
                                            hovermode='x unified'
                                        )
                                        
                                        st.plotly_chart(fig_conf_compare, use_container_width=True)
                                    
                                    with col2:
                                        st.markdown("**Fault Count Timeline**")
                                        
                                        fault_timeline_data = []
                                        for pump in selected_pumps:
                                            df_pump = machine_results[pump]['df']
                                            # Resample by time intervals and count faults
                                            is_fault = (df_pump['Predicted_Label'] != 0).astype(int)
                                            total_faults = int(is_fault.sum())
                                            fault_timeline_data.append({
                                                'Pump': pump,
                                                'Total Faults': total_faults,
                                                'Fault Rate (%)': (total_faults / len(df_pump) * 100)
                                            })
                                        
                                        fault_comparison_df = pd.DataFrame(fault_timeline_data)
                                        
                                        fig_fault_bar = px.bar(
                                            fault_comparison_df,
                                            x='Pump',
                                            y='Total Faults',
                                            color='Pump',
                                            text='Total Faults',
                                            title="Total Faults Detected"
                                        )
                                        fig_fault_bar.update_traces(textposition='outside')
                                        fig_fault_bar.update_layout(showlegend=False, height=400)
                                        
                                        st.plotly_chart(fig_fault_bar, use_container_width=True)
                                    
                                    # Pattern Deviation Analysis
                                    st.markdown("---")
                                    st.markdown("###  Pattern Deviation Analysis")
                                    
                                    st.info(" Comparing how each pump deviates from fleet average patterns")
                                    
                                    deviation_metrics = []
                                    for pump in selected_pumps:
                                        df_m = machine_results[pump]['df']
                                        
                                        deviation_metrics.append({
                                            'Pump': pump,
                                            'Health Index': machine_results[pump]['health'],
                                            'Avg Confidence': machine_results[pump]['avg_confidence'] * 100,
                                            'Total Samples': len(df_m),
                                            'Normal %': (df_m['Predicted_Label'] == 0).mean() * 100,
                                            'Fault %': (df_m['Predicted_Label'] != 0).mean() * 100
                                        })
                                    
                                    deviation_df = pd.DataFrame(deviation_metrics)
                                    
                                    # Create radar chart for comparison
                                    fig_radar = go.Figure()
                                    
                                    categories = ['Health Index', 'Avg Confidence', 'Normal %']
                                    
                                    for idx, pump in enumerate(selected_pumps):
                                        pump_data = deviation_df[deviation_df['Pump'] == pump].iloc[0]
                                        color = colors_map[idx % len(colors_map)]
                                        
                                        fig_radar.add_trace(go.Scatterpolar(
                                            r=[pump_data['Health Index'], pump_data['Avg Confidence'], pump_data['Normal %']],
                                            theta=categories,
                                            fill='toself',
                                            name=pump,
                                            line=dict(color=color)
                                        ))
                                    
                                    fig_radar.update_layout(
                                        polar=dict(
                                            radialaxis=dict(visible=True, range=[0, 100])
                                        ),
                                        showlegend=True,
                                        title="Pump Performance Radar Comparison",
                                        height=500
                                    )
                                    
                                    st.plotly_chart(fig_radar, use_container_width=True)
                                    
                                    # Summary table
                                    st.markdown("** Comparative Summary**")
                                    st.dataframe(deviation_df, use_container_width=True)
                                    
                                else:
                                    st.warning("Please select at least 2 pumps for comparison.")



# ============================================================
# SINGLE MACHINE MODE
# ============================================================
else:
    st.markdown("##  Single Pump Analysis")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        uploaded = st.file_uploader("Upload pump sensor data (CSV or TXT)", type=["csv", "txt"])
    
    with col2:
        if uploaded:
            machine_id = st.text_input("Pump ID", value="PUMP-01", help="Enter custom name for this pump")
    
    if uploaded:
        txt_window_single = False
        if Path(str(uploaded.name)).suffix.lower() == ".txt":
            txt_window_single = st.checkbox(
                "For TXT: choose specific time window before analysis",
                value=False,
                key="single_txt_window_enable",
            )
        df_raw, has_time, parse_err = _parse_uploaded_source(
            uploaded,
            key_prefix="single_upload",
            allow_txt_window=txt_window_single,
        )
        if parse_err:
            st.error(parse_err)
            st.stop()
        
        col1, col2 = st.columns([3, 1])
        with col1:
            st.info(f" Loaded: **{uploaded.name}** | Rows: {len(df_raw):,} | Pump: **{machine_id}**")
            if has_time:
                st.success(" Time-series data detected!")
        
        pred_cols, pred_err = infer_with_selected_artifact(active_artifact, df_raw)
        if pred_err:
            st.error(f"Failed to process data. {pred_err}")
            st.stop()
        
        df_out = df_raw.copy()
        if "Label" in df_out.columns:
            df_out["Fault"] = df_out["Label"].map(LABEL_MAP)
        df_out = pd.concat([df_out.reset_index(drop=True), pred_cols.reset_index(drop=True)], axis=1)
        
        health = pump_health_index(df_out)
        status, status_color = get_health_status(health)
        if health < 50.0:
            render_ops_alert_banner(
                title="CRITICAL PUMP ALERT",
                message=f"{machine_id}: Health Index {health:.2f}% (<= 50).",
                event_key=f"ops_single|{machine_id}|{uploaded.name}|{len(df_out)}|{health:.2f}",
                duration_ms=6000,
            )
            st.error(f"Critical condition detected for {machine_id} (Health Index {health:.2f}%).")
        
        # TAB NAVIGATION
        if has_time:
            tab1, tab2 = st.tabs([" Diagnostic Dashboard", " Time Series Analysis"])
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
                    <h2 style='color: white; margin: 10px 0; border: none;'>{health:.2f}%</h2>
                    <p style='color: rgba(255,255,255,0.8); margin: 0; font-size: 12px;'>{status}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                avg_conf = df_out["Confidence"].mean()
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%); padding: 20px; border-radius: 10px; text-align: center;'>
                    <p style='color: white; margin: 0; font-size: 14px;'>Avg Confidence</p>
                    <h2 style='color: white; margin: 10px 0; border: none;'>{avg_conf*100:.2f}%</h2>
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
            st.markdown("##  Fault Distribution Analysis")
            
            dist = df_out["Predicted_Fault"].value_counts().reset_index()
            dist.columns = ["Fault", "Count"]
            dist["Percentage"] = (dist["Count"] / dist["Count"].sum() * 100).round(2)
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig_bar = px.bar(dist, x='Fault', y='Count', color='Fault', color_discrete_map=FAULT_COLORS, text='Percentage')
                fig_bar.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
                fig_bar.update_layout(showlegend=False, height=400, title='Fault Type Distribution')
                st.plotly_chart(fig_bar, use_container_width=True)
            
            with col2:
                fig_pie = px.pie(dist, values='Count', names='Fault', color='Fault', color_discrete_map=FAULT_COLORS, hole=0.5)
                fig_pie.update_traces(textposition='inside', textinfo='percent+label')
                fig_pie.update_layout(height=400, title='Fault Proportion')
                st.plotly_chart(fig_pie, use_container_width=True)
            
            st.markdown("##  Confidence Distribution")
            fig_conf_hist = px.histogram(df_out, x='Confidence', nbins=50, title='Prediction Confidence Distribution', 
                                        labels={'Confidence': 'Confidence Score'}, color_discrete_sequence=['#3b82f6'])
            fig_conf_hist.update_layout(height=300)
            st.plotly_chart(fig_conf_hist, use_container_width=True)
            
            st.markdown("---")
            st.markdown("##  Maintenance Recommendations")
            
            dominant_fault = dist.iloc[0]['Fault']
            
            if dominant_fault != 'Normal Mode':
                maint_info = MAINTENANCE_MAP.get(dominant_fault, {})
                col1, col2 = st.columns(2)
                
                with col1:
                    st.error(f"** Dominant Fault: {dominant_fault}**")
                    st.markdown(f"""
                    **Recommended Actions:**  
                    - {maint_info.get('action', 'General inspection required')}
                    
                    **Priority:** {maint_info.get('priority', 'Medium')}  
                    **Est. Time:** {maint_info.get('estimated_time', 'TBD')}  
                    **Cost Impact:** {maint_info.get('cost_impact', 'Medium')}
                    """)
                
                with col2:
                    st.warning("** Action Checklist:**")
                    st.markdown("""
                    - [ ] Schedule maintenance window
                    - [ ] Prepare replacement parts
                    - [ ] Assign qualified technician
                    - [ ] Document findings
                    - [ ] Update maintenance log
                    - [ ] Re-test after intervention
                    """)
            else:
                st.success(f" **{machine_id} Operating Normally**")
            
            st.markdown("---")
            st.markdown("##  Detailed Predictions")
            st.dataframe(df_out.head(100), use_container_width=True, height=400)
        
        # TIME SERIES TAB
        if tab2 is not None:
            with tab2:
                st.markdown(f"##  Time Series Analysis - {machine_id}")
                st.markdown("###  Sensor Data Over Time")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    show_p13 = st.checkbox("Parameter 1-3", value=True, key="single_p13")
                with col2:
                    show_p49 = st.checkbox("Parameter 4-9", key="single_p49")
                with col3:
                    show_p1019 = st.checkbox("Parameter 10-19", key="single_p1019")
                with col4:
                    show_custom = st.checkbox("Custom Parameters", key="single_custom_params")
                
                if show_p13:
                    p13_features = [f for f in [f"Parameter-{i}" for i in range(1, 4)] if f in df_out.columns]
                    if p13_features:
                        fig = create_time_series_plot(df_out, p13_features, "Parameter 1-3 Over Time")
                        st.plotly_chart(fig, use_container_width=True)
                
                if show_p49:
                    p49_features = [f for f in [f"Parameter-{i}" for i in range(4, 10)] if f in df_out.columns]
                    if p49_features:
                        fig = create_time_series_plot(df_out, p49_features, "Parameter 4-9 Over Time")
                        st.plotly_chart(fig, use_container_width=True)
                
                if show_p1019:
                    p1019_features = [f for f in [f"Parameter-{i}" for i in range(10, 20)] if f in df_out.columns]
                    if p1019_features:
                        fig = create_time_series_plot(df_out, p1019_features, "Parameter 10-19 Over Time")
                        st.plotly_chart(fig, use_container_width=True)
                
                if show_custom:
                    st.markdown("##### Custom Parameter Analysis")
                    all_params = [f for f in [f"Parameter-{i}" for i in range(1, 20)] if f in df_out.columns]
                    if all_params:
                        selected_params = st.multiselect(
                            "Select parameters",
                            all_params,
                            default=all_params[:4],
                            key="single_custom_param_select",
                        )
                        if selected_params:
                            fig = create_time_series_plot(df_out, selected_params, "Selected Parameters Over Time")
                            st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("---")
                st.markdown("####  Fault Detection Timeline")
                fig_timeline = create_fault_timeline(df_out)
                if fig_timeline:
                    st.plotly_chart(fig_timeline, use_container_width=True)
                else:
                    st.success(" No faults detected!")
                
                st.markdown("####  Confidence Over Time")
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
                st.markdown("####  Custom Feature Selection")
                all_numeric = df_out.select_dtypes(include=[np.number]).columns.tolist()
                all_numeric = [c for c in all_numeric if c not in ['Predicted_Label', 'Confidence', 'Label']]
                selected_custom = st.multiselect("Select features to plot", all_numeric, default=[], key="single_custom_select")
                if selected_custom:
                    safe_selected = [c for c in selected_custom if c in df_out.columns]
                    if safe_selected:
                        fig = create_time_series_plot(df_out, safe_selected, "Custom Features Over Time")
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("Selected features are not available in this file.")
        
        # Download
        st.markdown("---")
        st.caption(f"Download location (browser/WebView default): `{Path.home() / 'Downloads'}`")
        col1, col2, col3 = st.columns(3)
        with col2:
            st.download_button(
                " Download Full Report",
                df_out.to_csv(index=False).encode("utf-8"),
                f"{machine_id}_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "text/csv",
                use_container_width=True
            )

# FOOTER
st.markdown(f"""
<div class='ops-static-footer'>
    <div class='ops-row'>
        <span><strong>Operations Dashboard</strong> | Industrial Pump Diagnostics Platform</span>
        <span><strong>Session User:</strong> {st.session_state.username}</span>
    </div>
    <div class='ops-note'>
        Local-only operational view. Upload files, run diagnostics, and export reports on this device.
    </div>
</div>
""", unsafe_allow_html=True)





