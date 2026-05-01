import streamlit as st
import pandas as pd
import re
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# PAGE CONFIG - PROFESSIONAL THEME
# ============================================================

st.set_page_config(
    page_title="Vibration Data Converter",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS - MODERN PROFESSIONAL DESIGN
# ============================================================

st.markdown("""
<style>
    /* Import elegant fonts */
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=Work+Sans:wght@300;400;600&display=swap');
    
    /* Global styling */
    .main {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
    }
    
    /* Custom header */
    .custom-header {
        font-family: 'Playfair Display', serif;
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 50%, #06b6d4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 0.5rem;
        padding: 1rem 0;
        letter-spacing: -0.02em;
    }
    
    .custom-subtitle {
        font-family: 'Work Sans', sans-serif;
        font-size: 1.1rem;
        font-weight: 300;
        color: #64748b;
        text-align: center;
        margin-bottom: 2rem;
        letter-spacing: 0.05em;
    }
    
    /* Section headers */
    .section-header {
        font-family: 'Work Sans', sans-serif;
        font-size: 1.5rem;
        font-weight: 600;
        color: #1e293b;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #3b82f6;
        display: inline-block;
    }
    
    /* Cards */
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        border-left: 4px solid #3b82f6;
        margin: 1rem 0;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
    }
    
    /* Info boxes */
    .info-box {
        background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
        border-left: 4px solid #3b82f6;
        border-radius: 8px;
        padding: 1rem 1.5rem;
        margin: 1rem 0;
        font-family: 'Work Sans', sans-serif;
        font-size: 0.95rem;
        color: #1e40af;
    }
    
    .success-box {
        background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
        border-left: 4px solid #22c55e;
        border-radius: 8px;
        padding: 1rem 1.5rem;
        margin: 1rem 0;
        font-family: 'Work Sans', sans-serif;
        font-size: 0.95rem;
        color: #166534;
    }
    
    /* Buttons */
    .stDownloadButton > button {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-family: 'Work Sans', sans-serif;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s;
        box-shadow: 0 4px 6px -1px rgba(59, 130, 246, 0.3);
        width: 100%;
    }
    
    .stDownloadButton > button:hover {
        background: linear-gradient(135deg, #1e40af 0%, #2563eb 100%);
        box-shadow: 0 10px 15px -3px rgba(59, 130, 246, 0.4);
        transform: translateY(-2px);
    }
    
    /* Dataframe styling */
    .stDataFrame {
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    /* Sidebar */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e293b 0%, #334155 100%);
    }
    
    .css-1d391kg h1, .css-1d391kg h2, .css-1d391kg h3,
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: white !important;
        font-family: 'Work Sans', sans-serif;
    }
    
    .css-1d391kg label, [data-testid="stSidebar"] label {
        color: #e2e8f0 !important;
        font-family: 'Work Sans', sans-serif;
    }
    
    /* File uploader */
    .uploadedFile {
        border-radius: 8px;
        background: white;
        padding: 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    
    /* Divider */
    hr {
        margin: 2rem 0;
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, #3b82f6, transparent);
    }
    
    /* Graph container */
    .graph-container {
        background: white;
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# HEADER
# ============================================================

st.markdown('<h1 class="custom-header">Vibration Data Converter</h1>', unsafe_allow_html=True)
st.markdown('<p class="custom-subtitle">Professional Vibration Analysis & CSV Export Tool</p>', unsafe_allow_html=True)

# ============================================================
# CONFIG
# ============================================================

LABEL_MAP = {
    "Normal_Mode(0)": 0,
    "Seal Failure(1)": 1,
    "Bearing(2)": 2,
    "Shaft Misalignment(3)": 3,
    "Unbalance_impeller(4)": 4,
    "Cavitation(5)": 5
}

# ============================================================
# TIME NORMALIZER
# ============================================================

def normalize_time(t):
    return datetime.strptime(
        t.strip(), "%m/%d/%Y %I:%M:%S %p"
    ).strftime("%d/%m/%Y %H:%M:%S")

# ============================================================
# VIBRATION PARSER — supports both old and new parameter naming
# ============================================================

def parse_vibration(txt):
    rows = []
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    i = 0

    time_re = re.compile(r"\d+/\d+/\d+\s+\d+:\d+:\d+\s+(AM|PM)")

    # New format: Peak N Parameter-4 <freq> Parameter-5 <mag>
    peak_new_re = re.compile(
        r"Peak\s+(\d+)\s+Parameter-\d+\s+([-\d.]+)\s+Parameter-\d+\s+([-\d.]+)"
    )
    # Old format: Peak N Freq <freq> Mag <mag>
    peak_old_re = re.compile(
        r"Peak\s+(\d+)\s+Freq\s+([-\d.]+)\s+Mag\s+([-\d.]+)"
    )

    def try_float(tokens, idx):
        try:
            return float(tokens[idx])
        except (IndexError, ValueError):
            return None

    while i < len(lines):
        if time_re.match(lines[i]):
            row = {"Time": normalize_time(lines[i])}
            i += 1

            for axis in ["X", "Y", "Z"]:
                # Advance until we find the axis header
                while i < len(lines) and f"{axis} Axis" not in lines[i]:
                    i += 1
                i += 1  # skip the "X Axis:" line itself

                peaks = {}

                while i < len(lines) and not lines[i].endswith("Axis:") and not time_re.match(lines[i]):
                    line = lines[i]
                    tokens = line.split()

                    # ---- new-format scalar fields ----
                    # "Parameter-1 0.07"  (RMS)
                    # "Parameter-2 0.42"  (PP)
                    # "Parameter-3 -0.29" (Kurtosis)
                    # "Parameter-20 -5.82" (DC — ignored)
                    if re.match(r"^Parameter-(\d+)$", tokens[0]) if tokens else False:
                        param_num = int(tokens[0].split("-")[1])
                        val = try_float(tokens, 1)
                        if param_num == 1:
                            row[f"Parameter-1_{axis}"] = val   # RMS
                        elif param_num == 2:
                            row[f"Parameter-2_{axis}"] = val   # PP
                        elif param_num == 3:
                            row[f"Parameter-3_{axis}"] = val   # Kurtosis
                        # param_num == 20 is DC → ignored
                        i += 1
                        continue

                    # ---- old-format scalar fields ----
                    if line.startswith("RMS"):
                        row[f"Parameter-1_{axis}"] = try_float(tokens, 1)
                    elif line.startswith("PP"):
                        row[f"Parameter-2_{axis}"] = try_float(tokens, 1)
                    elif line.startswith("Kurtosis"):
                        row[f"Parameter-3_{axis}"] = try_float(tokens, 1)
                    # DC is ignored in both formats

                    # ---- peak lines ----
                    else:
                        m = peak_new_re.match(line)
                        if not m:
                            m = peak_old_re.match(line)
                        if m:
                            p = int(m.group(1))
                            peaks[p] = (float(m.group(2)), float(m.group(3)))

                    i += 1

                # Store peaks: Peak N → Parameter-(2N+2) for freq, Parameter-(2N+3) for mag
                # Peak 1 → Parameter-4 (freq), Parameter-5 (mag)
                # Peak 2 → Parameter-6 (freq), Parameter-7 (mag)  … etc.
                for p in range(1, 9):
                    freq_param = 2 + p * 2      # 4, 6, 8, 10, 12, 14, 16, 18
                    mag_param  = 2 + p * 2 + 1  # 5, 7, 9, 11, 13, 15, 17, 19
                    freq_key = f"Parameter-{freq_param}_{axis}"
                    mag_key  = f"Parameter-{mag_param}_{axis}"
                    row[freq_key] = peaks.get(p, (None, None))[0]
                    row[mag_key]  = peaks.get(p, (None, None))[1]

            rows.append(row)
        else:
            i += 1

    return pd.DataFrame(rows)

# ============================================================
# COLUMN REORDERING FOR 57-FEATURE FORMAT
# Parameter-1_X, Parameter-1_Y, Parameter-1_Z,
# Parameter-2_X, Parameter-2_Y, Parameter-2_Z,
# ...
# Parameter-19_X, Parameter-19_Y, Parameter-19_Z
# (Parameter-20 / DC is excluded)
# ============================================================

def reorder_columns_57(df):
    """57-feature format: Time + Parameter-1..19 each split by X/Y/Z"""
    cols = ["Time"]

    # Parameters 1-3: scalar stats (RMS, PP, Kurtosis)
    for param_num in range(1, 4):
        for ax in ["X", "Y", "Z"]:
            cols.append(f"Parameter-{param_num}_{ax}")

    # Parameters 4-19: freq/mag pairs for peaks 1-8
    for p in range(1, 9):
        freq_param = 2 + p * 2      # 4, 6, 8, 10, 12, 14, 16, 18
        mag_param  = 2 + p * 2 + 1  # 5, 7, 9, 11, 13, 15, 17, 19
        for ax in ["X", "Y", "Z"]:
            cols.append(f"Parameter-{freq_param}_{ax}")
        for ax in ["X", "Y", "Z"]:
            cols.append(f"Parameter-{mag_param}_{ax}")

    # Ensure all columns exist
    for c in cols:
        if c not in df.columns:
            df[c] = pd.NA

    return df[cols]

# ============================================================
# 19-FEATURE FORMAT CONVERTER
# Time  Parameter-1 … Parameter-19  (+ optional Label)
# Each original row → 3 rows (X, Y, Z)
# ============================================================

def convert_to_19_features(df):
    rows_19 = []

    for _, row in df.iterrows():
        for axis in ["X", "Y", "Z"]:
            new_row = {"Time": row.get("Time", pd.NA)}

            # Parameters 1-3
            for param_num in range(1, 4):
                new_row[f"Parameter-{param_num}"] = row.get(f"Parameter-{param_num}_{axis}", pd.NA)

            # Parameters 4-19 (freq/mag for peaks 1-8)
            for p in range(1, 9):
                freq_param = 2 + p * 2
                mag_param  = 2 + p * 2 + 1
                new_row[f"Parameter-{freq_param}"] = row.get(f"Parameter-{freq_param}_{axis}", pd.NA)
                new_row[f"Parameter-{mag_param}"]  = row.get(f"Parameter-{mag_param}_{axis}",  pd.NA)

            if "Label" in row:
                new_row["Label"] = row["Label"]

            rows_19.append(new_row)

    # Build ordered column list
    cols_19 = ["Time"] + [f"Parameter-{n}" for n in range(1, 20)]
    df_19 = pd.DataFrame(rows_19)
    if "Label" in df_19.columns:
        cols_19.append("Label")

    return df_19[cols_19]

# ============================================================
# ENHANCED PLOTTING
# ============================================================

def create_professional_plot(df, columns, title, color_scheme):
    """Create professional-looking plots with modern styling"""
    fig, ax = plt.subplots(figsize=(6, 3.5), facecolor='white')

    colors = {
        'Parameter-1': ['#3b82f6', '#60a5fa', '#93c5fd'],   # RMS
        'Parameter-2': ['#10b981', '#34d399', '#6ee7b7'],   # PP
        'Parameter-3': ['#f59e0b', '#fbbf24', '#fcd34d']    # Kurtosis
    }

    plot_colors = colors.get(color_scheme, ['#3b82f6', '#60a5fa', '#93c5fd'])

    for idx, c in enumerate(columns):
        if c in df.columns:
            color_idx = idx % len(plot_colors)
            ax.plot(df[c], label=c, linewidth=2, alpha=0.8, color=plot_colors[color_idx])

    ax.set_title(title, fontsize=12, fontweight='bold', color='#1e293b', pad=15)
    ax.set_xlabel('Sample', fontsize=9, color='#64748b')
    ax.set_ylabel('Value', fontsize=9, color='#64748b')

    if len(columns) <= 3:
        ax.legend(fontsize=8, framealpha=0.9, loc='best')

    ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#cbd5e1')
    ax.spines['bottom'].set_color('#cbd5e1')
    ax.tick_params(labelsize=8, colors='#64748b')

    fig.tight_layout()
    return fig

# ============================================================
# SIDEBAR CONFIGURATION
# ============================================================

st.sidebar.markdown("## ⚙️ Configuration")
st.sidebar.markdown("---")

# File prefix option
file_prefix = st.sidebar.text_input(
    "📝 Output File Prefix (optional)",
    placeholder="e.g., test_data",
    help="Leave empty to use original filename"
)

st.sidebar.markdown("---")

# Info box in sidebar
st.sidebar.markdown("""
<div style="background: rgba(59, 130, 246, 0.1); padding: 1rem; border-radius: 8px; border-left: 3px solid #3b82f6;">
    <p style="color: #e2e8f0; margin: 0; font-size: 0.85rem;">
        <strong>📌 Output Formats:</strong><br>
        • 57-feature CSV (Time + Parameter-1..19 × X,Y,Z)<br>
        • 19-feature CSV (X,Y,Z stacked rows)
    </p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# FILE UPLOADER
# ============================================================

st.markdown('<div class="info-box">📁 Upload your vibration TXT files to begin processing</div>', unsafe_allow_html=True)

uploaded_files = st.file_uploader(
    "Select Files",
    type=["txt"],
    accept_multiple_files=True,
    help="Upload one or more vibration data files in TXT format"
)

# ============================================================
# MAIN PROCESSING
# ============================================================

if uploaded_files:
    # Collectors for merged download
    all_dfs_57 = []
    all_dfs_19 = []

    for file in uploaded_files:
        st.markdown("---")

        # File header
        st.markdown(f'<div class="metric-card"><h2 style="color: #1e3a8a; margin: 0; font-family: \'Work Sans\', sans-serif;">📊 {file.name}</h2></div>', unsafe_allow_html=True)

        # Per-file label selection
        lbl_col1, lbl_col2 = st.columns([1, 2])
        with lbl_col1:
            use_label = st.checkbox(
                "🏷️ Add Label",
                value=False,
                key=f"use_label_{file.name}"
            )
        with lbl_col2:
            if use_label:
                label_value = LABEL_MAP[st.selectbox(
                    "Label Type",
                    list(LABEL_MAP.keys()),
                    key=f"label_val_{file.name}"
                )]
            else:
                label_value = None

        # Parse the file
        txt = file.read().decode()
        df = parse_vibration(txt)

        if df.empty:
            st.error("❌ No vibration data found in this file")
            continue

        # Reorder to 57-feature format
        df_57 = reorder_columns_57(df)

        # Time window selection
        st.markdown('<h3 class="section-header">⏱️ Time Window Selection</h3>', unsafe_allow_html=True)

        df_57["Time_dt"] = pd.to_datetime(df_57["Time"], format="%d/%m/%Y %H:%M:%S")
        tmin = df_57["Time_dt"].min().to_pydatetime()
        tmax = df_57["Time_dt"].max().to_pydatetime()

        # Selection method toggle
        selection_method = st.radio(
            "Selection Method",
            ["Slider (Quick)", "Precise Time Input"],
            horizontal=True,
            key=f"method_{file.name}"
        )

        if selection_method == "Slider (Quick)":
            time_list = df_57["Time_dt"].tolist()

            col1, col2 = st.columns([3, 1])
            with col1:
                start_idx, end_idx = st.slider(
                    "Select time range by sample index",
                    min_value=0,
                    max_value=len(time_list) - 1,
                    value=(0, len(time_list) - 1),
                    key=f"slider_{file.name}"
                )

                start = time_list[start_idx]
                end = time_list[end_idx]

                st.caption(f"📅 **Start:** {start.strftime('%d/%m/%Y %H:%M:%S')} | **End:** {end.strftime('%d/%m/%Y %H:%M:%S')}")

            with col2:
                total_samples = len(df_57)
                filtered_samples = end_idx - start_idx + 1
                st.metric("Total Samples", total_samples)
                st.metric("Selected", filtered_samples)

        else:  # Precise Time Input
            col1, col2, col3 = st.columns([2, 2, 1])

            with col1:
                start_date = st.date_input(
                    "Start Date",
                    value=tmin.date(),
                    min_value=tmin.date(),
                    max_value=tmax.date(),
                    key=f"start_date_{file.name}"
                )
                start_time = st.time_input(
                    "Start Time",
                    value=tmin.time(),
                    key=f"start_time_{file.name}"
                )
                start = datetime.combine(start_date, start_time)

            with col2:
                end_date = st.date_input(
                    "End Date",
                    value=tmax.date(),
                    min_value=tmin.date(),
                    max_value=tmax.date(),
                    key=f"end_date_{file.name}"
                )
                end_time = st.time_input(
                    "End Time",
                    value=tmax.time(),
                    key=f"end_time_{file.name}"
                )
                end = datetime.combine(end_date, end_time)

            with col3:
                total_samples = len(df_57)
                filtered_samples = len(df_57[(df_57["Time_dt"] >= start) & (df_57["Time_dt"] <= end)])
                st.metric("Total Samples", total_samples)
                st.metric("Selected", filtered_samples)

            if start > end:
                st.error("⚠️ Start time must be before end time!")
                start, end = tmin, tmax

        # Filter by time
        df_57 = df_57[(df_57["Time_dt"] >= start) & (df_57["Time_dt"] <= end)]
        df_57 = df_57.drop(columns="Time_dt")

        # Add label if requested
        if use_label:
            df_57["Label"] = label_value

        # ====================================================
        # VISUALIZATIONS — Parameter-1 (RMS), Parameter-2 (PP), Parameter-3 (Kurtosis)
        # ====================================================

        st.markdown('<h3 class="section-header">📈 Feature Visualization</h3>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown('<div class="graph-container">', unsafe_allow_html=True)
            fig_p1 = create_professional_plot(
                df_57,
                ["Parameter-1_X", "Parameter-1_Y", "Parameter-1_Z"],
                "Parameter-1 (RMS) Values",
                "Parameter-1"
            )
            st.pyplot(fig_p1, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="graph-container">', unsafe_allow_html=True)
            fig_p3 = create_professional_plot(
                df_57,
                ["Parameter-3_X", "Parameter-3_Y", "Parameter-3_Z"],
                "Parameter-3 (Kurtosis) Values",
                "Parameter-3"
            )
            st.pyplot(fig_p3, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col3:
            st.markdown('<div class="graph-container">', unsafe_allow_html=True)
            fig_p2 = create_professional_plot(
                df_57,
                ["Parameter-2_X", "Parameter-2_Y", "Parameter-2_Z"],
                "Parameter-2 (PP) Values",
                "Parameter-2"
            )
            st.pyplot(fig_p2, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # ====================================================
        # DATA PREVIEW - 57 FEATURE
        # ====================================================

        st.markdown('<h3 class="section-header">📄 57-Feature Data Preview</h3>', unsafe_allow_html=True)
        st.dataframe(df_57, height=300, use_container_width=True)

        # ====================================================
        # CONVERT TO 19-FEATURE FORMAT
        # ====================================================

        df_19 = convert_to_19_features(df_57)

        st.markdown('<h3 class="section-header">📄 19-Feature Data Preview</h3>', unsafe_allow_html=True)
        st.markdown('<div class="info-box">ℹ️ Format: Time + Parameter-1 to Parameter-19. Each row represents one axis (X, Y, or Z). Data from all three axes is stacked vertically with the same timestamp.</div>', unsafe_allow_html=True)
        st.dataframe(df_19, height=300, use_container_width=True)

        # ====================================================
        # FILE NAMING
        # ====================================================

        base_name = file_prefix if file_prefix else file.name.replace(".txt", "")
        filename_57 = f"{base_name}_57.csv"
        filename_19 = f"{base_name}_19.csv"

        # ====================================================
        # DOWNLOAD BUTTONS
        # ====================================================

        st.markdown('<div class="success-box">✅ Files ready for download</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.download_button(
                label=f"📥 Download {filename_57}",
                data=df_57.to_csv(index=False),
                file_name=filename_57,
                mime="text/csv",
                key=f"download_57_{file.name}"
            )

        with col2:
            st.download_button(
                label=f"📥 Download {filename_19}",
                data=df_19.to_csv(index=False),
                file_name=filename_19,
                mime="text/csv",
                key=f"download_19_{file.name}"
            )

        # Collect for merged download
        all_dfs_57.append(df_57)
        all_dfs_19.append(df_19)

    # ============================================================
    # MERGED DOWNLOAD SECTION
    # ============================================================

    if len(uploaded_files) > 0 and all_dfs_57:
        st.markdown("---")

        st.markdown("""
        <div style="background: linear-gradient(135deg, #1e293b 0%, #334155 100%);
                    border-radius: 16px; padding: 2rem; margin: 1rem 0;">
            <h2 style="color: white; font-family: 'Work Sans', sans-serif;
                       margin: 0 0 0.5rem 0; font-size: 1.8rem;">
                🗂️ Merged Dataset Download
            </h2>
            <p style="color: #94a3b8; margin: 0; font-size: 0.95rem;">
                Combines all uploaded & filtered files into a single CSV for dataset creation
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Stats row
        merged_57 = pd.concat(all_dfs_57, ignore_index=True)
        merged_19 = pd.concat(all_dfs_19, ignore_index=True)

        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            st.metric("📁 Files Merged", len(all_dfs_57))
        with mc2:
            st.metric("📊 Total Rows (57-feat)", len(merged_57))
        with mc3:
            st.metric("📊 Total Rows (19-feat)", len(merged_19))

        # Merged file naming
        merged_prefix = file_prefix + "_" if file_prefix else ""
        merged_name_57 = f"{merged_prefix}Merged_Data_57.csv"
        merged_name_19 = f"{merged_prefix}Merged_Data_19.csv"

        st.markdown(f"""
        <div class="info-box">
            📋 Files will be saved as: <strong>{merged_name_57}</strong> and <strong>{merged_name_19}</strong>
        </div>
        """, unsafe_allow_html=True)

        # Download buttons - large prominent style
        dl1, dl2 = st.columns(2)

        with dl1:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
                        border-radius: 12px; padding: 1.5rem; text-align: center; margin-bottom: 0.5rem;">
                <div style="color: white; font-size: 1.1rem; font-weight: 600;
                            font-family: 'Work Sans', sans-serif; margin-bottom: 0.25rem;">
                    57-Feature Merged CSV
                </div>
                <div style="color: #bfdbfe; font-size: 0.85rem; font-family: 'Work Sans', sans-serif;">
                    Time + Parameter-1..19 × X,Y,Z separated
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.download_button(
                label=f"📥 Download {merged_name_57}",
                data=merged_57.to_csv(index=False),
                file_name=merged_name_57,
                mime="text/csv",
                key="download_merged_57",
                use_container_width=True
            )

        with dl2:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #065f46 0%, #10b981 100%);
                        border-radius: 12px; padding: 1.5rem; text-align: center; margin-bottom: 0.5rem;">
                <div style="color: white; font-size: 1.1rem; font-weight: 600;
                            font-family: 'Work Sans', sans-serif; margin-bottom: 0.25rem;">
                    19-Feature Merged CSV
                </div>
                <div style="color: #a7f3d0; font-size: 0.85rem; font-family: 'Work Sans', sans-serif;">
                    Time + Parameter-1..19 stacked rows
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.download_button(
                label=f"📥 Download {merged_name_19}",
                data=merged_19.to_csv(index=False),
                file_name=merged_name_19,
                mime="text/csv",
                key="download_merged_19",
                use_container_width=True
            )

else:
    # Landing state
    st.markdown("""
    <div style="text-align: center; padding: 4rem 2rem; background: white; border-radius: 16px; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1); margin: 2rem 0;">
        <h2 style="color: #1e3a8a; font-family: 'Work Sans', sans-serif; margin-bottom: 1rem;">Welcome to Vibration Data Converter</h2>
        <p style="color: #64748b; font-size: 1.1rem; max-width: 600px; margin: 0 auto;">
            Upload your vibration TXT files to convert them into two formats:<br>
            <strong>57-feature CSV</strong> (Time + Parameter-1..19 × X,Y,Z separated) and<br>
            <strong>19-feature CSV</strong> (stacked X,Y,Z rows with Parameter-1..19)
        </p>
        <div style="margin-top: 2rem; padding: 1.5rem; background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%); border-radius: 12px; max-width: 500px; margin-left: auto; margin-right: auto;">
            <h3 style="color: #1e40af; margin-bottom: 1rem;">Features</h3>
            <ul style="text-align: left; color: #1e40af; list-style-position: inside;">
                <li>Time window selection with interactive slider</li>
                <li>Professional data visualization</li>
                <li>Dual CSV format export (57 & 19 features)</li>
                <li>Optional label column for ML training</li>
                <li>Custom filename prefix support</li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #94a3b8; font-size: 0.85rem; padding: 1rem; font-family: 'Work Sans', sans-serif;">
    Vibration Data Converter v2.0 | Professional Edition
</div>
""", unsafe_allow_html=True)