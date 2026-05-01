# Pump Vibration AI Studio (Local)

End-to-end local software for pump vibration data conversion, dataset management, training, diagnostics, inference, operations monitoring, reporting, and downloads.

This project is optimized for the **19-parameter format**:
- `Time`
- `Parameter-1` to `Parameter-19`
- optional `Label`

## 1) What This Software Covers

- Multi-user local authentication (signup/login/reset password)
- TXT-to-CSV conversion for vibration logs (19-parameter output)
- Dataset registry with versioning (`DS-xxxxx`, `v001`, `v002`, ...)
- Training workspace (supervised, neural, unsupervised)
- Super Training workspace (combo-heavy model runs)
- Model registry with filtering, rename/delete, and bundle export
- Model import for external/pretrained artifacts
- Operations dashboard (single/fleet diagnostics)
- Multi-model side-by-side compare
- Inference diagnostics with validation and unknown detection
- R&D and Data Analysis workflows for drift/pattern checks
- Logs and report/download center
- Critical alert flow when Health Index `<= 50` (visual/sound controls)

## 2) Supported Label Map

Target column is fixed as `Label` with the following mapping:

- `0` -> `Normal_Mode`
- `1` -> `Seal Failure`
- `2` -> `Bearing`
- `3` -> `Shaft Misalignment`
- `4` -> `Unbalance_impeller`
- `5` -> `Cavitation`

## 3) Quick Start (Recommended: Conda `ml_env`)

```powershell
conda create -n ml_env python=3.10 -y
conda run -n ml_env pip install -r requirements.txt
```

Run in browser mode:

```powershell
conda run -n ml_env streamlit run app.py
```

Run in desktop GUI mode (recommended for this project):

- Double-click `Launch_GUI_App.bat`
- This starts Streamlit backend in `ml_env` and opens desktop window wrapper

## 4) Launch Modes

### A) Desktop GUI Mode

- File: `Launch_GUI_App.bat`
- Uses: `desktop_gui_launcher.py`
- Environment: `ml_env`
- Intended behavior: app opens as a desktop-style window

### B) Browser Mode

- Command: `streamlit run app.py`
- Useful for development/debugging and browser dev-tools usage

## 5) Download Behavior and Paths

Two download styles exist:

1. **Browser/WebView downloads** (most `st.download_button`, Plotly camera PNG):
   - Saved to browser/WebView default downloads folder.
   - Typical Windows default: `C:\Users\<YourUser>\Downloads`
   - In Edge/Chrome, press `Ctrl + J` to open download history.

2. **Backend-generated export files** (model bundles/artifacts/reports saved on disk):
   - Saved under project data folders (see Section 11).

If a click shows activity but file is not visible:
- Check `Downloads` folder
- Check browser/WebView download history
- Check if browser asks each time for save location

## 6) Data Format Expectations

### Primary expected format

- `Time`
- `Parameter-1` ... `Parameter-19`
- optional `Label`

### Notes

- Non-numeric values are coerced where possible.
- Time/date columns are ignored automatically for training where required.
- Missing values are handled through model preprocessing pipelines.

## 7) Full Feature Guide by Navigation Section

### Home

- High-level system summary
- Current user, dataset count, model count
- Guided workflow overview

### TXT Converter

- Upload one or many `.txt` vibration files
- Parse into 19-parameter structure
- Optional time-window selection
- Optional label assignment
- Per-file preview and charts
- Register converted datasets directly
- Merge multiple converted outputs and register/download merged CSV

### Data Registry

- Register new CSV datasets
- Add new data into existing registered dataset
- Rename/delete datasets
- View dataset table with metadata
- Auto-train option after registration

### Data Analysis Studio

- Profile uploaded/selected dataset
- Missingness and duplicates summary
- Numeric feature summary
- Registry match scoring against existing datasets
- Cluster diagnostics (K-based search, silhouette, purity style checks)
- Pattern and composition analysis views

### R&D Pattern Lab

- Baseline comparison against `Vibration_19param_Default.csv`
- Old vs new distribution and drift analysis
- Label continuity checks
- Mismatch heatmaps and similarity diagnostics
- PCA projections and feature shift views

### Training Lab

- Scenario-wise training:
  - Supervised
  - Neural network
  - TensorFlow variants
  - Unsupervised
- K-fold cross-validation controls
- TensorFlow controls (epochs, batch size)
- Training progress with elapsed/ETA
- Consolidated training report and downloads
- Fit-health indicators:
  - `healthy`
  - `overfit_risk`
  - `underfit_risk`
  - `unstable_cv`

### Super Training

- High-compute combo training workspace
- Super dataset registry isolated under user scope
- Combo-wise model evaluation and ranking
- Super model registry and downloads

### Model Registry

- Unified inventory of trained/imported models
- Sort/filter by category, source, dataset, metrics, recency
- Rename and delete model artifacts
- Export selected model bundle
- Best-model cards:
  - latest
  - best F1
  - best accuracy
  - best unseen pass rate (if available)

### Import Model

- Import external model artifacts/bundles
- Validation checks for required artifact pieces
- Integrates imported models into registry + operations + inference flows

### Operations Dashboard

- Embedded execution of `dashboard.py` from inside `app.py`
- Single-pump mode:
  - prediction distribution
  - health index
  - confidence trends
  - recommendation panel
- Fleet mode:
  - multi-pump summary
  - comparative health and fault views
  - time series and combined analysis
- Per-run and fleet-level downloads
- Alert behavior:
  - critical alerts trigger when health is below threshold
  - visual + sound behavior tied to alert settings

### Multi-Model Compare

- Run same input on multiple selected models
- Side-by-side model diagnostic cards
- Comparison summary table
- Health comparison chart
- Downloads:
  - summary CSV
  - chart HTML
  - snapshot PNG (requires `kaleido`)
- Critical alert trigger integrated for low-health outputs

### Inference

- Artifact selection and deep diagnostics
- Input validation before prediction
- Inference progress + ETA
- Prediction outputs with unknown/anomaly flags
- Optional confusion/report views (when available)
- Download predictions CSV

### Reports & Downloads

- Centralized download area for:
  - datasets
  - model artifacts
  - bundles
  - training reports
  - operational summaries

### Logs

- Activity/event logs per user
- Filter by date/category/status
- Alert rows highlighted
- Download filtered or full log exports

### Help

- Operational guidance for each major section
- Alert configuration controls:
  - master trigger
  - visual toggle
  - sound toggle

## 8) Alert System Details

Alert trigger condition:

- Health Index `<= 50` (critical state)

Global toggles:

- `alert_mode_enabled`
- `alert_visual_enabled`
- `alert_sound_enabled`

Sound file:

- `nl_alert.mp3` (project root)

Behavior:

- If master alert mode is OFF, no alert banner/sound
- If visual OFF and sound ON, audio-only alert
- If visual ON, red blinking alert banner is shown

## 9) Numeric Display Policy

- App display precision is standardized to **2 decimals** for numeric UI display in tables/charts/metrics where applicable.
- Ratios are typically shown as percentages with 2 decimal places.
- Backend raw CSV data is not forcibly altered; display formatting is a UI concern.

## 10) Small-Screen (11-12 inch) vs Large-Screen Notes

The app looks best on larger displays but includes responsive handling:

- reduced block/container padding on narrower screens
- tighter spacing for metrics
- column wrapping under smaller widths

If you still see compression:

- use browser zoom out (`Ctrl` + `-`)
- keep app in full-screen window
- prefer Desktop GUI mode over heavy browser tab setup

## 11) File/Storage Layout

Top-level:

- `app.py` - main application
- `dashboard.py` - embedded operations dashboard script
- `desktop_gui_launcher.py` - desktop wrapper launcher
- `Launch_GUI_App.bat` - Windows launcher for desktop GUI mode
- `requirements.txt`
- `.streamlit/config.toml`
- `Vibration_19param_Default.csv`
- `Dataset2_order.csv`

User data folders:

- `data/auth/` - user auth data
- `data/users/<user>/...` - user registries, prefs, uploads
- `data/logs/<user>/...` - logs/inference/activity records
- `artifacts/<user>/...` - model artifacts
- `model_exports/<user>/...` - exported bundles

Core modules (`src/`):

- `auth.py`
- `config.py`
- `storage.py`
- `data_validation.py`
- `models.py`
- `training.py`
- `super_training.py`
- `inference.py`
- `model_registry.py`
- `rnd_analysis.py`
- `activity_logs.py`
- `txt_converter.py`

## 12) Dependency Notes

Major dependencies:

- `streamlit`
- `pandas`, `numpy`
- `scikit-learn`, `joblib`
- `xgboost`, `catboost`
- `tensorflow`, `scikeras`
- `plotly`, `kaleido`
- `pywebview` (desktop window mode)

Install:

```powershell
conda run -n ml_env pip install -r requirements.txt
```

Validate:

```powershell
conda run -n ml_env pip check
```

## 13) Troubleshooting

### App does not open from `Launch_GUI_App.bat`

- Ensure `ml_env` exists
- Ensure requirements are installed in `ml_env`
- Re-run from terminal to inspect error:
  - `cmd /c Launch_GUI_App.bat`

### Alert not triggering

- Check Help section toggles:
  - alert trigger ON
  - visual ON and/or sound ON
- Ensure health index is actually `<= 50`
- Confirm `nl_alert.mp3` exists for sound alerts

### Download not found after click

- Check `C:\Users\<user>\Downloads`
- Open download history (`Ctrl + J`)

### App startup feels slow

- First launch loads ML libraries and can be slower
- Keep same environment warm and avoid repeated cold starts
- Prefer desktop launcher for stable usage sessions

## 14) Private Repo Sharing Safety

Keep private data local and avoid committing user/model runtime data.

Usually safe to commit:

- source code (`app.py`, `dashboard.py`, `src/`)
- config templates
- `requirements.txt`
- `README.md`
- baseline sample files

Usually avoid committing:

- `data/`
- `artifacts/`
- `model_exports/`

## 15) Suggested Workflow

1. Convert TXT (if needed) in TXT Converter.
2. Register data in Data Registry.
3. Analyze with Data Analysis Studio.
4. Validate with R&D Pattern Lab.
5. Train in Training Lab (or Super Training for advanced combos).
6. Select/export from Model Registry.
7. Monitor in Operations Dashboard.
8. Compare models in Multi-Model Compare.
9. Run final checks in Inference.
10. Export from Reports & Downloads and audit via Logs.

