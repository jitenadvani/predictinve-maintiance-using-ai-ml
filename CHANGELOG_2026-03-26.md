# Update Notes - March 26, 2026

This update implements the requested usability and reliability changes across the main app and operations dashboard.

## 1) Time Window Selection for Upload Flows

- Added optional time-window filtering to CSV/TXT upload flows with a small toggle (`Select particular time window ...`).
- Included slider + manual start/end style behavior where time data is available.
- Applied to:
  - Main Data Registry registration upload
  - Add New Data batch upload
  - Main Inference upload
  - Multi-Model Compare input
  - Super Data Registry input
  - Super Operational Compare input
  - Super Inference input
  - Native Operations Dashboard single/fleet upload
  - Embedded `dashboard.py` single/fleet upload parser

## 2) Multi-Model Compare Alert + State Reset

- Improved per-grid critical visual alert rendering (stronger red visual block + auto-hide).
- Added auto-clear of Multi-Model Compare results when switching away from the tab.
- Cleared inline alert event key on tab switch to prevent stale alert state behavior.

## 3) Alert Controls Split in Help

- Alert configuration in Help now supports separate controls:
  - `Enable Red Alert Visual`
  - `Enable Alert Sound`
- Master trigger still available:
  - `Enable Alert Trigger (Health Index <= 50)`
- Added shared state so both app alerts and `dashboard.py` alerts follow these settings.

## 4) Super Operational Compare Diagnostics Clarified

- Detailed fault diagnostics now stay focused on the selected combo view.
- Full 6-label distribution is moved into a collapsed optional expander:
  - `Optional: Full Input Fault Distribution (all labels)`
- This reduces confusion when selected combo size is smaller (for example, combo size 4).

## 5) Stability / Guardrails

- Added empty-data guardrails after time filtering (register/inference/compare flows).
- Clear validation messages when filtered result has zero rows.

---

## Additional Update - Alert/Analysis/Operations Enhancements

### A) Alert Logs + Red Highlight
- Critical alert triggers are now logged as `category=alert`, `action=critical_alert_triggered`.
- Logs page now highlights alert rows in red for quick visibility.

### B) New Data Analysis Studio
- Added a dedicated `Data Analysis` section in main navigation.
- Supports upload/registered input, optional time-window filtering, and detailed profiling.
- Auto-checks match score against all registered datasets and shows best match.
- Enables advanced diagnostics when a strong match is found.
- Includes K-Means clustering diagnostics for data understanding:
  - auto K detection by best silhouette
  - K search table/chart
  - silhouette score
  - cluster purity
  - cluster vs label composition
  - detailed cluster-level fault profile
  - detailed fault-to-cluster spread and overlap table
  - PCA cluster projection

### C) Operations Dominant Feature Reporting
- Operations dashboard now identifies dominant feature for dominant fault.
- Dominant feature is visible in UI and exported reports.
- Fleet summary and detailed exports include dominant feature fields.
- Download Center now includes operational dominant-feature reports from activity logs.

### D) Desktop GUI Package (Native PySide6)
- Replaced the embedded Streamlit wrapper with a real native desktop application.
- Added `Desktop Application/desktop_native_app.py`.
- Native desktop app now uses backend modules in `src/` directly for:
  - login
  - dataset registry
  - training lab
  - model registry
  - inference
  - logs
- Added native runtime requirements file without Streamlit.
- Updated `Run_Desktop_App.bat` to install `PySide6` in Conda and launch the native app directly.
- Updated desktop docs and desktop requirements for the native Qt stack.
