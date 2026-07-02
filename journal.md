# Project Journal

## Phase 1: Initialization (2026-07-03)
- **Status**: Completed
- **Changes**:
  - Initialized project directory structure.
  - Created `pyproject.toml` and `requirements.txt` with base dependencies and dev tools (Ruff, Pytest).
  - Configured `pytest` and `ruff` in `pyproject.toml`.
  - Created initial modules in `src/config` (dataclass-based config) and `src/utils` (logging, timing decorators).
  - Added unit tests for utilities and configuration to ensure the repository is runnable.
  - Created `README.md`, `METRICS.md`, and `.gitignore`.
  - Created data placeholders with `.gitkeep` to maintain directory structure in version control.

## Phase 1: EDA and Data Processing (2026-07-03)
- **Status**: Completed
- **Changes**:
  - Implemented `M5DataLoader` using `pyarrow` for memory-efficient ingestion.
  - Implemented `M5DataCleaner` with aggressive downcasting to `int16`, `float32`, and `category` types to handle the large M5 dataset memory footprint.
  - Handled missing events by imputing "NoEvent".
  - Implemented `M5DataMerger` to melt wide sales to long format and merge with calendar/prices.
  - Created `M5Visualizer` in `src/eda/visualize.py` for generating publication-quality static plots.
  - Created `M5Analyzer` to extract 10 business insights and key summary statistics.
  - Wrote robust unit tests for data cleaning and merging transformations.

## Phase 2: Statistical Baseline Forecasting (2026-07-03)
- **Status**: Completed
- **Changes**:
  - Implemented `ForecastModel` ABC in `src/models/base.py`.
  - Implemented `LastValueModel`, `SeasonalNaiveModel`, `MovingAverageModel` in `src/models/baselines.py`.
  - Implemented `ExponentialSmoothingModel`, `HoltModel`, `HoltWintersModel`, `ARIMAModel` in `src/models/statistical.py` using `statsmodels`.
  - Implemented evaluation metrics (RMSE, MAE, MAPE, RMSSE) in `src/evaluation/metrics.py`.
  - Developed `ModelComparer` to generate comparison tables and prediction plots.
  - Wrote unit tests for models and metrics.
  - Executed baselines on aggregated Total Demand. Holt-Winters performed the best.

## Phase 3: Feature Engineering & Machine Learning (2026-07-03)
- **Status**: Completed
- **Changes**:
  - Engineered lag (7, 14, 28) and rolling (7, 14, 28) features in `FeatureEngineer`, preventing data leakage by using grouped item shifts.
  - Extracted calendar (wday, month, events) and price (momentum, discount) features.
  - Implemented `LightGBMModel` for global item-level forecasting using Tweedie objective.
  - Implemented `TimeSeriesSplitter` for strict temporal cross-validation.
  - Conducted Feature Importance (Gain) and SHAP analysis.
  - Executed pipeline successfully on the `CA_1` store subset.

## Phase 4: Deep Learning Forecasting (2026-07-03)
- **Status**: Completed
- **Changes**:
  - Engineered `M5SequenceDataset` leveraging PyTorch `Dataset` for sliding window logic.
  - Implemented customizable `LSTMDemandForecaster` (supporting single, multi, bi-directional, and multivariate LSTM).
  - Developed `PyTorchTrainer` integrating Early Stopping, Gradient Clipping, and Learning Rate scheduling.
  - Implemented `ResidualAnalyzer` for DL residual distribution tracking.
  - Successfully executed a 28-day direct multivariate forecasting model on `CA_1` sequences using `run_dl.py`.

## Phase 5: Business Analytics Layer (2026-07-03)
- **Status**: Completed
- **Changes**:
  - Engineered `src/analytics/inventory.py` to calculate Safety Stock, Reorder Point, and Carrying Costs.
  - Implemented `SKUClassifier` to perform ABC (revenue-based) and XYZ (volatility-based) classification.
  - Developed `ActionRecommender` to assign prescriptive business rules.
  - Ran pipeline on `CA_1` generating `business_summary.csv`, projecting $2,844.18 in annual inventory savings and flagging 736 high-risk SKUs.

## Phase 6: Streamlit Dashboard (2026-07-03)
- **Status**: Completed
- **Changes**:
  - Initialized a native Streamlit multipage application.
  - Implemented `app/main.py` and modularized caching logic in `app/utils.py`.
  - Built `01_Forecast_Explorer` leveraging `plotly` for probabilistic demand distributions.
  - Built `02_Inventory_Recommendation` to expose ABC/XYZ prescriptions with CSV export.
  - Built `03_Business_KPIs` for high-level revenue and savings visualization.
  - Built `04_Model_Comparison` to seamlessly render live documentation artifacts.

## Phase 7: Repository Finalization (2026-07-03)
- **Status**: Completed
- **Changes**:
  - Enforced PEP8 standards using `ruff` and `black` across all source code and UI scripts.
  - Completed all integration tests via `pytest`.
  - Overhauled `README.md` to establish a production-grade GitHub landing page detailing architecture and run instructions.
  - Finalized `METRICS.md` with comprehensive business ROI documentation.
  - Closed the project journal. The repository is officially finalized!
