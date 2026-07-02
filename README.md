# 📈 Retail Demand Forecasting (M5)

An end-to-end Machine Learning pipeline designed to tackle the Kaggle M5 Forecasting Challenge. This project ingests raw retail data and deploys statistical baselines, LightGBM models, and PyTorch Deep Learning architectures to predict future demand and map it directly to actionable business inventory policies.

## 🚀 Key Features
1. **Robust Data Pipeline**: Optimized temporal memory, feature engineering (rolling windows, lags, categorical encoding), and strict time-series cross-validation.
2. **Machine Learning**: Utilizes `LightGBM` optimized for Tweedie distributions for hierarchical demand modeling.
3. **Deep Learning**: Implements multivariate `PyTorch LSTMs` with sliding window sequences, gradient clipping, and dynamic learning rate scheduling.
4. **Business Analytics**: Transforms RMSE into ROI. Generates SKU-level prescriptive actions utilizing ABC/XYZ classification and calculates expected Reorder Points.
5. **Interactive Dashboard**: A natively built multi-page `Streamlit` application for exploring statistical distributions, interacting with business recommendations, and projecting inventory savings.

## 🛠️ Architecture & Modules
- `src/data/`: Loaders, Cleaners, Mergers, and sliding-window Sequence generators.
- `src/features/`: Feature engineers strictly preventing data leakage across temporal boundaries.
- `src/models/`: Encapsulated baseline architectures, `LightGBMModel`, and `PyTorchTrainer` logic.
- `src/evaluation/`: Custom TimeSeries validation splitters and Residual analyzers.
- `src/analytics/`: Business logic translating forecasts to Safety Stock and ROI.
- `app/`: Streamlit dashboard codebase and caching utilities.

## 💻 Quick Start

### 1. Installation
Clone the repository and install the dependencies:
```bash
python -m venv .venv
# On Windows use: .venv\Scripts\activate
source .venv/bin/activate
pip install -e .[dev]
```

### 2. Execution
Run the full ML and DL modeling pipelines (configured by default to process the `CA_1` store due to memory constraints):
```bash
python run_pipeline.py
python run_dl.py
python run_analytics.py
```

### 3. Dashboard
Launch the interactive dashboard:
```bash
streamlit run app/main.py
```
Navigate to `http://localhost:8501` to view your forecast explorer and business KPIs.

## 📊 Evaluation
View our model comparisons and aggregated scores natively in [METRICS.md](METRICS.md) or via the Dashboard.

## 📝 License
This project is open-source and available under the MIT License.
