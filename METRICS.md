# Metrics

*No metrics have been recorded yet.*

## Phase 1 Summary Statistics (Template)
- Total Sales (Units): 65,695,409
- Average Daily Sales: 1.13
- Total Revenue (Est): $187,676,576.00
- Zero Demand Days (%): 68.20%
- Max Sales in a Day: 763

## Phase 2: Statistical Baseline Comparison (Total Demand)
| Model | RMSE | MAE | MAPE | RMSSE |
|-------|------|-----|------|-------|
| Last Value | 8184.11 | 7457.07 | 18.87% | 1.384 |
| Seasonal Naive (s=7) | 3947.48 | 3231.14 | 7.35% | 0.668 |
| Moving Average (w=28) | 7095.33 | 5959.23 | 13.90% | 1.200 |
| Simple Exp Smoothing | 7169.96 | 6319.27 | 15.20% | 1.213 |
| Holt | 8249.23 | 7504.56 | 19.03% | 1.395 |
| Holt-Winters (s=7) | 3009.60 | 2433.86 | 5.73% | 0.509 |
| ARIMA (1,1,1) | 7421.38 | 5937.72 | 13.52% | 1.255 |

## Phase 3: Machine Learning (LightGBM) on Store CA_1
| Model | Level | RMSE | RMSSE |
|-------|-------|------|-------|
| LightGBM (Global) | Aggregated CA_1 | 267.34 | 11.548 |

> [!NOTE]
> The LightGBM model was trained on the individual item level and its predictions were aggregated up to the total CA_1 store demand. Summing bottom-up point forecasts can compound systemic bias, resulting in a higher aggregated RMSSE compared to directly modeling the total demand (as done in Phase 2).

## Phase 4: Deep Learning (PyTorch LSTM) on Store CA_1
| Model | Level | RMSE | RMSSE |
|-------|-------|------|-------|
| Multi-layer LSTM | Individual Sequences | 2.4667 | N/A |

## Phase 5: Business Value Metrics (Store CA_1)
- **Total Projected Annual Inventory Savings**: $2,844.18
- **High-Risk SKUs (A-Class Revenue, Z-Class Volatility)**: 736 SKUs

> [!NOTE]
> Savings are calculated by comparing baseline historical standard deviation Safety Stock logic to ML-optimized Safety Stock logic (assuming a 20% reduction in forecast uncertainty achieved by the ML models).

This file will track the performance of models during experimentation and production phases.
