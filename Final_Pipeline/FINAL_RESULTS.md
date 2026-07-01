# Final Pipeline Results

## Headline

FedAvg achieved **4.145 kWh MAE** versus **4.087 kWh MAE** for centralized learning across 100 charge-point clients.
The absolute MAE gap is **0.058 kWh**, meaning FedAvg retained approximately **98.6%** of centralized MAE performance while keeping raw station data local.

## Final Demand Forecasting Metrics

| Model | Metric | Value | Rating |
|---|---:|---:|---|
| Centralized MLP | mae | 4.087 | Good-to-Very Good |
| Centralized MLP | rmse | 11.052 | Mid |
| Centralized MLP | mape_nonzero | 152.450 | Poor-to-Mid |
| FedAvg MLP | mae | 4.145 | Good-to-Very Good |
| FedAvg MLP | rmse | 11.632 | Mid |
| FedAvg MLP | mape_nonzero | 104.673 | Mid |
| FedAvg MLP | selected_communication_mb | 2.510 | Very Good |
| FedAvg MLP | full_exploration_communication_mb | 25.096 | Very Good |

## Final Peak-Risk Metrics

| Model | Metric | Value | Rating |
|---|---:|---:|---|
| Centralized Peak MLP | roc_auc | 0.837 | Good |
| Centralized Peak MLP | pr_auc | 0.210 | Mid |
| Centralized Peak MLP | selected_precision | 0.205 | Poor-to-Mid |
| Centralized Peak MLP | selected_recall | 0.437 | Mid |
| Centralized Peak MLP | selected_f1 | 0.279 | Mid |
| FedAvg Peak MLP | roc_auc | 0.804 | Good |
| FedAvg Peak MLP | pr_auc | 0.169 | Poor-to-Mid |
| FedAvg Peak MLP | selected_precision | 0.168 | Poor-to-Mid |
| FedAvg Peak MLP | selected_recall | 0.451 | Mid |
| FedAvg Peak MLP | selected_f1 | 0.245 | Poor-to-Mid |
| FedAvg Peak MLP | communication_mb | 28.168 | Very Good |

## Model Selection

- Centralized best epoch: `6`.
- FedAvg best round: `1`.
- FedAvg selected communication cost: `2.510 MB`.
- FedAvg full 10-round exploration cost: `25.096 MB`.

## Saved Weights

- `models/centralized_final.pt`
- `models/fedavg_final.pt`

## Figures

- `figures/final_regression_metrics.png`
- `figures/centralized_validation_history.png`
- `figures/fedavg_convergence_val_mae.png`
- `figures/fedavg_convergence_val_rmse.png`
- `figures/fedavg_convergence_val_mape_nonzero.png`
- `figures/fedavg_convergence_communication_mb.png`
- `figures/final_peak_metrics.png`
