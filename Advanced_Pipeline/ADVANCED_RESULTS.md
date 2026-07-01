# Advanced Pipeline Results

## Architecture

Temporal Convolutional Network (TCN), trained on the laptop GPU with a 72-hour lookback window.

## Final TCN Metrics

| Metric | Value | Rating |
|---|---:|---|
| MAE | 4.070 kWh | Very Good |
| RMSE | 11.084 kWh | Mid |
| MAPE | 132.74% | Poor-to-Mid |

## Comparison

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Lightweight Centralized MLP | 4.087 | 11.052 | 152.45% |
| Lightweight FedAvg MLP | 4.145 | 11.632 | 104.67% |
| Advanced TCN | 4.070 | 11.084 | 132.74% |
| FedAvg TCN Top-50 | 4.687 | 11.951 | 153.20% |

## Takeaway

The centralized TCN achieved the best centralized MAE so far, but it did not beat the lightweight FedAvg model on MAPE. The exploratory FedAvg-TCN run worked on GPU, but performed worse and used more communication, so the lightweight MLP remains the better federated-learning deliverable.
