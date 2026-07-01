# Federated EV Charging Demand Prediction

This repository is for the dissertation project:

**Collaborative Without Sharing: A Federated Learning Framework for Multi-Station EV Charging Prediction**

The working dataset is the downloaded ChargePlace Scotland monthly session and charge-point performance files in `Data/`.

## First Milestone

Build a clean, reproducible demand forecasting dataset from the public session files.

Initial target:

- Forecast station-level EV charging demand.
- Use `Consum(kWh)` / `consum` as the demand value.
- Aggregate sessions by charge point and timestamp into hourly or daily demand series.
- Treat each charge point or site as a simulated federated client.

## Practical Workflow

1. Audit all raw files and schemas.
2. Normalize monthly session files into one canonical table.
3. Aggregate sessions into station-time demand.
4. Train baseline centralized forecasting models.
5. Implement federated averaging across station clients.
6. Compare centralized versus federated performance using MAE, RMSE, and convergence/communication metrics.

## Current Scripts

Run the data audit:

```powershell
python src\data_audit.py
```

The audit writes:

- `outputs/data_inventory.csv`
- `outputs/session_schema_summary.csv`

Normalize session events:

```powershell
python src\normalize_sessions.py
```

For a quick test run:

```powershell
python src\normalize_sessions.py --limit-files 3 --output processed\session_events_sample.csv
```

Aggregate normalized sessions to hourly demand:

```powershell
python src\aggregate_demand.py --input processed\session_events.csv --output processed\station_demand_hourly.csv --frequency hourly
```

The normalizer drops sessions above 500 kWh by default, because the first audit found a small number of implausible source rows. Override with `--max-energy-kwh`, or use `--max-energy-kwh 0` to disable this filter.

The full normalization can take a while because the raw XLSX files are large. The script prints progress per file. For a faster first dataset using only CSV files:

```powershell
python src\normalize_sessions.py --csv-only --output processed\session_events_csv_only.csv
```

Check whether PyTorch can see your GPU:

```powershell
python src\check_gpu.py
```

Training code should use `src.device.get_training_device()`. It returns `cuda` when PyTorch can access an NVIDIA GPU, otherwise `cpu`.

## First Modelling Run

Build a supervised dataset for the 20 most active charge points:

```powershell
python src\build_supervised_dataset.py --top-clients 20 --output processed\supervised_top20_hourly.csv
```

Train the centralized baseline:

```powershell
python src\train_centralized.py --input processed\supervised_top20_hourly.csv --epochs 3 --batch-size 4096 --output outputs\centralized_top20_metrics.json
```

Train the simulated federated model:

```powershell
python src\train_federated.py --input processed\supervised_top20_hourly.csv --rounds 3 --local-epochs 1 --batch-size 2048 --output outputs\fedavg_top20_metrics.json
```

The first validated run used `cuda` on an NVIDIA GeForce RTX 3050 Ti Laptop GPU.

Evaluate simple persistence baselines:

```powershell
python src\evaluate_naive_baselines.py --input processed\supervised_top50_hourly.csv --output outputs\naive_top50_metrics.json
```

For this zero-heavy demand dataset, log-target training is usually more stable:

```powershell
python src\train_centralized.py --input processed\supervised_top50_hourly.csv --epochs 10 --batch-size 4096 --target-transform log1p --output outputs\centralized_top50_log1p_epochs10_metrics.json
python src\train_federated.py --input processed\supervised_top50_hourly.csv --rounds 10 --local-epochs 1 --batch-size 4096 --target-transform log1p --output outputs\fedavg_top50_log1p_rounds10_metrics.json
```

Summarize all JSON results:

```powershell
python src\summarize_results.py
python src\summarize_grouped_results.py
```

Analyze client heterogeneity for the non-IID discussion:

```powershell
python src\analyze_client_heterogeneity.py --input processed\supervised_top50_hourly.csv --output outputs\client_heterogeneity_top50.csv
```

## Suggested Environment

Create a virtual environment before installing dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
