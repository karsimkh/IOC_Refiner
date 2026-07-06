# IO Constraint Prediction (ML Regression)

This repository is organized as a standard, portable release for training and inference of IO constraint prediction models.

## Repository Layout

- `notebooks/`: notebook workflow
- `scripts/`: CLI helper scripts
- `checkpoints/`: model artifacts and checkpoint manifest
- `data/samples/`: sample input CSV for quick validation
- `requirements.txt`: Python dependencies

## Selected Best Checkpoint

This release is pinned to your requested ww20 checkpoint artifacts:

- `checkpoints/ww20_best/ww20_mlp_model.pth`
- `checkpoints/ww20_best/ww20_x_scaler.joblib`
- `checkpoints/ww20_best/ww20_y_scaler.joblib`
- `checkpoints/ww20_best/ww20_model_metadata.json`

Active checkpoint is controlled by:

- `checkpoints/latest_checkpoint.json`

These files are small enough to commit directly to GitHub, so Git LFS is not required for this release.

## Quickstart

1. Create and activate a virtual environment.
2. Install dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Notebook Inference

Open and run:

- `notebooks/mlregression_recountv2_ww20_finalversion.ipynb`

Inference cell defaults to:

- Input: `data/samples/ww2602_l2mid0p_0ps_IO_detail_ML_data.csv`
- Output CSV: `outputs/mlp_predictions_only.csv`
- Output report: `outputs/mlp_predictions_only.rpt`

The `outputs/` folder is created automatically when inference runs.

## Script Inference (Optional)

```powershell
python scripts/run_inference.py --input data/samples/ww2602_l2mid0p_0ps_IO_detail_ML_data.csv --output outputs/mlp_predictions_only.csv --checkpoints checkpoints
```

The output folder is created automatically when you run inference.

