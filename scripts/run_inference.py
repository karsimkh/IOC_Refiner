from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.BatchNorm1d(in_dim)
        self.fc = nn.Linear(in_dim, out_dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.fc(self.norm(x))))
        return h + self.skip(x)


class MLPRegressor(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dims: List[int],
        out_dim: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        blocks = [nn.Linear(in_dim, hidden_dims[0]), nn.BatchNorm1d(hidden_dims[0]), nn.SiLU()]
        prev = hidden_dims[0]
        for h in hidden_dims[1:]:
            blocks.append(ResBlock(prev, h, dropout=dropout))
            prev = h
        blocks += [nn.Dropout(dropout), nn.Linear(prev, out_dim)]
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def resolve_best_checkpoint(checkpoints_root: Path) -> Dict[str, str]:
    manifest_path = checkpoints_root / "latest_checkpoint.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    run_dir = checkpoints_root / manifest["best_run_tag"]
    files = manifest["files"]

    return {
        "run_dir": str(run_dir),
        "mlp_model": str(run_dir / files["mlp_model"]),
        "x_scaler": str(run_dir / files["x_scaler"]),
        "y_scaler": str(run_dir / files["y_scaler"]),
        "metadata": str(run_dir / files["metadata"]),
    }


def load_bundle(checkpoints_root: Path) -> Tuple[nn.Module, object, object, List[str]]:
    paths = resolve_best_checkpoint(checkpoints_root)

    meta = json.loads(Path(paths["metadata"]).read_text(encoding="utf-8-sig"))
    feature_cols = meta["feature_cols"]
    x_scaler = joblib.load(paths["x_scaler"])
    y_scaler = joblib.load(paths["y_scaler"])

    ckpt = torch.load(paths["mlp_model"], map_location="cpu", weights_only=False)
    model = MLPRegressor(
        in_dim=ckpt["in_dim"],
        hidden_dims=ckpt["hidden_dims"],
        out_dim=ckpt["out_dim"],
        dropout=ckpt["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    return model, x_scaler, y_scaler, feature_cols


def predict_csv(
    input_csv: Path,
    output_csv: Path,
    checkpoints_root: Path,
    signal_col: str = "IO",
) -> pd.DataFrame:
    model, x_scaler, y_scaler, feature_cols = load_bundle(checkpoints_root)

    df = pd.read_csv(input_csv)
    df["DBB_PRE_CCD"] = df["DBB_PRE_CCD"].astype(str).str.strip().map({"yes": 1, "no": 0})
    df["DBB_POST_CCD"] = df["DBB_POST_CCD"].astype(str).str.strip().map({"yes": 1, "no": 0})

    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    valid = df.dropna(subset=feature_cols).copy()
    if signal_col not in valid.columns:
        raise ValueError(f"Input data must contain '{signal_col}' column")

    x_new = valid[feature_cols].values.astype(np.float32)
    x_new_scaled = x_scaler.transform(x_new).astype(np.float32)

    with torch.no_grad():
        y_scaled = model(torch.from_numpy(x_new_scaled)).cpu().numpy()

    pred = y_scaler.inverse_transform(y_scaled).ravel()
    pred = np.clip(pred, 0, None)

    out_df = pd.DataFrame(
        {
            signal_col: valid[signal_col].astype(str).values,
            "predicted_constraint": np.round(pred, 4),
        }
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MLP inference from best checkpoint manifest")
    parser.add_argument("--input", required=True, type=Path, help="Input CSV path")
    parser.add_argument("--output", required=True, type=Path, help="Output CSV path")
    parser.add_argument(
        "--checkpoints",
        default=Path("checkpoints"),
        type=Path,
        help="Checkpoints root containing latest_checkpoint.json",
    )
    parser.add_argument("--signal-col", default="IO", help="Signal column name in input file")
    args = parser.parse_args()

    out_df = predict_csv(
        input_csv=args.input,
        output_csv=args.output,
        checkpoints_root=args.checkpoints,
        signal_col=args.signal_col,
    )
    print(f"Saved {len(out_df)} predictions to {args.output.resolve()}")


if __name__ == "__main__":
    main()
