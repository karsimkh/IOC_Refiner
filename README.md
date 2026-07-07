# IOC Refiner — IO Constraint Predictor

A ready-to-use tool that predicts **IO constraints** from a CSV of signal features. Prepare your own CSV following the provided sample, point the tool at it, and read the results — no machine-learning knowledge required.

---

## What does it do?

You give it a CSV describing your IO signals (gate counts, slack, clock cycle, etc.), and it produces a new CSV with one predicted constraint value per signal.

- **Input:** a CSV file (see [format](#input-csv-format) below)
- **Output:** a CSV with two columns — `IO` (signal name) and `predicted_constraint`

The trained model ships with the repo (in `checkpoints/`), so there is nothing to train.

---

## 1. One-time setup

You need **Python 3.9 or newer** installed. Then, in PowerShell:

```powershell
# 1. Go into the project folder
cd path\to\IOC_Refiner

# 2. Create a virtual environment (isolated Python for this project)
python -m venv .venv

# 3. Activate it
.\.venv\Scripts\Activate.ps1

# 4. Install the required packages
pip install -r requirements.txt
```

That's it — you only do this once.

> **Tip:** every new PowerShell session, re-run step 3 (`.\.venv\Scripts\Activate.ps1`) before using the tool.

---

## 2. Run a prediction

The simplest way — use the provided sample file to check everything works:

```powershell
python scripts/run_inference.py --input data/samples/IO_detail_ML_newdata.csv --output outputs/predictions.csv
```

When it finishes you'll see a message like:

```
Saved 4 predictions to C:\...\IOC_Refiner\outputs\predictions.csv
```

Open `outputs/predictions.csv` in Excel or any text editor to see the results.

### Using your own data

Replace the `--input` path with your own CSV:

```powershell
python scripts/run_inference.py --input path\to\your_data.csv --output outputs\my_predictions.csv
```

The `outputs/` folder is created automatically.

---

## Input CSV format

Your input CSV must contain these columns (the sample file [data/samples/IO_detail_ML_newdata.csv](data/samples/IO_detail_ML_newdata.csv) is a working example):

| Column | Type | Description |
|---|---|---|
| `IO` | text | Port name (used as a label in the output) |
| `PRE_CCD` | number | Pre CCD count |
| `DBB_PRE_CCD` | `yes` / `no` | Is the DBB contributing the Pre CCD? |
| `DBB_GateCount` | number | DBB contributed gate count inside the timing path |
| `DBB_GateCount_ratio` | number | DBB GC vs total GC of the timing path |
| `DBB_slack` | number | DBB contributed slack |
| `DBB_slack_ratio` | number | DBB slack vs total slack |
| `Data_arrival` | number | Data arrival of the signal path |
| `Data_required` | number | Data required of the signal path |
| `DBB_Bad_RC` | number | Bad net RC contributed by DBB (> 0.020 ps) |
| `DBB_AC_cell` | number | Slow AC cells contributed by DBB |
| `POST_CCD` | number | Post CCD count |
| `DBB_POST_CCD` | `yes` / `no` | Is the DBB contributing the Post CCD? |
| `Clock_Cycle` | number | Number of clock cycles of the timing path |
| `Slack` | number | Timing path slack |

Rows with missing or non-numeric values in the required columns are automatically skipped.

---

## Output

`outputs/predictions.csv` contains:

| Column | Meaning |
|---|---|
| `IO` | The signal name from your input |
| `predicted_constraint` | The predicted IO constraint value (rounded to 4 decimals, never negative) |

---

## Project layout

```
IOC_Refiner/
├── scripts/run_inference.py                       # The command you run
├── checkpoints/                                   # Pre-trained model (do not modify)
│   ├── latest_checkpoint.json                     # Points to the active model
│   └── ww20_best/                                 # Model files
├── data/samples/                                  # Example input CSVs
├── notebooks/
│   ├── ml_regression_train.ipynb                  # Training workflow (for ML users)
│   └── PID_execute_with_relaxation.ipynb          # Reference-only PID optimization loop
├── requirements.txt                               # Python packages needed
└── README.md
```

---

## Troubleshooting

**`python: command not found`** — Install Python from https://www.python.org/downloads/ and make sure "Add Python to PATH" is checked.

**`cannot be loaded because running scripts is disabled on this system`** (when activating `.venv`) — In PowerShell run once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

**`Input data must contain 'IO' column`** — Your CSV is missing the `IO` column, or the header row is not the first line.

**Empty output / far fewer rows than expected** — Some rows had missing or non-numeric values in required columns and were skipped. Check your CSV for blanks or text where numbers are expected.

---

## For advanced users

- The notebook [notebooks/ml_regression_train.ipynb](notebooks/ml_regression_train.ipynb) shows the full training workflow.
- The active model is selected by [checkpoints/latest_checkpoint.json](checkpoints/latest_checkpoint.json). To swap models, edit that manifest to point at a different subfolder in `checkpoints/`.
- `python scripts/run_inference.py --help` lists all options (e.g. `--signal-col` to rename the ID column, `--checkpoints` to point at a different checkpoints root).

---

## PID optimization reference (read-only)

The notebook [notebooks/PID_execute_with_relaxation.ipynb](notebooks/PID_execute_with_relaxation.ipynb) is included **as a reference implementation only** — it shows how the MLP's predicted IO constraints can be iteratively refined with a vectorised PID controller (with dead-band and constraint relaxation for over-meeting IOs).

**Important — this notebook is not runnable out of the box:**

- The optimization loop is driven by real timing slack from an **FCT (Full-Chip Timing) run**, which is part of an internal, confidential design flow that cannot be shared publicly.
- You must run your own FCT flow to produce the per-IO slack values (`New_Slack`) and feed them back into the state CSV between iterations.
- Everything else in the notebook — the PID controller, dead-band logic, relaxation rule, state file format — is fully documented and free to adapt to your own timing-closure flow.

Typical usage pattern:

1. Run `scripts/run_inference.py` to get the initial per-IO constraint prediction.
2. Apply those constraints in your own FCT/STA flow and export the resulting slack per IO.
3. Feed the slack back into the PID notebook to compute the next iteration's constraints.
4. Repeat until convergence (WNS within dead-band, or failing-IO count stops improving).
