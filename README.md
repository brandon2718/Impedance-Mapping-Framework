# Low-frequency EIS reconstruction — modular


Reconstruct the low-frequency part (< 1 Hz) of an electrochemical impedance spectrum from the mid/high-frequency part (>= 1 Hz). The core is a small, closed-form transfer model: an SOC-averaged baseline spectrum, a linear map from three mid-frequency log-magnitude deviations to every low-frequency point, and a single decaying phase gain.

No black box: the whole model is fitted with one least-squares solve plus one scalar regression per output frequency, which makes it easy to inspect, to compare against ML baselines, and to compile
into firmware.

## Layout

```text
EIS_lowfreq_modular/
├── eis_algorithm/
│   ├── config.py          # dataset registry, cutoff, feature requests, split constants
│   ├── datasets.py        # loading, normalisation, frequency split, train/test split
│   ├── math_model.py      # TransferModel: the core algorithm (no plotting, no CLI)
│   ├── metrics.py         # R2 / RMSE / MAE / MAPE, in three views
│   ├── MLbaselines.py     # optional RF / Ridge / MLP / GB / SVR / XGBoost
│   ├── workflow.py        # load -> split -> fit -> predict -> evaluate
│   └── plotting/
│       ├── results.py     # measured vs reconstructed Bode / Nyquist
│       └── raw.py         # raw spectra by cell / cycle / SOC
├── scripts/
│   ├── run_math_model.py              # main entry: metrics (+ optional ML, plots)
│   ├── plot_raw_data.py               # raw-data figure only
│   ├── make_magnitude_phase_baseline_3d.py   # 3D deviation surfaces
│   └── export_lf_model_c.py           # export the model as a C table for firmware
├── datasets/              # the five CSV files
├── outputs/               # figures and exported model files
├── requirements.txt
└── README.md
```


## Install

```bash
python -m pip install -r requirements.txt
```

## Quick start

```bash
# metrics only (default dataset: nvt)
python scripts/run_math_model.py --dataset nvt

# same, plus a reconstruction figure -> outputs/reconstruction_nvt.png
python scripts/run_math_model.py --dataset nvt --plot --sample-index 0

# raw spectra -> outputs/raw_nvt.png
python scripts/plot_raw_data.py --dataset nvt --cell 1 --cycle 2

# optional ML baseline on the same split
python scripts/run_math_model.py --dataset nvt --model xgb

# 3D deviation surfaces (Fig. 3 / Fig. 4 in the paper)
python scripts/make_magnitude_phase_baseline_3d.py --cells 4,5 --soh 4=95,5=91 --no-formula

# export the fitted model as a C table for the MCU
python scripts/export_lf_model_c.py --train-cells 1,2,3 --features 4,100,1000
```

## Datasets

| key | file | rows | frequency points | low-freq targets | feature points | cells |
|---|---|---|---|---|---|---|
| `nvt` | `NVT-CHI760F-25C_aug.csv` | 3168 | 64 (0.1–17.8 kHz) | 12 (0.1–0.8254 Hz) | 1 / 100 / 976.6 Hz | 6 |
| `mls` | `MLS_25C_ML_Data_user_aug.csv` | 1759 | 64 (0.1–17.8 kHz) | 12 (0.1–0.8254 Hz) | 1 / 100 / 976.6 Hz | 8 |
| `michigan` | `Michigan_EIS_BOL.csv` | 60 | 50 (0.1–10 kHz) | 10 (0.1–0.83 Hz) | 1.05 / 91 / 954 Hz | 5 |
| `stanford` | `Stanford_EIS.csv` | 223 | 43 (0.01–10 kHz) | 15 (0.01–0.998 Hz) | 1.4 / 99.7 / 1001 Hz | 6 |
| `lfp` | `LFP_IFR14500_EIS_data.csv` | 440 | 28 (0.01–1 kHz) | 10 (0.01–0.8 Hz) | 1 / 100 / 1000 Hz | 11 |

Column names are normalised on load: `ReZ`/`ImZ`/`|Z|`/`Phase(Z)` become `REAL`/`IMAG`/`MAG`/`ANG`, Stanford and Michigan have their imaginary part sign and units converted (Ω → mΩ), and Michigan's `Group` label is turned into a numeric `Battery Number`.

## Data split

All five datasets default to a **cell-level split**: whole cells are held out, so no spectrum from a validation cell ever contributes to the baseline or to the fitted coefficients. The mapping lives in `eis_algorithm/datasets.py`:

```python
CELL_SPLITS = {
    "nvt":      ((1, 2, 3), (4, 5, 6)),
    "mls":      ((1, 2, 3, 4, 5), (6, 7, 8)),
    "michigan": ((1, 2, 3), (4, 5)),
    "stanford": ((1, 2, 3), (4, 5, 6)),
    "lfp":      ((1, 2, 3, 4, 5, 6, 7), (8, 9, 10, 11)),
}
```

| dataset | train cells | test cells | rows (train / test) |
|---|---|---|---|
| `nvt` | 1–3 | 4–6 | 1584 / 1584 |
| `mls` | 1–5 | 6–8 | 1099 / 660 |
| `michigan` | 1–3 | 4–5 | 36 / 24 |
| `stanford` | 1–3 | 4–6 | 108 / 115 |
| `lfp` | 1–7 | 8–11 | 280 / 160 |

Change a tuple to try another combination; comment out the block to fall back to a random 8:2 split (only then do `--test-size` / `--random-state` have any effect).

## Model

For a spectrum with SOC *s*, let `b_mag(s, f)` and `b_ang(s, f)` be the mean spectrum of the training cells at that SOC node (linearly interpolated between nodes, clamped outside the grid).

```
d_k  = ln|Z(f_k)| - ln b_mag(s, f_k)        # k = 1..3, feature points
Δm_j = W_0j + Σ_k W_kj · d_k                # j = 1..12, low-frequency outputs
|Z|_j = b_mag(s, f_j) · exp(Δm_j)
Δφ_a  = φ(anchor) - b_ang(s, anchor)
φ_j   = b_ang(s, f_j) + g_j · Δφ_a
```

`W` is one least-squares solve over all training spectra; `g` is a single scalar per output frequency, fitted through the origin. The anchor is the lowest feature point (1 Hz for NVT), so the reconstructed band and the measured band meet continuously at the anchor.

## Metrics

Three views are printed for every run:

- `magnitude` — R² / RMSE / MAE / MAPE over all low-frequency magnitudes;
- `phase` — the same for phase (degrees);
- `overall` — magnitude and phase pooled together, with R² averaged per column.

The `overall` row follows the reference implementation and is meant for comparing models on the same data. Its RMSE mixes mΩ and degrees, so it has no physical unit, and its R² is not comparable with the `magnitude` / `phase` rows.

## Results (default cell splits)

| dataset | MAG R² | ANG R² | overall R² | MAG RMSE | ANG RMSE | overall RMSE |
|---|---|---|---|---|---|---|
| nvt | 0.9945 | 0.9140 | 0.8471 | 0.847 | 0.573 | 0.723 |
| mls | 0.9894 | 0.9961 | 0.9935 | 0.234 | 0.216 | 0.225 |
| michigan | 0.9646 | 0.9841 | 0.9677 | 1.875 | 0.370 | 1.351 |
| stanford | 0.9787 | 0.9960 | 0.9783 | 0.453 | 0.259 | 0.369 |
| lfp | 0.8743 | 0.9897 | 0.9203 | 13.708 | 0.742 | 9.708 |

## Scripts

### `scripts/run_math_model.py`

| option | meaning |
|---|---|
| `--dataset` | `nvt` (default), `mls`, `michigan`, `stanford`, `lfp` |
| `--test-size`, `--random-state` | only used by the fallback random split |
| `--model` | run one ML baseline on the same split: `rf`, `ridge`, `mlp`, `gb`, `svr`, `xgb` |
| `--plot` | save `reconstruction_<dataset>.png` (title prints cell / cycle / SOC) |
| `--raw-plot`, `--raw-cell`, `--raw-cycle` | save `raw_<dataset>.png` |
| `--sample-index` | which row of the test set to plot (0-based) |
| `--out-dir` | figure directory (default `outputs/`) |

### `scripts/make_magnitude_phase_baseline_3d.py`

Draws the 3D magnitude / phase deviation surfaces against an SOC baseline. All shapes are native matplotlib artists; output is PNG only.

| option | meaning |
|---|---|
| `--train-cells` | cells used to fit the baseline (default `1,2,3`) |
| `--cells` | one to five cells to draw (default `4,5`) |
| `--soh` | optional legend labels, e.g. `4=95,5=91` |
| `--soc` | show only selected SOC levels, e.g. `0,50,100` (default: all 11 for the surface, every 20 % for the lines) |
| `--no-formula` | drop the formula line |

### `scripts/export_lf_model_c.py`

Exports the fitted tables as `eis_lf_model.c`, in exactly the format used by the MCU code (`g_eis_lf_model` + the `EISLowFrequencyModel` descriptor). The estimator side needs no change.

| option | meaning |
|---|---|
| `--features` | three feature frequencies, snapped to the nearest grid points (default `1,100,1000` → `1 / 100 / 976.6`, anchor 1 Hz, 12 outputs) |
| `--train-cells` | `1,2,3` for the cross-cell model, or `all` (default) |
| `--phase-sign` | `-1` (default) exports phase as `atan2(Z'', Z')`; `+1` keeps the CSV convention (`atan2(-Z'', Z')`) |
| `--subtable` | `AVG` (default, 792 rows for NVT) or `all` |
| `--clamp` | guard on the log-magnitude deviation (default `2.0`) |

The output frequency list always ends just below the anchor. Because the anchor is the first feature frequency, `--features 4,100,1000` (snapped to 3.831 Hz) also widens the reconstructed band: 19 points up to 3.162 Hz instead of 12 points up to 0.8254 Hz.
