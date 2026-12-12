"""Regression metrics for the reconstruction results: R², RMSE, MAE, MAPE."""

from __future__ import annotations

import numpy as np


def _metrics(true: np.ndarray, pred: np.ndarray) -> dict:  # General function that computes the metrics for one group
    true = np.asarray(true, dtype=float).ravel()                # Flatten the true values to 1D
    pred = np.asarray(pred, dtype=float).ravel()                # Flatten the predicted values to 1D
    residual = true - pred                                      # Residual
    ss_res = float(np.sum(residual ** 2))                       # Residual sum of squares
    ss_tot = float(np.sum((true - true.mean()) ** 2))           # Total sum of squares
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")  # Coefficient of determination
    rmse = float(np.sqrt(np.mean(residual ** 2)))               # Root mean square error
    mae = float(np.mean(np.abs(residual)))                      # Mean absolute error
    denom = np.maximum(np.abs(true), 1e-12)                     # Avoid division by zero
    mape = float(np.mean(np.abs(residual) / denom) * 100.0)     # Mean absolute percentage error
    return {"R2": r2, "RMSE": rmse, "MAE": mae, "MAPE": mape}   # Return the four metrics


def _metrics_overall(true_mag: np.ndarray, true_ang: np.ndarray,  # True magnitude/phase
                     pred_mag: np.ndarray, pred_ang: np.ndarray) -> dict:  # Predicted magnitude/phase
    """Overall error: follows the evaluation convention of the reference implementation.

    The MAG and ANG components are pooled together to compute RMSE / MAE; R² is computed column by column first,
    then the arithmetic mean is taken over all columns (equivalent to sklearn's multioutput="uniform_average").
    """
    true = np.column_stack([np.asarray(true_mag, dtype=float),   # True MAG block
                            np.asarray(true_ang, dtype=float)])  # True ANG block
    pred = np.column_stack([np.asarray(pred_mag, dtype=float),   # Predicted MAG block
                            np.asarray(pred_ang, dtype=float)])  # Predicted ANG block
    residual = true - pred                                       # Residual
    rmse = float(np.sqrt(np.mean(residual ** 2)))                # Pool all elements to compute the root mean square
    mae  = float(np.mean(np.abs(residual)))                      # Pool all elements to compute the mean of absolute values
    ss_res = np.sum(residual ** 2, axis=0)                       # Residual sum of squares of each column
    ss_tot = np.sum((true - true.mean(axis=0)) ** 2, axis=0)     # Total sum of squares of each column
    ok = ss_tot > 0                                              # Constant columns are recorded as 0, consistent with sklearn
    r2_cols = np.zeros(true.shape[1], dtype=float)               # Hold the per-column R²
    r2_cols[ok] = 1.0 - ss_res[ok] / ss_tot[ok]                  # Definition of the per-column R²
    return {"R2": float(r2_cols.mean()),                         # Arithmetic mean of the per-column R²
            "RMSE": rmse, "MAE": mae}                            # Two pooled errors


def evaluate(true_mag: np.ndarray, true_ang: np.ndarray,  # True magnitude/phase
             pred_mag: np.ndarray, pred_ang: np.ndarray) -> dict:  # Predicted magnitude/phase
    return {  # Evaluate magnitude and phase separately, plus one set of overall metrics with MAG/ANG pooled
        "magnitude": _metrics(true_mag, pred_mag),  # Magnitude metrics
        "phase": _metrics(true_ang, pred_ang),      # Phase metrics
        "overall": _metrics_overall(true_mag, true_ang,  # Overall metrics with MAG/ANG pooled
                                    pred_mag, pred_ang),
    }


def format_metrics(metrics: dict, label: str = "") -> str:  # Format the metrics as printable text
    lines = []  # Collect the output lines
    if label:   # Add a line if there is a label
        lines.append(label)  # Add the label
    for name in ("magnitude", "phase"):  # The two categories of metrics: magnitude and phase
        m = metrics[name]  # Get the current category
        lines.append(      # Compose one line
            f"  {name:10s}  R2={m['R2']:.4f}  RMSE={m['RMSE']:.4f}  "
            f"MAE={m['MAE']:.4f}  MAPE={m['MAPE']:.2f}%"
        )
    o = metrics["overall"]  # Overall metrics (consistent with the reference implementation, no MAPE)
    lines.append(           # Compose the last line
        f"  {'overall':10s}  R2={o['R2']:.4f}  RMSE={o['RMSE']:.4f}  "
        f"MAE={o['MAE']:.4f}"
    )
    return "\n".join(lines)  # Join into a multi-line string
