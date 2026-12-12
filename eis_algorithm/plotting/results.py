"""Plot the reconstruction results: Bode and Nyquist plots of measured vs reconstructed data."""  # Result plotting module

from __future__ import annotations  # Deferred type annotations

from pathlib import Path  # Path handling
from typing import Optional  # Optional parameter

import matplotlib  # Plotting library
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt  # Plotting interface
import numpy as np  # Numerical computing

from ..datasets import DatasetBundle, battery_column, col, cycle_column  # Dataset and column names


def _meta_tag(row, column: Optional[str], label: str) -> Optional[str]:  # Write the metadata as a short label such as "cell 4"
    if column is None:  # The column does not exist
        return None
    value = row.get(column)
    if value is None:  # Value is missing
        return None
    try:  # Numeric: round to an integer for output
        real = float(value)
    except (TypeError, ValueError):  # Non-numeric, output as is
        return f"{label} {value}"
    if not np.isfinite(real):  # Skip NaN directly
        return None
    return f"{label} {int(round(real))}"


def plot_reconstruction(bundle: DatasetBundle, test: "object",  # Dataset and test table
                        pred_mag: np.ndarray, pred_ang: np.ndarray,  # Predicted magnitude and phase
                        out_path: Path, sample_index: int = 0,  # Output path and sample index
                        title: Optional[str] = None) -> Path:  # Optional title
    low = bundle.low_freqs  # Low-frequency target points
    anchor = bundle.anchor_freq  # Anchor frequency
    row = test.iloc[sample_index]  # Get the specified test sample

    actual_mag = np.array([row[col(f, "MAG")] for f in low], dtype=float)  # Measured low-frequency magnitude
    actual_ang = np.array([row[col(f, "ANG")] for f in low], dtype=float)  # Measured low-frequency phase
    fit_mag = np.asarray(pred_mag[sample_index], dtype=float)  # Reconstructed low-frequency magnitude
    fit_ang = np.asarray(pred_ang[sample_index], dtype=float)  # Reconstructed low-frequency phase

    pred_freqs = list(low) + [anchor]  # Reconstructed curve plus the anchor
    pred_mag_line = list(fit_mag) + [row[col(anchor, "MAG")]]  # Magnitude curve, with the measured anchor value appended
    pred_ang_line = list(fit_ang) + [row[col(anchor, "ANG")]]  # Phase curve, with the measured anchor value appended

    plot_freqs = [f for f in bundle.all_freqs if f <= anchor * 10.0]  # x-axis extends to one order of magnitude above the anchor
    full_mag = [row[col(f, "MAG")] for f in plot_freqs]  # Measured magnitude
    full_ang = [row[col(f, "ANG")] for f in plot_freqs]  # Measured phase

    real_meas = [row[col(f, "REAL")] for f in bundle.all_freqs]  # Measured real part
    imag_meas = [row[col(f, "IMAG")] for f in bundle.all_freqs]  # Measured imaginary part
    real_fit, imag_fit = [], []  # Reconstructed real/imaginary parts
    for j, _ in enumerate(low):  # Convert each low-frequency point in turn
        theta = np.radians(fit_ang[j])  # Convert the phase to radians
        real_fit.append(fit_mag[j] * np.cos(theta))  # Real part = |Z|cos(theta)
        imag_fit.append(fit_mag[j] * np.sin(theta))  # Imaginary part = |Z|sin(theta)
    real_fit.append(row[col(anchor, "REAL")])  # Append the measured anchor real part
    imag_fit.append(row[col(anchor, "IMAG")])  # Append the measured anchor imaginary part

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(15, 4.6))  # Three side-by-side subplots

    ax0.plot(plot_freqs, full_mag, "o-", color="darkblue", label="Measured", ms=3)  # Measured magnitude
    ax0.plot(pred_freqs, pred_mag_line, "s--", color="crimson", label="Reconstructed", ms=3)  # Reconstructed magnitude
    ax0.set_xscale("log")  # Logarithmic x-axis
    ax0.set_xlim(min(low), anchor * 10.0)  # x-axis range
    ax0.set_xlabel("Frequency (Hz)")  # x-axis label
    ax0.set_ylabel(r"$|Z|$ (m$\Omega$)")  # y-axis label
    ax0.set_title("Magnitude")  # Subplot title
    ax0.grid(True, which="both", ls=":", alpha=0.6)  # Grid
    ax0.legend()  # Legend

    ax1.plot(plot_freqs, full_ang, "o-", color="darkgreen", label="Measured", ms=3)  # Measured phase
    ax1.plot(pred_freqs, pred_ang_line, "s--", color="darkorange", label="Reconstructed", ms=3)  # Reconstructed phase
    ax1.set_xscale("log")  # Logarithmic x-axis
    ax1.set_xlim(min(low), anchor * 10.0)  # x-axis range
    ax1.set_xlabel("Frequency (Hz)")  # x-axis label
    ax1.set_ylabel(r"Phase $\varphi$ (°)")  # y-axis label
    ax1.set_title("Phase")  # Subplot title
    ax1.grid(True, which="both", ls=":", alpha=0.6)  # Grid
    ax1.legend()  # Legend

    ax2.plot(real_meas, imag_meas, "o-", color="darkblue", label="Measured", ms=3)  # Measured Nyquist
    ax2.plot(real_fit, imag_fit, "s--", color="crimson", label="Fitted", ms=3)  # Reconstructed Nyquist
    ax2.set_xlabel(r"$Z'$ (m$\Omega$)")  # x-axis
    ax2.set_ylabel(r"$-Z''$ (m$\Omega$)")  # y-axis
    ax2.set_title("Nyquist")  # Subplot title
    ax2.grid(True, which="both", ls=":", alpha=0.6)  # Grid
    ax2.legend()  # Legend

    soc = row.get("SOC", "?")  # SOC of the current sample
    try:  # Format SOC as an integer/short decimal
        soc_txt = f"{float(soc):g}%"
    except (TypeError, ValueError):
        soc_txt = f"{soc}"
    tags = [_meta_tag(row, battery_column(test), "cell"),      # Battery number, e.g. cell 4
            _meta_tag(row, cycle_column(test), "cycle")]       # Cycle number, e.g. cycle 5
    tags = [t for t in tags if t] + [f"SOC {soc_txt}"]         # Drop the missing items and append SOC
    fig.suptitle(title or f"{bundle.spec.label} | " + " | ".join(tags),
                 fontsize=12)  # Overall title: dataset | battery | cycle | SOC
    fig.tight_layout(rect=[0, 0, 1, 0.94])  # Leave room for the title

    out_path = Path(out_path)  # Convert to Path uniformly
    out_path.parent.mkdir(parents=True, exist_ok=True)  # Create the directory
    fig.savefig(out_path, dpi=240, bbox_inches="tight")  # Save
    plt.close(fig)  # Free the canvas
    return out_path  # Return the path
