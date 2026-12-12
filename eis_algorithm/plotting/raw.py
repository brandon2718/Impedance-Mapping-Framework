"""Plot raw EIS data (Nyquist / magnitude / phase)."""  # Raw data plotting module

from __future__ import annotations  # Deferred type annotations

from pathlib import Path  # Path handling
from typing import Optional  # Optional parameter type

import matplotlib  # Plotting library
matplotlib.use("Agg")  # Use a non-interactive backend, convenient for saving figures
import matplotlib.pyplot as plt  # Plotting interface
import numpy as np  # Numerical computing
from matplotlib.cm import ScalarMappable  # Colorbar mapping
from matplotlib.colors import Normalize  # Value normalization

from ..datasets import DatasetBundle, battery_column, cycle_column, col  # Dataset and column-name utilities


def _pick(df, column, wanted):  # Pick one value from a column and filter by it
    if column is None:  # The column does not exist
        return None, df  # No filtering
    values = sorted(df[column].dropna().unique().tolist())  # List the available values
    if not values:  # No valid values
        return None, df  # No filtering
    value = values[0] if wanted is None else wanted  # Take the first one if unspecified
    if value not in values:  # The specified value does not exist
        value = values[0]  # Fall back to the first one
    return value, df[df[column] == value]  # Return the selected value and the corresponding rows


def plot_raw_data(bundle: DatasetBundle, out_path: Path,  # Dataset and output path
                  cell: Optional[int] = None,  # Battery number
                  cycle: Optional[int] = None) -> Path:  # Cycle number
    df = bundle.df.copy()  # Make a copy, to avoid modifying the original data
    bcol = battery_column(df)  # Automatically find the battery column
    ccol = cycle_column(df)  # Automatically find the cycle column

    cell_value, df = _pick(df, bcol, cell)  # Filter by battery
    cycle_value, df = _pick(df, ccol, cycle)  # Filter by cycle
    if df.empty:  # Empty after filtering
        raise ValueError("No raw rows match the requested cell/cycle")  # Raise an error

    socs = sorted(df["SOC"].dropna().unique().tolist())  # All SOC values
    norm = Normalize(vmin=min(socs), vmax=max(socs) if len(socs) > 1 else min(socs) + 1)  # SOC color range
    cmap = plt.get_cmap("viridis")  # Use the viridis colormap

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))  # Three side-by-side subplots
    ax_ny, ax_mag, ax_ang = axes  # Correspond to Nyquist, magnitude, and phase respectively

    for soc in socs:  # Plot a curve for each SOC
        row = df[df["SOC"] == soc].iloc[0]  # Take the first spectrum of this SOC
        real = np.array([row[col(f, "REAL")] for f in bundle.all_freqs], dtype=float)  # Real part
        imag = np.array([row[col(f, "IMAG")] for f in bundle.all_freqs], dtype=float)  # Imaginary part
        mag = np.array([row[col(f, "MAG")] for f in bundle.all_freqs], dtype=float)  # Magnitude
        ang = np.array([row[col(f, "ANG")] for f in bundle.all_freqs], dtype=float)  # Phase
        color = cmap(norm(soc))  # Color corresponding to the current SOC
        ax_ny.plot(real, imag, "o-", ms=2.5, lw=1.0, color=color, alpha=0.85)  # Nyquist curve
        ax_mag.semilogx(bundle.all_freqs, mag, "o-", ms=2.2, lw=1.0, color=color, alpha=0.85)  # Magnitude Bode
        ax_ang.semilogx(bundle.all_freqs, ang, "o-", ms=2.2, lw=1.0, color=color, alpha=0.85)  # Phase Bode

    ax_ny.set_xlabel(r"$Z'$ (m$\Omega$)")  # Nyquist x-axis
    ax_ny.set_ylabel(r"$-Z''$ (m$\Omega$)")  # Nyquist y-axis
    ax_ny.set_title("Nyquist")  # Nyquist title
    ax_mag.set_xlabel("Frequency (Hz)")  # Magnitude x-axis
    ax_mag.set_ylabel(r"$|Z|$ (m$\Omega$)")  # Magnitude y-axis
    ax_mag.set_title("Magnitude")  # Magnitude title
    ax_ang.set_xlabel("Frequency (Hz)")  # Phase x-axis
    ax_ang.set_ylabel(r"Phase $\varphi$ (°)")  # Phase y-axis
    ax_ang.set_title("Phase")  # Phase title
    for ax in axes:  # Unified grid for the three subplots
        ax.grid(True, which="both", ls=":", alpha=0.5)  # Turn on the major/minor grid

    tag = []  # Record the filter conditions
    if cell_value is not None:  # Has a battery number
        tag.append(f"cell {cell_value}")  # Add to the description
    if cycle_value is not None:  # Has a cycle number
        tag.append(f"cycle {cycle_value}")  # Add to the description
    subtitle = ", ".join(tag) if tag else "all rows"  # Compose the subtitle
    fig.suptitle(f"{bundle.spec.label} raw data ({subtitle})", fontsize=12, y=0.98)  # Overall title
    fig.subplots_adjust(left=0.06, right=0.88, bottom=0.16, top=0.84, wspace=0.28)  # Leave room for the colorbar
    cax = fig.add_axes([0.90, 0.16, 0.015, 0.68])  # Colorbar position
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,  # Draw the SOC colorbar
                 label="SOC (%)")  # Colorbar label

    out_path = Path(out_path)  # Convert to Path uniformly
    out_path.parent.mkdir(parents=True, exist_ok=True)  # Create the output directory
    fig.savefig(out_path, dpi=240, bbox_inches="tight")  # Save the figure
    plt.close(fig)  # Close the figure to free memory
    return out_path  # Return the saved path
