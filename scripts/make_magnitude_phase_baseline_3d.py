#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-file generator of 3D deviation plots of magnitude and phase relative to the SOC baseline.

This file does not import any other Python file in the project; it only depends on numpy, pandas, and matplotlib.

Left: log deviation of |Z| from the SOC baseline
Right: deviation of phase from the SOC baseline
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

# ----------------------------- Global constants -----------------------------
CUTOFF_HZ = 1.0
FEATURE_HZ = (1.0, 100.0, 1000.0)
SUBTABLE = "AVG"

BASELINE_LOW = "#A8C6D8"
BASELINE_HIGH = "#4C78A8"
B1_NAVY = "#264653"
B5_AMBER = "#E9A23B"
ZERO_GRAY = "#BDBDBD"

# At most 5 batteries can be plotted at the same time; the first two colors match the original B1/B5 colors.
PALETTE = (B1_NAVY, B5_AMBER, "#2A9D8F", "#C1121F", "#6A4C93")
MAX_PLOT_CELLS = len(PALETTE)


def set_style() -> None:
    """Set the fonts and axis style used for the paper figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "mathtext.fontset": "stix",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def style_3d(ax) -> None:
    """Unify the background, grid, and ticks of the 3D axes."""
    ax.xaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
    ax.xaxis.pane.set_edgecolor("0.85")
    ax.yaxis.pane.set_edgecolor("0.85")
    ax.zaxis.pane.set_edgecolor("0.85")
    ax.grid(True, color="0.9", linewidth=0.6)
    ax.tick_params(pad=1)


# ----------------------------- Data and model -----------------------------
def column(freq: float, suffix: str) -> str:
    """Generate the unified CSV column name, e.g. 1_MAG."""
    s = f"{float(freq):.6f}".rstrip("0").rstrip(".")
    return f"{s}_{suffix}"


def discover_freqs(df: pd.DataFrame) -> List[float]:
    """Parse and sort the frequencies from all frequency columns."""
    freqs = set()
    for name in df.columns:
        name = str(name)
        if "_" not in name:
            continue
        prefix, suffix = name.rsplit("_", 1)
        if suffix in ("REAL", "IMAG", "MAG", "ANG"):
            try:
                freqs.add(float(prefix))
            except ValueError:
                pass
    return sorted(freqs)


def choose_features(mid_high: Sequence[float],
                    requested: Sequence[float],
                    anchor: float) -> List[float]:
    """Select the anchor and the two feature frequencies closest to the desired values."""
    feat = [float(anchor)]
    for req in requested:
        if len(feat) >= 3:
            break
        match = float(min(mid_high, key=lambda f: abs(float(f) - float(req))))
        if not any(abs(match - f) < 1e-9 for f in feat):
            feat.append(match)
    if len(feat) < 3:
        for f in mid_high:
            if len(feat) >= 3:
                break
            if not any(abs(float(f) - x) < 1e-9 for x in feat):
                feat.append(float(f))
    return feat[:3]


@dataclass
class TransferModel:
    """Store the SOC baseline, transfer coefficients W, and phase coefficients g."""
    socs: np.ndarray
    low_freqs: List[float]
    feat_freqs: List[float]
    all_freqs: List[float]
    base_mag: np.ndarray
    base_ang: np.ndarray
    W: np.ndarray
    g: np.ndarray

    @property
    def anchor_hz(self) -> float:
        return self.feat_freqs[0]


def load_data(csv_path: str) -> pd.DataFrame:
    """Read the NVT CSV and keep only the rows with Subtable == AVG."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if "Subtable" in df.columns:
        df = df[df["Subtable"].astype(str) == SUBTABLE].copy()
    return df


def _baseline_at(socs: np.ndarray, table: np.ndarray, soc: float) -> np.ndarray:
    """Linearly interpolate the baseline on the SOC grid."""
    if soc <= socs[0]:
        return table[:, 0]
    if soc >= socs[-1]:
        return table[:, -1]
    i1 = int(np.searchsorted(socs, soc, side="left"))
    i0 = i1 - 1
    w = (soc - socs[i0]) / (socs[i1] - socs[i0])
    return (1.0 - w) * table[:, i0] + w * table[:, i1]


def fit(df: pd.DataFrame) -> TransferModel:
    """Estimate baseline, W, and g from the prior data."""
    all_freqs = discover_freqs(df)
    low = [f for f in all_freqs if f < CUTOFF_HZ]
    high = [f for f in all_freqs if f >= CUTOFF_HZ]
    if not low or not high:
        raise ValueError("empty low/high band")
    feat = choose_features(high, FEATURE_HZ, float(high[0]))

    freq_all = list(low) + list(feat)
    mag_cols = [column(f, "MAG") for f in freq_all]
    ang_cols = [column(f, "ANG") for f in freq_all]
    df = df.dropna(subset=["SOC"] + mag_cols + ang_cols).copy()

    socs = np.array(sorted(df["SOC"].unique()), dtype=float)
    base_mag = (df.groupby("SOC")[mag_cols].mean()
                .reindex(socs).to_numpy(dtype=float).T)
    base_ang = (df.groupby("SOC")[ang_cols].mean()
                .reindex(socs).to_numpy(dtype=float).T)

    base_m = np.column_stack([_baseline_at(socs, base_mag, s)
                              for s in df["SOC"].to_numpy(dtype=float)]).T
    base_a = np.column_stack([_baseline_at(socs, base_ang, s)
                              for s in df["SOC"].to_numpy(dtype=float)]).T

    mag = df[mag_cols].to_numpy(dtype=float)
    ang = df[ang_cols].to_numpy(dtype=float)

    fidx = [freq_all.index(f) for f in feat]
    lidx = list(range(len(low)))
    aidx = freq_all.index(feat[0])

    x = np.log(mag[:, fidx]) - np.log(base_m[:, fidx])
    y = np.log(mag[:, lidx]) - np.log(base_m[:, lidx])
    p = ang[:, lidx] - base_a[:, lidx]
    pan = ang[:, aidx] - base_a[:, aidx]

    design = np.column_stack([np.ones(len(x)), x])
    W, *_ = np.linalg.lstsq(design, y, rcond=None)
    den = float(np.dot(pan, pan))
    g = (pan @ p) / den if den > 1e-12 else np.zeros(len(low))

    return TransferModel(socs=socs, low_freqs=low, feat_freqs=feat,
                         all_freqs=freq_all, base_mag=base_mag,
                         base_ang=base_ang, W=W, g=g)


def predict(model: TransferModel, soc: float,
            mags: Sequence[float], ang_anchor: float):
    """Reconstruct the low frequencies from a single spectrum's SOC, feature magnitudes, and anchor phase."""
    base_m = _baseline_at(model.socs, model.base_mag, soc)
    base_a = _baseline_at(model.socs, model.base_ang, soc)
    fidx = [model.all_freqs.index(f) for f in model.feat_freqs]
    lidx = list(range(len(model.low_freqs)))
    aidx = model.all_freqs.index(model.anchor_hz)

    x = np.array([math.log(v) - math.log(float(base_m[k]))
                  for v, k in zip(mags, fidx)], dtype=float)
    dm = model.W[0] + x @ model.W[1:, :]
    mag_pred = base_m[lidx] * np.exp(dm)
    ang_pred = base_a[lidx] + model.g * (ang_anchor - base_a[aidx])
    return mag_pred, ang_pred


def _parse_cells(text: str) -> tuple:
    """Parse text like '1,2,3' into an integer tuple (1, 2, 3)."""
    return tuple(int(x) for x in str(text).replace(",", " ").split())


def _parse_floats(text: str) -> list:
    """Parse text like '0,50,100' into a list of floats."""
    return [float(x) for x in str(text).replace(",", " ").split()]


def _soc_text(vals) -> str:
    """Write an SOC sequence as compact text like '0/20/40'."""
    return "/".join(f"{float(v):g}" for v in vals)


def _soc_rows(socs: np.ndarray, wanted: Optional[Sequence[float]]):
    """Return (surface row indices, curve row indices).

    When wanted is empty, keep the original behavior: the surface uses all SOC values, and the curves/dots take every other one;
    When --soc is given, both use the selected SOC values.
    """
    n = len(socs)
    if wanted:
        idx = []
        for v in wanted:
            j = int(np.argmin(np.abs(socs - float(v))))
            if abs(float(socs[j]) - float(v)) > 1e-6:
                raise ValueError(f"SOC {v} does not exist; available: {[float(s) for s in socs]}")
            if j not in idx:
                idx.append(j)
        idx.sort()
        return idx, idx
    return list(range(n)), list(range(0, n, 2))


def _soc_note(socs: np.ndarray, surf_idx: List[int], sel_idx: List[int]) -> str:
    """Describe in the bottom note 'which SOC values are plotted'."""
    if surf_idx == list(range(len(socs))):
        return (f"low-frequency surface computed at all {len(socs)} SOC;   "
                f"lines/dots at SOC {_soc_text(socs[sel_idx])}%")
    if len(surf_idx) < 2:
        return f"SOC shown: {_soc_text(socs[sel_idx])}% (single SOC, lines only)"
    return f"SOC shown: {_soc_text(socs[surf_idx])}% (surface and lines)"


def _cell_label(cells: Sequence[int]) -> str:
    """Consecutive numbers are written as a range: B1-B3, B4-B6; otherwise they are listed one by one: B4, B6."""
    c = [int(x) for x in cells]
    if len(c) > 1 and c == list(range(c[0], c[0] + len(c))):
        return f"B{c[0]}-B{c[-1]}"
    return ", ".join(f"B{x}" for x in c)


def _train_frame(df: pd.DataFrame, train_cells: Sequence[int]) -> pd.DataFrame:
    """Pick out the batteries used to fit the SOC baseline / W / g."""
    cells = [int(c) for c in train_cells]
    if not cells:
        raise ValueError("train_cells must not be empty")
    available = set(int(c) for c in df["Battery Number"].unique())
    missing = [c for c in cells if c not in available]
    if missing:
        raise ValueError(f"Training batteries do not exist: {missing}; available: {sorted(available)}")
    out = df[df["Battery Number"].isin(cells)].copy()
    if out.empty:
        raise ValueError(f"No data for training batteries {cells}")
    return out


def _palette(n: int) -> List[str]:
    """Assign curve colors in order; supports at most MAX_PLOT_CELLS batteries."""
    if not 1 <= n <= MAX_PLOT_CELLS:
        raise ValueError(f"--cells supports 1–{MAX_PLOT_CELLS} batteries, but {n} were given")
    return list(PALETTE[:n])


def _parse_soh(text: str) -> dict:
    """Parse '4=95,5=91' into {4: 95.0, 5: 91.0}."""
    out = {}
    for item in str(text).replace(",", " ").split():
        if "=" not in item:
            raise ValueError(f"--soh requires the key=value form, got: {item}")
        key, val = item.split("=", 1)
        out[int(key)] = float(val)
    return out


def _legend_row_major(handles: List, ncol: int) -> List:
    """matplotlib fills legends column by column; after reordering they can be read 'left to right, top to bottom'."""
    n = len(handles)
    if ncol <= 1 or n <= ncol:
        return list(handles)
    base, extra = divmod(n, ncol)                 # The first extra columns each hold one more
    nrow = base + (1 if extra else 0)
    cols = [[] for _ in range(ncol)]
    for r in range(nrow):
        for c in range(ncol):
            idx = r * ncol + c
            if idx < n:
                cols[c].append(handles[idx])      # The c-th item of target row r falls in column c
    return [h for col in cols for h in col]


def _label_for(name: str, train_cells: Sequence[int], soh: Optional[dict] = None) -> str:
    """Legend text: label the 'baseline/validation' role, and append SOH if given."""
    cell = int(str(name).lstrip("B"))
    tag = "baseline" if cell in {int(c) for c in train_cells} else "validation"
    if soh and cell in soh:
        return f"{name} ({tag}, SOH {soh[cell]:g}%)"
    return f"{name} ({tag})"


def build_cell(df: pd.DataFrame, model: TransferModel, battery: int,
               base_df: Optional[pd.DataFrame] = None):
    """Get the measured, predicted, and baseline data of one battery for the 3D plots.

    base_df is used to compute the SOC baseline; by default df itself is used (i.e. the average over all batteries).
    """
    if base_df is None:
        base_df = df
    freqs = discover_freqs(df)
    socs = np.asarray(model.socs, dtype=float)
    mag_cols = [column(f, "MAG") for f in freqs]
    ang_cols = [column(f, "ANG") for f in freqs]

    bm = (base_df.groupby("SOC")[mag_cols].mean().reindex(socs)
          .to_numpy(dtype=float))
    ba = (base_df.groupby("SOC")[ang_cols].mean().reindex(socs)
          .to_numpy(dtype=float))

    sub = df[df["Battery Number"] == battery]
    mag = (sub.groupby("SOC")[mag_cols].mean().reindex(socs)
           .to_numpy(dtype=float))
    ang = (sub.groupby("SOC")[ang_cols].mean().reindex(socs)
           .to_numpy(dtype=float))

    fidx = [freqs.index(f) for f in model.feat_freqs]
    aidx = freqs.index(model.anchor_hz)
    pm = np.zeros((len(socs), len(model.low_freqs)))
    pa = np.zeros_like(pm)
    for i, s in enumerate(socs):
        pm[i], pa[i] = predict(model, s, mag[i, fidx], ang[i, aidx])

    return {"freqs": freqs, "bm": bm, "ba": ba,
            "mag": mag, "ang": ang, "pm": pm, "pa": pa, "aidx": aidx}


# ----------------------------- Plotting -----------------------------
def _save(fig, path: Path, dpi: int) -> None:
    """Save PNG only."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight")


def _draw_baseline(ax, style: str = "plane") -> None:
    """Draw the gray reference plane at Z=0."""
    x0, x1 = np.log10(0.1), np.log10(1000.0)
    xr = [x0, x1, x1, x0, x0]
    yr = [0.0, 0.0, 100.0, 100.0, 0.0]
    zeros = [0.0] * 5
    xx, yy = np.meshgrid(np.array([x0, x1]), np.array([0.0, 100.0]))
    ax.plot_surface(xx, yy, np.zeros_like(xx), color=ZERO_GRAY,
                    alpha=0.20, linewidth=0, antialiased=False)
    ax.plot(xr, yr, zeros, color="0.45", lw=0.8, ls="-")


def plot_magnitude_deviation(df: pd.DataFrame, out_dir: Path, dpi: int,
            azim: float = 120.0, elev: float = 24.0,
            baseline_style: str = "plane", font_scale: float = 1.0,
            show_formula: bool = True,
            train_cells: Sequence[int] = (1, 2, 3),
            plot_cells: Sequence[int] = (4, 5),
            soh: Optional[dict] = None,
            soc_sel: Optional[Sequence[float]] = None,
            out_name: str = "magnitude_baseline_deviation_3d.png") -> Path:
    """Figure 3: 3D log deviation of the magnitude from the SOC baseline.

    The baseline (SOC mean spectrum, W, g) is fitted using train_cells only,
    and the one or two batteries in plot_cells are plotted as validation subjects.
    """
    train_df = _train_frame(df, train_cells)
    model = fit(train_df)
    cells = {f"B{int(c)}": build_cell(df, model, int(c), base_df=train_df)
             for c in plot_cells}
    colors = dict(zip(cells, _palette(len(cells))))
    surf_alpha = 0.42 if len(cells) <= 2 else 0.25   # Lower the opacity when there are many batteries, to avoid blurring together

    freqs = next(iter(cells.values()))["freqs"]
    socs = np.asarray(model.socs, dtype=float)
    low = np.asarray(model.low_freqs, dtype=float)
    high = np.asarray([f for f in freqs if 1.0 <= f <= 1000.0], dtype=float)
    low_idx = [freqs.index(f) for f in low]
    high_idx = [freqs.index(f) for f in high]
    f_low_plot = np.append(low, 1.0)
    surf_idx, sel_idx = _soc_rows(socs, soc_sel)   # Surface rows / curve rows

    fs = float(font_scale)
    fig = plt.figure(figsize=(9.8 * (1.0 + 0.10 * (fs - 1.0)),
                             6.8 * (1.0 + 0.10 * (fs - 1.0))))
    if fs >= 1.5:
        ax = fig.add_axes([0.02, 0.24, 0.79, 0.68], projection="3d")
        legend_y = 0.15
    else:
        ax = fig.add_axes([0.02, 0.16, 0.80, 0.78], projection="3d")
        legend_y = 0.055

    _draw_baseline(ax, baseline_style)

    # The low-frequency surface uses the reconstructed values at all 11 SOC points; when --soc is given, only the selected SOC values are drawn
    Xl, Yl = np.meshgrid(np.log10(f_low_plot), socs[surf_idx])
    d_low_all = {}

    for name, color in colors.items():
        cell = cells[name]
        bm = cell["bm"]
        d_low = np.log(cell["pm"] / bm[:, low_idx])
        d_high = np.log(cell["mag"][:, high_idx] / bm[:, high_idx])
        i_anchor = freqs.index(1.0)
        d_anchor = np.log(cell["mag"][:, i_anchor] / bm[:, i_anchor])
        d_low_plot = np.column_stack([d_low, d_anchor])
        d_low_all[name] = d_low_plot

        if len(surf_idx) >= 2:      # With only one SOC the surface degenerates, so only curves are drawn
            ax.plot_surface(Xl, Yl, d_low_plot[surf_idx], color=color,
                            alpha=surf_alpha, linewidth=0,
                            antialiased=True, shade=True)

        for i in sel_idx:
            s = socs[i]
            depth = 1.0
            ax.plot(np.log10(high), np.full_like(high, s), d_high[i],
                    color=color, ls="-", lw=2.8 * depth + 0.4,
                    alpha=0.94 * depth, solid_capstyle="round")
            ax.plot(np.log10(f_low_plot), np.full_like(f_low_plot, s),
                    d_low_plot[i], color=color, ls="--", marker="o", ms=2.4,
                    lw=2.2, alpha=0.96, mfc=color, mec="white", mew=0.2)

    rows = sorted(set(surf_idx) | set(sel_idx))
    vals = [float(d[rows].min()) for d in d_low_all.values()]
    vals += [float(d[rows].max()) for d in d_low_all.values()]
    for name in cells:
        bm = cells[name]["bm"]
        dh = np.log(cells[name]["mag"][:, high_idx] / bm[:, high_idx])
        vals += [float(dh[rows].min()), float(dh[rows].max())]
    lo, hi = min(vals), max(vals)
    lo, hi = min(lo, 0.0), max(hi, 0.0)     # Keep the Z = 0 reference plane always within range
    pad = 0.06 * (hi - lo)                  # Leave a little margin above and below
    dmin, dmax = lo - pad, hi + pad

    ax.set_xlim(np.log10(0.09), np.log10(1100.0))
    ax.set_ylim(0.0, 100.0)
    ax.set_zlim(dmin, dmax)
    ax.set_xticks(np.log10([0.1, 1.0, 10.0, 100.0, 1000.0]))
    ax.set_xticklabels(["0.1", "1", "10", "100", "1000"])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.zaxis.set_major_locator(MaxNLocator(nbins=5))  # z-axis ticks adapt to the data range
    ax.set_xlabel("frequency (Hz)", labelpad=12, fontsize=10.5 * fs)
    ax.set_ylabel("SOC (%)", labelpad=14, fontsize=10.5 * fs)
    ax.set_zlabel(r"$d$", labelpad=-3, fontsize=10.0 * fs)
    ax.set_title("Log deviation from the SOC baseline", pad=12,
                 fontsize=12.0 * fs)
    ax.tick_params(labelsize=9.0 * fs)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1.50, 1.0, 0.82), zoom=1.05)
    style_3d(ax)

    handles = [Patch(facecolor=colors[n], alpha=0.80,
                     label=_label_for(n, train_cells, soh)) for n in cells]
    handles.append(Patch(facecolor=ZERO_GRAY, alpha=0.50,
                         label="baseline (Z = 0)"))
    ncol = len(handles) if len(handles) <= 3 else 3
    fig.legend(handles=_legend_row_major(handles, ncol), loc="lower center",
               ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, legend_y), fontsize=8.5 * fs)
    if fs >= 1.5:
        if show_formula:
            formula = (r"$d_i(f_j) = a_j + \sum_{k=1}^{K} W_{jk}\,"
                       r" d_i(f_k)$")
            fig.text(0.5, 0.060, formula, ha="center", va="bottom",
                     fontsize=7.8 * 1.7, color="0.15")
            note_y = 0.006
        else:
            note_y = 0.060
        explain = (f"baseline: {_cell_label(train_cells)};   "
                   f"{_soc_note(socs, surf_idx, sel_idx)}" "\n"
                   r"$f_j < 1$ Hz: surface + dashed points;  "
                   r"$f_k \geq 1$ Hz: solid lines;  dotted: 1 Hz")
        fig.text(0.5, note_y, explain, ha="center", va="bottom",
                 fontsize=7.8 * fs * 0.85, color="0.25")

    path = out_dir / out_name
    _save(fig, path, dpi)
    plt.close(fig)
    return path


def _phase_deviation(ax, model: TransferModel, cells, colors, fs: float,
                     surf_alpha: float = 0.42,
                     soc_sel: Optional[Sequence[float]] = None) -> None:
    """Draw the phase deviation on the axes of Figure 4."""
    freqs = next(iter(cells.values()))["freqs"]
    socs = np.asarray(model.socs, dtype=float)
    low = np.asarray(model.low_freqs, dtype=float)
    high = np.asarray([f for f in freqs if 1.0 <= f <= 1000.0], dtype=float)
    low_idx = [freqs.index(f) for f in low]
    high_idx = [freqs.index(f) for f in high]
    f_low_plot = np.append(low, 1.0)
    surf_idx, sel_idx = _soc_rows(socs, soc_sel)   # Surface rows / curve rows

    xx, yy = np.meshgrid(np.array([np.log10(0.1), np.log10(1000.0)]),
                         np.array([0.0, 100.0]))
    ax.plot_surface(xx, yy, np.zeros_like(xx), color=ZERO_GRAY, alpha=0.20,
                    linewidth=0, antialiased=False)
    ax.plot([np.log10(0.1), np.log10(1000.0), np.log10(1000.0),
             np.log10(0.1), np.log10(0.1)],
            [0.0, 0.0, 100.0, 100.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            color="0.45", lw=0.8, ls="-")
    ax.plot([0.0, 0.0], [0.0, 100.0], [0.0, 0.0],
            color="0.20", ls=":", lw=1.1)

    # The low-frequency surface uses the reconstructed values at all 11 SOC points; when --soc is given, only the selected SOC values are drawn
    Xl, Yl = np.meshgrid(np.log10(f_low_plot), socs[surf_idx])
    lo_all, hi_all = [], []
    for name, color in colors.items():
        cell = cells[name]
        ba = cell["ba"]
        d_low = cell["pa"] - ba[:, low_idx]
        d_high = cell["ang"][:, high_idx] - ba[:, high_idx]
        i1 = freqs.index(1.0)
        d_anchor = cell["ang"][:, i1] - ba[:, i1]
        d_low_plot = np.column_stack([d_low, d_anchor])
        lo_all.append(d_low_plot)
        hi_all.append(d_high)

        if len(surf_idx) >= 2:      # With only one SOC the surface degenerates, so only curves are drawn
            ax.plot_surface(Xl, Yl, d_low_plot[surf_idx], color=color,
                            alpha=surf_alpha, linewidth=0,
                            antialiased=True, shade=True)
        for i in sel_idx:
            s = socs[i]
            ax.plot(np.log10(high), np.full_like(high, s), d_high[i],
                    color=color, ls="-", lw=2.8, alpha=0.94,
                    solid_capstyle="round")
            ax.plot(np.log10(f_low_plot), np.full_like(f_low_plot, s),
                    d_low_plot[i], color=color, ls="--", marker="o", ms=2.4,
                    lw=2.2, alpha=0.96, mfc=color, mec="white", mew=0.2)

    rows = sorted(set(surf_idx) | set(sel_idx))
    vals = [d[rows] for d in lo_all + hi_all]
    lo = min(float(x.min()) for x in vals)
    hi = max(float(x.max()) for x in vals)
    lo, hi = min(lo, 0.0), max(hi, 0.0)     # Keep the Δφ = 0 reference plane always within range
    pad = 0.06 * (hi - lo)                  # Leave a little margin above and below
    dmin, dmax = lo - pad, hi + pad

    ax.set_xlim(np.log10(0.09), np.log10(1100.0))
    ax.set_ylim(0.0, 100.0)
    ax.set_zlim(dmin, dmax)
    ax.set_xticks(np.log10([0.1, 1.0, 10.0, 100.0, 1000.0]))
    ax.set_xticklabels(["0.1", "1", "10", "100", "1000"])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.zaxis.set_major_locator(MaxNLocator(nbins=5))  # z-axis ticks adapt to the data range
    ax.set_xlabel("frequency (Hz)", labelpad=8, fontsize=10.5 * fs)
    ax.set_ylabel("SOC (%)", labelpad=8, fontsize=10.5 * fs)
    ax.tick_params(labelsize=9.0 * fs)
    ax.view_init(elev=24, azim=120)
    ax.set_box_aspect((1.55, 1.0, 0.82), zoom=1.02)
    style_3d(ax)
    return surf_idx, sel_idx


def plot_phase_deviation(csv: str, out_dir: str, dpi: int = 600,
                                font_scale: float = 1.5,
                                show_formula: bool = True,
                                train_cells: Sequence[int] = (1, 2, 3),
                                plot_cells: Sequence[int] = (4, 5),
                                soh: Optional[dict] = None,
                                soc_sel: Optional[Sequence[float]] = None,
                                out_name: str = "phase_baseline_deviation_3d.png") -> Path:
    """Figure 4: 3D deviation of the phase from the SOC baseline."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_data(csv)
    train_df = _train_frame(df, train_cells)
    model = fit(train_df)
    cells = {f"B{int(c)}": build_cell(df, model, int(c), base_df=train_df)
             for c in plot_cells}
    colors = dict(zip(cells, _palette(len(cells))))
    surf_alpha = 0.42 if len(cells) <= 2 else 0.25   # Lower the opacity when there are many batteries, to avoid blurring together

    fs = float(font_scale)
    fig = plt.figure(figsize=(9.8 * (1.0 + 0.10 * (fs - 1.0)),
                             6.8 * (1.0 + 0.10 * (fs - 1.0))))
    ax = fig.add_axes([0.02, 0.22, 0.80, 0.72], projection="3d")
    _phase_deviation_result = _phase_deviation(ax, model, cells, colors, fs,
                                               surf_alpha, soc_sel)
    surf_idx, sel_idx = _phase_deviation_result
    ax.set_title("Phase deviation from the SOC baseline", pad=12,
                 fontsize=11.5 * fs)
    ax.set_zlabel(r"$\Delta\varphi$ (°)", labelpad=2, fontsize=10.0 * fs)

    handles = [Patch(facecolor=colors[n], alpha=0.85,
                     label=_label_for(n, train_cells, soh)) for n in cells]
    handles.append(Patch(facecolor=ZERO_GRAY, alpha=0.50,
                         label="Δφ = 0 plane"))
    ncol = len(handles) if len(handles) <= 3 else 3
    fig.legend(handles=_legend_row_major(handles, ncol), loc="lower center",
               ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, 0.15), fontsize=8.5 * fs)

    if show_formula:
        formula = (r"$\Delta\varphi_i(f_j) = g_j\,"
                   r"\Delta\varphi_i(1\,\mathrm{Hz})$")
        fig.text(0.5, 0.075, formula, ha="center", va="bottom",
                 fontsize=7.8 * 1.7, color="0.15")
        note_y = 0.006
    else:
        note_y = 0.060
    note = (f"baseline: {_cell_label(train_cells)};   "
            f"{_soc_note(np.asarray(model.socs, dtype=float), surf_idx, sel_idx)}"
            "\n"
            r"$f_j<1$ Hz: reconstructed + dashed points;   "
            r"$f_k\geq1$ Hz: measured (solid lines);   dotted: 1 Hz")
    fig.text(0.5, note_y, note, ha="center", va="bottom",
             fontsize=7.4 * fs, color="0.25", linespacing=1.3)

    path = out / out_name
    _save(fig, path, dpi)
    plt.close(fig)
    return path


def main() -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Magnitude and phase baseline-deviation 3D figures")
    parser.add_argument("--csv",
                        default=str(here.parent / "datasets" / "NVT-CHI760F-25C_aug.csv"))
    parser.add_argument("--out-dir", default=str(here.parent / "outputs"))
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--font-scale", type=float, default=1.5)
    parser.add_argument("--no-formula", action="store_true")
    parser.add_argument("--train-cells", default="1,2,3",
                        help="Comma-separated battery numbers used to fit the baseline")
    parser.add_argument("--cells", default="4,5",
                        help=f"Comma-separated, 1–{MAX_PLOT_CELLS} batteries to plot")
    parser.add_argument("--soh", default=None,
                        help="Optional: add SOH to the legend, e.g. 4=95,5=91")
    parser.add_argument("--soc", default=None,
                        help="Optional: show only these SOC values, e.g. 0,50,100; "
                             "by default the surface covers all SOC values, with one curve every 20%%")
    args = parser.parse_args()

    train_cells = _parse_cells(args.train_cells)
    plot_cells = _parse_cells(args.cells)
    if not 1 <= len(plot_cells) <= MAX_PLOT_CELLS:
        parser.error(f"--cells supports 1–{MAX_PLOT_CELLS} batteries")
    if len(set(plot_cells)) != len(plot_cells):
        parser.error("--cells contains duplicate battery numbers")
    overlap = sorted(set(train_cells) & set(plot_cells))
    if overlap:
        print("[warn] These batteries are also in the baseline: "
              + ", ".join(f"B{c}" for c in overlap)
              + "; their deviations reflect within-group dispersion and are not cross-battery validation")
    soh = _parse_soh(args.soh) if args.soh else {}
    soc_sel = _parse_floats(args.soc) if args.soc else None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_style()
    df = load_data(args.csv)

    available = {int(c) for c in df["Battery Number"].unique()}
    missing = [c for c in plot_cells if c not in available]
    if missing:
        parser.error(f"Batteries in --cells do not exist: {missing}; available: {sorted(available)}")

    if soc_sel is not None:
        socs_avail = sorted(float(s) for s in df["SOC"].unique())
        bad = [v for v in soc_sel if not any(abs(v - s) < 1e-6 for s in socs_avail)]
        if bad:
            parser.error(f"Values in --soc do not exist: {bad}; available: {socs_avail}")

    tag = "".join(f"_B{c}" for c in plot_cells)          # e.g. _B5 or _B4_B6
    if soc_sel:
        tag += "_SOC" + "_".join(f"{v:g}" for v in soc_sel)   # e.g. _SOC0_50_100
    suffix = "_noformula" if args.no_formula else ""
    mag_name = f"magnitude_baseline_deviation_3d{tag}{suffix}.png"
    phase_name = f"phase_baseline_deviation_3d{tag}{suffix}.png"

    mag_path = plot_magnitude_deviation(
        df, out_dir, args.dpi, font_scale=args.font_scale,
        show_formula=not args.no_formula,
        train_cells=train_cells, plot_cells=plot_cells, soh=soh,
        soc_sel=soc_sel, out_name=mag_name)
    print(f"[magnitude] {mag_path}")
    phase_path = plot_phase_deviation(
        args.csv, str(out_dir), args.dpi, font_scale=args.font_scale,
        show_formula=not args.no_formula,
        train_cells=train_cells, plot_cells=plot_cells, soh=soh,
        soc_sel=soc_sel, out_name=phase_name)
    print(f"[phase] {phase_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
