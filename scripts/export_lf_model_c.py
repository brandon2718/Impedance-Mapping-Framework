#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export eis_lf_model.c for the firmware (Residual Transfer V1).

The generated content has the same format as ``EIS for EIS/sss/eis_lf_model.c``: 5 read-only tables + 1 descriptor,
so it can be dropped in as a replacement; the C-side code does not need to change.

Relationship to the training script
----------------
The table contents are equivalent to ``eis_algorithm.math_model.TransferModel.fit()``:

    baseline(s, f) = mean spectrum of the training batteries at this SOC node
    |Z|(f_j)       = baseline_mag(s, f_j) * exp(bias_j + Σ_k w_jk * d_k)
    φ(f_j)         = baseline_ang(s, f_j) + g_j * (φ_anchor - baseline_ang(s, 1Hz))
    d_k            = ln(|Z|_k) - ln(baseline_mag(s, f_k))

Phase sign
--------
``--phase-sign`` acts on ``base_phase`` (default -1, i.e. negated as a whole on export):

* ``+1``: same sign as the ANG column of the NVT CSV, i.e. ``atan2(-Z'', Z')``, capacitive is positive;
* ``-1``: negated, i.e. ``atan2(Z'', Z')``, capacitive is negative (the convention most AFEs output directly).

``phase_decay`` (g_j) does not change with the sign: the phase is flipped as a whole, and g is a dimensionless slope.
**Upstream must pass the 1 Hz anchor phase using the same convention as base_phase**, otherwise the anchor deviation will double.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eis_algorithm.datasets import col, load_bundle  # noqa: E402

# Short names used in the frequency-point comments (consistent with the firmware comments)
FREQ_LABEL = {
    0.1: "0.1 Hz", 0.1212: "0.1212 Hz", 0.1468: "0.1468 Hz", 0.1778: "0.1778 Hz",
    0.2154: "0.2154 Hz", 0.261: "0.261 Hz", 0.3162: "0.3162 Hz",
    0.3831: "0.3831 Hz", 0.4642: "0.4642 Hz", 0.5623: "0.5623 Hz",
    0.6813: "0.6813 Hz", 0.8254: "0.8254 Hz", 1.0: "1 Hz", 100.0: "100 Hz",
    976.6: "976.6 Hz",
}


def _fmt(value: float) -> str:
    """Output as a C float literal (9 significant digits are enough for a float32 round trip)."""
    text = f"{float(value):.9g}"
    if "e" not in text and "." not in text:
        text += ".0"
    return text + "f"


def _label(freq: float) -> str:
    """Short label for a frequency; falls back to %g if not found."""
    for key, name in FREQ_LABEL.items():
        if abs(float(freq) - key) < 1e-9:
            return name
    return f"{float(freq):g} Hz"


def fit_tables(df, low, feat):
    """Estimate baseline, W and g, and return all the arrays needed for export."""
    freqs_all = list(low) + list(feat)
    socs = np.array(sorted(df["SOC"].unique()), dtype=float)

    mag = df[[col(f, "MAG") for f in freqs_all]].to_numpy(dtype=float)
    ang = df[[col(f, "ANG") for f in freqs_all]].to_numpy(dtype=float)

    base_mag = (df.groupby("SOC")[[col(f, "MAG") for f in freqs_all]].mean()
                .reindex(socs).to_numpy(dtype=float))
    base_ang = (df.groupby("SOC")[[col(f, "ANG") for f in freqs_all]].mean()
                .reindex(socs).to_numpy(dtype=float))

    # Each spectrum's own SOC baseline (coincides with this SOC node, since the baseline is grouped by SOC)
    pos = {s: i for i, s in enumerate(socs)}
    rows = np.array([pos[s] for s in df["SOC"].to_numpy(dtype=float)])
    bm = base_mag[rows]
    ba = base_ang[rows]

    fidx = [freqs_all.index(f) for f in feat]
    n_low = len(low)

    x = np.log(mag[:, fidx]) - np.log(bm[:, fidx])
    y = np.log(mag[:, :n_low]) - np.log(bm[:, :n_low])

    design = np.column_stack([np.ones(len(x)), x])
    W, *_ = np.linalg.lstsq(design, y, rcond=None)

    pan = ang[:, fidx[0]] - ba[:, fidx[0]]
    p_low = ang[:, :n_low] - ba[:, :n_low]
    den = float(pan @ pan)
    g = (pan @ p_low) / den if den > 1e-12 else np.zeros(n_low)

    return dict(socs=socs, low=low, feat=feat, base_mag=base_mag,
                base_ang=base_ang, W=W, g=g, x=x)


def emit(tables, out_path, dataset, csv_name, subtable, cells, phase_sign,
         clamp, n_rows):
    """Write the tables to a C source file."""
    socs = tables["socs"]
    low, feat = tables["low"], tables["feat"]
    # C-side layout is [frequency][SOC]; the trained tables are [SOC][frequency], so transpose here
    base_mag = tables["base_mag"].T
    base_ang = tables["base_ang"].T
    W, g = tables["W"], tables["g"]
    n_soc, n_feat, n_out = len(socs), len(feat), len(low)

    assert base_mag.shape == (n_out + n_feat, n_soc), base_mag.shape
    assert W.shape == (n_feat + 1, n_out), W.shape
    assert g.shape == (n_out,), g.shape

    cell_text = "all batteries" if cells is None else \
        ", ".join(f"B{c}" for c in cells) + f" ({len(cells)} batteries)"
    sig = "negated, capacitive is negative (atan2(Z'', Z'))" if phase_sign < 0 else \
        "unchanged, capacitive is positive (atan2(-Z'', Z'))"

    lines = []
    add = lines.append

    add("/**")
    add(" * @file    eis_lf_model.c")
    add(" * @brief   Read-only model data for low-frequency impedance prediction (Residual Transfer V1).")
    add(" * @note    Generated by scripts/export_lf_model_c.py; do not edit the table data by hand.")
    add(" *")
    add(f" *          Training data: {csv_name} ({n_rows} records, Subtable={subtable})")
    add(f" *          Training batteries: {cell_text}")
    add(f" *          Feature frequencies: {_label(feat[0])} (anchor), {_label(feat[1])}, {_label(feat[2])}")
    add(f" *          Output frequencies: {_label(low[0])} .. {_label(low[-1])}, {n_out} in total")
    add(f" *          SOC nodes: {socs[0]:g}% .. {socs[-1]:g}%, {n_soc} in total")
    add(f" *          Phase convention: {sig} (phase_sign={phase_sign:+d})")
    add(" */")
    add("")
    add('#include "eis_lf_model.h"')
    add("")

    # SOC grid
    add(f"static const float g_eis_lf_model_soc_grid[{n_soc}] = {{")
    for s in socs:
        add(f"    {_fmt(s)},  /* SOC {s:g}% */")
    add("};")
    add("")

    # Feature frequencies
    add(f"static const uint32_t g_eis_lf_model_feature_freq_uhz[{n_feat}] = {{")
    for i, f in enumerate(feat):
        note = ", anchor" if i == 0 else ""
        add(f"    UINT32_C({int(round(f * 1e6))}),  /* {_label(f)}{note} */")
    add("};")
    add("")

    # Output frequencies
    add(f"static const uint32_t g_eis_lf_model_output_freq_uhz[{n_out}] = {{")
    for f in low:
        add(f"    UINT32_C({int(round(f * 1e6))}),  /* {_label(f)} */")
    add("};")
    add("")

    col_hdr = "/* Columns: " + ", ".join(f"SOC {s:g}%" for s in socs) + " */"

    def emit_table(name, matrix, scale, kind):
        add(col_hdr)
        add(f"static const float {name}[{matrix.shape[0]}][{n_soc}] = {{")
        for i in range(matrix.shape[0]):
            if i < n_out:
                add(f"    /* {kind} baseline: {_label(low[i])} */")
            else:
                fi = i - n_out
                note = ", anchor" if fi == 0 else ""
                add(f"    /* Feature baseline: {_label(feat[fi])}{note} */")
            add("    {")
            vals = [f"{_fmt(v * scale):>15s}" for v in matrix[i]]
            for k in range(0, n_soc, 3):
                add("        " + ", ".join(vals[k:k + 3]) + ",")
            add("    },")
        add("};")
        add("")

    emit_table("g_eis_lf_model_base_mag", base_mag, 1.0, "output")
    emit_table("g_eis_lf_model_base_phase", base_ang, phase_sign, "output")

    # Transfer coefficients
    add("/* Columns: bias, " + ", ".join(f"W({_label(f)})" for f in feat) + " */")
    add(f"static const float g_eis_lf_model_transfer_coeff[{n_out}][{n_feat + 1}] = {{")
    for j in range(n_out):
        add(f"    /* Output: {_label(low[j])} */")
        add("    {")
        vals = [f"{_fmt(v):>15s}" for v in W[:, j]]
        add("        " + ", ".join(vals) + ",")
        add("    },")
    add("};")
    add("")

    # Phase decay
    add(f"static const float g_eis_lf_model_phase_decay[{n_out}] = {{")
    for j in range(n_out):
        add(f"    {_fmt(g[j])},  /* {_label(low[j])} */")
    add("};")
    add("")

    # Descriptor
    add("const EISLowFrequencyModel g_eis_lf_model = {")
    add(f"    .soc_count = {n_soc}U,")
    add(f"    .feature_count = {n_feat}U,")
    add(f"    .output_count = {n_out}U,")
    add("    .anchor_feature_index = 0U,")
    add(f"    .magnitude_deviation_clamp = {_fmt(clamp)},")
    add("    .soc_grid = g_eis_lf_model_soc_grid,")
    add("    .feature_frequency_uhz = g_eis_lf_model_feature_freq_uhz,")
    add("    .output_frequency_uhz = g_eis_lf_model_output_freq_uhz,")
    add("    .base_magnitude = &g_eis_lf_model_base_mag[0][0],")
    add("    .base_phase = &g_eis_lf_model_base_phase[0][0],")
    add("    .transfer_coefficients = &g_eis_lf_model_transfer_coeff[0][0],")
    add("    .phase_decay = g_eis_lf_model_phase_decay")
    add("};")
    add("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Export eis_lf_model.c for the firmware (Residual Transfer V1)")
    parser.add_argument("--csv",
                        default=str(here.parent / "datasets" / "NVT-CHI760F-25C_aug.csv"))
    parser.add_argument("--out", default=str(here.parent / "outputs" / "eis_lf_model.c"))
    parser.add_argument("--subtable", default="AVG",
                        help="Subtable used for training (default AVG; pass all for no filtering)")
    parser.add_argument("--train-cells", default="all",
                        help="Comma-separated battery numbers, or all")
    parser.add_argument("--phase-sign", type=int, default=-1, choices=(-1, 1),
                        help="-1: negate the phase (capacitive is negative); +1: keep the sign of the ANG column in the CSV")
    parser.add_argument("--clamp", type=float, default=2.0,
                        help="magnitude_deviation_clamp, default 2.0")
    parser.add_argument("--features", default="1,100,1000",
                        help="Three feature frequencies, automatically snapped to the nearest grid points")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        parser.error(f"Data file not found: {csv_path}")

    bundle = load_bundle("nvt", csv_path.parent)
    if Path(csv_path).name != bundle.spec.filename:
        parser.error(f"--csv does not match the registered dataset: {bundle.spec.filename}")
    df = bundle.df
    if args.subtable.lower() != "all":
        if "Subtable" not in df.columns:
            parser.error("The data has no Subtable column")
        df = df[df["Subtable"].astype(str) == args.subtable].copy()

    cells = None
    if args.train_cells.lower() != "all":
        cells = tuple(int(x) for x in args.train_cells.replace(",", " ").split())
        df = df[df["Battery Number"].isin(cells)].copy()

    if df.empty:
        parser.error("No data after filtering")

    wanted = [float(x) for x in args.features.replace(",", " ").split()]
    feat = sorted({float(min(bundle.all_freqs, key=lambda g: abs(g - f))) for f in wanted})
    if len(feat) != 3:
        parser.error(f"Only {len(feat)} frequencies remain after deduplication: {feat}")
    if feat[0] < 1.0:
        parser.error("Feature frequencies cannot fall in the low-frequency band")

    low = [f for f in bundle.all_freqs if f < feat[0]] 
    
    tables = fit_tables(df, low, feat)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    emit(tables, out, "nvt", csv_path.name, args.subtable, cells,
         args.phase_sign, args.clamp, len(df))

    # Summary statistics, for cross-checking against the training side
    d = tables["x"] @ tables["W"][1:, :] + tables["W"][0, :]
    print(f"rows={len(df)}  soc={len(tables['socs'])}  low={len(low)}  feat={feat}")
    print(f"phase_sign={args.phase_sign:+d}  g range=[{tables['g'].min():.3f}, "
          f"{tables['g'].max():.3f}]  |d| training max={np.abs(d).max():.3f}")
    print(f"saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
