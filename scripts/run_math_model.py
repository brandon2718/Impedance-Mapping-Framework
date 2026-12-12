#!/usr/bin/env python3
"""Run the main low-frequency EIS reconstruction algorithm."""

from __future__ import annotations  # Deferred type annotations

import argparse           # Command-line argument parsing
import sys                # Modify the module search path
from pathlib import Path  # Path handling

ROOT = Path(__file__).resolve().parents[1]  # Project root directory
sys.path.insert(0, str(ROOT))               # Make sure eis_algorithm can be imported directly

from eis_algorithm.config import DATASETS, DATA_DIR, OUTPUT_DIR  # noqa: E402  # Dataset registry and directories
from eis_algorithm.metrics import evaluate, format_metrics       # noqa: E402  # Metrics utilities
from eis_algorithm.workflow import run                           # noqa: E402  # Full workflow


def main():  # Main function
    parser = argparse.ArgumentParser(description="EIS low-frequency reconstruction")    # Create the argument parser
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="nvt")           # Choose the dataset
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)                      # Data directory
    parser.add_argument("--test-size", type=float, default=0.2)                         # Test set ratio, default 8:2
    parser.add_argument("--random-state", type=int, default=42)                         # Random seed
    parser.add_argument("--model", choices=["rf", "ridge", "mlp", "gb", "svr", "xgb"],  # Optional ML baseline
                        default=None, help="Optional ML baseline")  # If omitted, only the mathematical algorithm is run
    parser.add_argument("--plot", action="store_true", help="Save MAG/phase/Nyquist result plot")  # Save the result plot
    parser.add_argument("--raw-plot", action="store_true", help="Save raw-data plot")              # Save the raw-data plot
    parser.add_argument("--raw-cell", type=int, default=None)                                      # Battery number for the raw-data plot
    parser.add_argument("--raw-cycle", type=int, default=None)                                     # Cycle number for the raw-data plot
    parser.add_argument("--sample-index", type=int, default=0)                                     # Which test sample the result plot uses
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)                                # Image output directory
    args = parser.parse_args()                                                                     # Parse the command line

    result = run(args.dataset, args.data_dir, args.test_size, args.random_state)       # Run the full workflow
    print(format_metrics(result.metrics, f"{result.bundle.spec.label} | math model"))  # Print the main algorithm metrics

    if args.model:  # If an ML baseline was specified
        from eis_algorithm.MLbaselines import run_baseline              # Deferred import, so the main algorithm does not depend on sklearn
        pred_mag, pred_ang = run_baseline(result.train, result.test,  # Training/test data
                                          result.bundle, args.model)  # Baseline model
        ml_metrics = evaluate(result.true_mag, result.true_ang, pred_mag, pred_ang)      # Compute the baseline metrics
        print(format_metrics(ml_metrics, f"{result.bundle.spec.label} | {args.model}"))  # Print the baseline metrics

    if args.plot:  # If a result plot is needed
        from eis_algorithm.plotting import plot_reconstruction     # Deferred import of plotting
        out = args.out_dir / f"reconstruction_{args.dataset}.png"  # Output file name
        print("saved:", plot_reconstruction(                       # Plot and save
            result.bundle, result.test, result.pred_mag, result.pred_ang,  # Data and predictions
            out, sample_index=args.sample_index))                          # Output path and sample index

    if args.raw_plot:  # If a raw-data plot is needed
        from eis_algorithm.plotting import plot_raw_data  # Deferred import of raw-data plotting
        out = args.out_dir / f"raw_{args.dataset}.png"    # Output file name
        print("saved:", plot_raw_data(                    # Plot and save
            result.bundle, out, cell=args.raw_cell, cycle=args.raw_cycle))  # Battery/cycle filtering


if __name__ == "__main__":  # When the script is run directly
    main()  # Call the main function
