#!/usr/bin/env python3  # Use Python 3
"""Plot only the raw EIS data, without running the reconstruction algorithm."""

from __future__ import annotations  # Deferred type annotations

import argparse           # Command-line arguments
import sys                # Modify the module path
from pathlib import Path  # Path handling

ROOT = Path(__file__).resolve().parents[1]  # Project root directory
sys.path.insert(0, str(ROOT))               # Make sure eis_algorithm can be imported

from eis_algorithm.config import DATASETS, DATA_DIR, OUTPUT_DIR  # noqa: E402  # Datasets and directories
from eis_algorithm.datasets import load_bundle                   # noqa: E402  # Data loading
from eis_algorithm.plotting import plot_raw_data                 # noqa: E402  # Raw data plotting


def main():  # Main function
    parser = argparse.ArgumentParser(description="Plot raw EIS data")          # Create the argument parser
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="nvt")  # Dataset
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)             # Data directory
    parser.add_argument("--cell", type=int, default=None)                      # Specify the battery number
    parser.add_argument("--cycle", type=int, default=None)                     # Specify the cycle number
    parser.add_argument("--out", type=Path, default=None)                      # Output path
    args = parser.parse_args()                                                 # Parse the command line

    bundle = load_bundle(args.dataset, args.data_dir)                              # Read the data
    out = args.out or (OUTPUT_DIR / f"raw_{args.dataset}.png")                     # Default output name
    print("saved:", plot_raw_data(bundle, out, cell=args.cell, cycle=args.cycle))  # Plot and save


if __name__ == "__main__":  # Run directly
    main()  # Call the main function
