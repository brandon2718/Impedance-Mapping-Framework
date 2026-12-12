"""EIS low-frequency reconstruction algorithm package."""  # Package description

from .config import DATASETS, DATA_DIR, OUTPUT_DIR              # Expose dataset and directory constants
from .datasets import DatasetBundle, load_bundle, split_bundle  # Expose dataset loading/splitting
from .math_model import TransferModel                           # Expose the core model
from .workflow import RunResult, run                            # Expose the full workflow

__all__ = [  # Public interface of the package
    "DATASETS", "DATA_DIR", "OUTPUT_DIR",            # Configuration
    "DatasetBundle", "load_bundle", "split_bundle",  # Data
    "TransferModel", "RunResult", "run",             # Model and workflow
]
