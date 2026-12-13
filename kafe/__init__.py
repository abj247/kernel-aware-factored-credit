"""KAFE: Kernel-Aware Factored Credit for Editing."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
STORE = Path(os.environ.get("KAFE_STORE", REPO / "store"))   # datasets, checkpoints and outputs; link it to a large disk
DATA = STORE / "data"
OUTPUTS = STORE / "outputs"
KERNELS = REPO / "data" / "kernels"                           # decoder kernels measured for the paper
