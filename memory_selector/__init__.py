"""Telecom memory selection with a supervised pointer network."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("MEMCOMPOSER_DATA", ROOT / "data"))
BANK = DATA / "tau2/memory_banks/qwen/telecom"
WORK = ROOT / "runs/memory_selector"
DIM = 4096
K = 10
