"""Shared settings. Changing this file needs agreement from all four members."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "prepared.npz"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

# Fixed class order: index 0..9. Never use another order.
CLASSES = ["circle", "square", "triangle", "hexagon", "star",
           "line", "house", "sun", "tree", "apple"]
CORRECTABLE = {"circle", "square", "triangle", "hexagon", "line"}
SEED = 42
IMG_SIZE = 28
