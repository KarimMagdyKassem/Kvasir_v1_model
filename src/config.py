"""Paths, class names and constants shared by the whole project."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# By default the dataset folder sits next to the repository folder.
# To use another location, set the environment variable below.
DATA_DIR = Path(os.environ.get("KVASIR_DIR", ROOT.parent / "kvasir-dataset" / "kvasir-dataset"))

# Weights that must be downloaded by hand (see README). They are not part of the repository.
PRETRAINED_DIR = Path(os.environ.get("PRETRAINED_DIR", ROOT.parent / "pretrained"))

CACHE_DIR = ROOT / "cache"          # resized images saved as arrays (not committed)
RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"     # one JSON + one NPZ file per training run
FIG_DIR = RESULTS_DIR / "figures"
CKPT_DIR = RESULTS_DIR / "checkpoints"
SPLIT_FILE = RESULTS_DIR / "splits.csv"

CLASSES = [
    "dyed-lifted-polyps",
    "dyed-resection-margins",
    "esophagitis",
    "normal-cecum",
    "normal-pylorus",
    "normal-z-line",
    "polyps",
    "ulcerative-colitis",
]
NUM_CLASSES = len(CLASSES)

IMG_SIZE = 224
SEED = 42

# Mean and standard deviation of ImageNet, the usual way to normalise the input of a pretrained network.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

for _d in (CACHE_DIR, RUNS_DIR, FIG_DIR, CKPT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
