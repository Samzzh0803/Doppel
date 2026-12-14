"""Single source of truth for paths, model IDs, pass roles and marker-mat geometry.

Change values here, not scattered through scripts. Every script reads from this file.
"""
from __future__ import annotations

import os
from pathlib import Path

# --- Paths -----------------------------------------------------------------
# DOPPEL_DATA lets Colab point at Google Drive:  os.environ["DOPPEL_DATA"] = "/content/drive/MyDrive/Doppel"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DOPPEL_DATA", REPO_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"            # unsorted iPhone photos (IMG_xxxx.jpg + QR card shots)
PHOTOS_DIR = DATA_DIR / "photos"      # sorted: photos/T01/T01_P1.jpg
RECTIFIED_DIR = DATA_DIR / "rectified"  # marker-corrected crops, same layout as PHOTOS_DIR
TERMINALS_CSV = DATA_DIR / "terminals.csv"  # Thal metadata (git-ignored)
MODELS_DIR = Path(os.environ.get("DOPPEL_MODELS", REPO_ROOT / "models"))
RESULTS_DIR = Path(os.environ.get("DOPPEL_RESULTS", REPO_ROOT / "results"))

# --- Model -----------------------------------------------------------------
MODEL_ID = os.environ.get("DOPPEL_MODEL", "facebook/dinov3-vits16-pretrain-lvd1689m")
FALLBACK_MODEL_ID = "facebook/dinov2-small"   # only if DINOv3 access fails; must be reported
EMBED_VARIANTS = ("cls", "patch_mean", "concat")
DEFAULT_VARIANT = "concat"

# --- Photo passes ------------------------------------------------------------
# P1/P2: library (light A). P3/P4: test samples (light B, second piece or re-placed).
# P5: optional extra library view. Never mix test passes into the library.
LIBRARY_PASSES = ("P1", "P2", "P5")
QUERY_PASSES = ("P3", "P4")
N_TERMINALS_BATCH1 = 41

# --- Decision rule -----------------------------------------------------------
TOP_K = 3              # Farman: up to three options
R_STAR = 0.02          # max share of wrong "Match" answers (working value, SRS O-3)

# --- Marker mat (printed kit) ------------------------------------------------
# 4 ArUco markers, DICT_4X4_50, ids 0..3, each 20 mm, on a 150 mm square.
# Outer top-left corner of each marker, in mm, in mat coordinates:
ARUCO_DICT = "DICT_4X4_50"
MARKER_MM = 20.0
MARKER_TL_MM = {0: (0.0, 0.0), 1: (130.0, 0.0), 2: (130.0, 130.0), 3: (0.0, 130.0)}
MAT_MM = 150.0
WORK_AREA_MM = (25.0, 125.0)   # white area inside the markers where the part lies
RECTIFY_PX_PER_MM = 10         # output resolution of rectified images
# Source photos were ~8 px/mm (iPhone 2x at ~30 cm), so sub-0.1 mm accuracy is NOT achievable yet.

# --- QR pass cards -----------------------------------------------------------
QR_PREFIX = "DOPPEL|"          # e.g. "DOPPEL|P3", "DOPPEL|SKIP", "DOPPEL|SETUP", "DOPPEL|END"
