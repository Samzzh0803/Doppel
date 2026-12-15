"""Audit scale and EXIF without changing the dataset (FR-3.3, A2).

Usage: python scripts/audit_capture.py --out results/t5/cli/capture.csv
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doppel import config  # noqa: E402
from doppel.capture_audit import audit  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=config.RAW_DIR)
    ap.add_argument("--mapping", type=Path, default=config.DATA_DIR / "session2_mapping.csv")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    results = audit(args.raw, args.mapping)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    print(results.groupby("session_pass").px_per_mm.agg(["count", "min", "median", "max"]))


if __name__ == "__main__":
    main()
