"""Reproduce T5 with python scripts/select_holdout.py data/session2_mapping.csv > held.json."""

import csv
import json
import random
import sys
from pathlib import Path

SEED = 20261215


def select(mapping: Path) -> list[str]:
    with mapping.open(encoding="utf-8-sig", newline="") as source:
        eligible = sorted(row["slot"] for row in csv.DictReader(source)
                          if row["status"] == "active" and row["pass"] == "P4")
    if len(eligible) != len(set(eligible)):
        raise ValueError("Duplicate active P4 slot")
    return sorted(random.Random(SEED).sample(eligible, 20))


if __name__ == "__main__":
    print(json.dumps(select(Path(sys.argv[1]))))
