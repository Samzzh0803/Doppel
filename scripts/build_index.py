"""Build advisory enrolment v1 from the signed T4 mapping, excluding the frozen T5 set.

Usage: python scripts/build_index.py results/emb_<model>_rectified.npz
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doppel import config
from doppel.embed import load_embeddings
from doppel.library import build_library, session_records
from select_holdout import select


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("npz", type=Path)
    parser.add_argument("--variant", default=config.DEFAULT_VARIANT, choices=config.EMBED_VARIANTS)
    parser.add_argument("--out", type=Path, default=config.MODELS_DIR / "index.npz")
    args = parser.parse_args()
    mapping = config.DATA_DIR / "session2_mapping.csv"
    frozen = json.loads((config.RESULTS_DIR / "t5/held_out.json").read_text())
    if frozen != select(mapping):
        raise ValueError("Frozen T5 IDs disagree with the seeded selection")
    with (config.RESULTS_DIR / "p3_views.csv").open(encoding="utf-8-sig", newline="") as f:
        clear_sides = {row["terminal_id"] for row in csv.DictReader(f)
                       if row["real_side"] == "1" and row["review_requested"] == "0"}
    with mapping.open(encoding="utf-8-sig", newline="") as f:
        records = session_records(list(csv.DictReader(f)), set(frozen), clear_sides)
    idx = build_library(load_embeddings(args.npz), records, set(frozen), args.variant)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".photos.json").write_text(
        json.dumps([p.model_dump(mode="json") for p in records], indent=2), encoding="utf-8")
    idx.save(args.out)
    print(f"Advisory v{idx.library_version}: {len(idx.photos)} photos, "
          f"{len(idx.terminals)} terminals, {idx.variant}")


if __name__ == "__main__":
    main()
