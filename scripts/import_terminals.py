"""Thal's terminal sheet (xlsx/csv) -> data/terminals.csv with T01.. codes (SRS FR-2.1 to FR-2.3).

Cleans what we already know is wrong in Thal's sheet:
  * part numbers end in non-breaking spaces (\\xa0) - Excel TRIM does NOT remove them
  * maker typo "Elecric" -> "Electric"
Validates FR-2.2: rejects rows with missing/duplicate SAP number or missing MPN (prints reason).

Usage: python scripts/import_terminals.py path/to/Book.xlsx [--out data/terminals.csv]
The first six columns are mapped by position: S.No, Part No, SAP No, MPN, Maker, Local/Imported.
Later columns (the Dec 2026 template: description, supplier, type, gender, ...) are mapped by header
name via EXTRA_HEADERS. Rows whose S.No is not a number (e.g. the template's "GIVEN ... AUTO" marker
row) are dropped, so they can never shift the T01.. codes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doppel import config  # noqa: E402
from doppel.mpn import normalise  # noqa: E402

COLS = ["s_no", "part_no", "sap_no", "mpn", "maker", "local_or_imported"]
EXTRA = ["description", "supplier", "type", "gender", "plating", "sealed", "wire_range", "datasheet",
         "lookalikes", "carrier_strip", "notes"]
# Header prefix in Thal's sheet (lower case) -> our column. Unlisted headers are ignored.
EXTRA_HEADERS = {
    "sap material description": "description",
    "supplier": "supplier",
    "terminal type": "type",
    "gender": "gender",
    "plating": "plating",
    "sealed": "sealed",
    "wire size": "wire_range",
    "datasheet": "datasheet",
    "known look-alike": "lookalikes",
    "remarks": "notes",
    "carrier strip": "carrier_strip",
}


def clean(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace("\xa0", " ", regex=False).str.strip().replace({"nan": "", "None": ""})


def tag_of(part_no: str) -> str:
    tail = str(part_no).split("-", 1)[-1]
    return tail.lstrip("0") or tail


def tidy(raw: pd.DataFrame) -> pd.DataFrame:
    """Map Thal's columns, clean text, and keep only rows with a numeric S.No."""
    df = raw.iloc[:, : len(COLS)].copy()
    df.columns = COLS[: df.shape[1]]
    for h in raw.columns[len(COLS):]:
        key = str(h).replace("\xa0", " ").strip().lower()
        col = next((v for k, v in EXTRA_HEADERS.items() if key.startswith(k)), None)
        if col and col not in df.columns:
            df[col] = raw[h].values
    for c in df.columns:
        df[c] = clean(df[c])
    marker = ~df["s_no"].str.fullmatch(r"\d+(\.0)?")
    for _, r in df[marker].iterrows():
        if any(r[c] for c in ("part_no", "sap_no", "mpn") if c in r):
            print(f"SKIPPED non-data row (S.No = {r.s_no!r})")
    df = df[~marker].reset_index(drop=True)
    df["maker"] = df["maker"].str.replace("Elecric", "Electric", regex=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--out", type=Path, default=config.TERMINALS_CSV)
    a = ap.parse_args()
    raw = pd.read_excel(a.src, dtype=str) if a.src.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(a.src, dtype=str)
    df = tidy(raw)
    bad = df[(df.sap_no == "") | (df.mpn == "") | df.sap_no.duplicated(keep=False)]
    for _, r in bad.iterrows():
        why = "missing SAP" if r.sap_no == "" else "missing MPN" if r.mpn == "" else "duplicate SAP"
        print(f"REJECTED row {r.get('s_no', '?')}: {why}")
    df = df.drop(bad.index).reset_index(drop=True)
    df.insert(0, "terminal_id", [f"T{i:02d}" for i in range(1, len(df) + 1)])
    # Pouch tag = part number's last block without leading zeros (fake examples: AB-00123 -> 123, AB-01234 -> 1234).
    # Some handwritten tags keep the prefix ("AB-1234"); match on this column after stripping the prefix.
    df.insert(2, "tag", df.part_no.map(tag_of))
    df["mpn_norm"] = df.mpn.map(normalise)
    for c in EXTRA:
        if c not in df.columns:
            df[c] = ""
    df = df.drop(columns=["s_no"], errors="ignore")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} terminals written to {a.out} (git-ignored). Imported/local: "
          f"{df.local_or_imported.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
