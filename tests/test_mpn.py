import pandas as pd
from doppel.mpn import edit_distance, lookup, normalise

T = pd.DataFrame({"terminal_id": ["T01", "T02"], "sap_no": ["1001", "1002"],
                  "mpn": ["ABC-123.4", "ABC1235"], "maker": ["Maker One", "Maker Two"]})

def test_normalise():
    assert normalise(" abc-123.4/ \xa0") == "ABC1234"

def test_exact_and_maker():
    assert lookup(T, "abc 1234")["kind"] == "in_stock"
    assert lookup(T, "ABC1234", maker="Two")["kind"] == "maker_differs"

def test_near_is_never_a_match():
    r = lookup(T, "ABC1236")
    assert r["kind"] == "not_found" and {x["terminal_id"] for x in r["near"]} >= {"T02"}

def test_ocr_confusion_cheaper():
    assert edit_distance("AB0", "ABO") < edit_distance("AB0", "ABX")

def test_tag_of():
    from scripts.import_terminals import tag_of
    assert tag_of("AB-00123") == "123" and tag_of("AB-01234") == "1234"

def test_tidy_drops_template_marker_row():
    from scripts.import_terminals import tidy
    raw = pd.DataFrame({
        "S No.": ["GIVEN", "1", "2"], "Part Number": ["GIVEN", "XY-1001\xa0", "XY-1002"],
        "SAP No.": ["GIVEN", "1001", "1002"], "MPN": ["GIVEN", "AB-1", "AB-2"],
        "Maker": ["GIVEN", "Acme Elecric", "Acme"], "Local/Imported": ["GIVEN", "Local", "Imported"],
        "Supplier": ["", "Shop A", ""], "Required Fields Done?": ["AUTO", "Missing", "Missing"]})
    df = tidy(raw)
    assert df.part_no.tolist() == ["XY-1001", "XY-1002"]
    assert df.maker[0] == "Acme Electric" and df.supplier[0] == "Shop A"
    assert "Required Fields Done?" not in df.columns


def test_or_separator_preserves_hyphenated_codes():
    from doppel.mpn import split_numbers

    assert split_numbers("XY-OR-1 OR ZZ-2") == ["XY-OR-1", "ZZ-2"]
