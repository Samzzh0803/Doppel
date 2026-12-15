import re
from pathlib import Path


def test_log_guard_targets_data_only():
    workflow = (Path(__file__).parents[1] / ".github/workflows/tests.yml").read_text(encoding="utf8")
    pattern = re.search(r"grep -Ei '([^']+)'", workflow)[1]
    assert re.search(pattern, "data/decision_log.jsonl", re.I)
    assert not re.search(pattern, "src/doppel/decision_log.py", re.I)
    assert not re.search(pattern, "decision_logXjsonl", re.I)
