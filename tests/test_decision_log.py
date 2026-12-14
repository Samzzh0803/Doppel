import json
from doppel.decision_log import DecisionLog

def test_chain_and_tamper(tmp_path):
    log = DecisionLog(tmp_path / "log.jsonl")
    a = log.append("u", {"type": "x"}); log.append("u", {"type": "y"})
    assert a["payload"]["reference"].startswith("DPL-") and log.verify() == (True, None)
    lines = (tmp_path / "log.jsonl").read_text().splitlines()
    e = json.loads(lines[0]); e["payload"]["type"] = "changed"; lines[0] = json.dumps(e)
    (tmp_path / "log.jsonl").write_text("\n".join(lines) + "\n")
    assert log.verify() == (False, 1)
