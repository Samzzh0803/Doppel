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


def test_archived_max_survives_restart(tmp_path):
    archive = tmp_path / "archive.jsonl"
    archive.write_text('{"payload":{"reference":"DPL-2026-000016"}}\n'
                       '{"payload":{"reference":"DPL-2026-000003"}}\n')
    original = archive.read_bytes()
    for number in (17, 18):
        log = DecisionLog(tmp_path / "active.jsonl", str(archive))
        entry = log.append("pd", {"type": "identify"})
        assert entry["payload"]["reference"].endswith(f"-{number:06d}")
        assert log.verify() == (True, None)
    assert archive.read_bytes() == original
