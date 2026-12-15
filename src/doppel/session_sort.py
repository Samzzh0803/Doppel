"""Session 2 capture rules (FR-3.3). Derive boundaries before applying reviewed holds."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SessionPlan:
    photos: list[tuple[Path, str, str]] = field(default_factory=list)
    supporting: list[tuple[Path, Path]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def session_plan(
    frames: list[tuple[Path, str | None]], ids: list[str], review: dict[str, dict[str, str]]
) -> SessionPlan:
    """Split the delayed card only on an exact count. SKIP consumes a position."""
    result = SessionPlan()
    cards = [(i, tag) for i, (_, tag) in enumerate(frames) if tag and tag != "SKIP"]
    if [tag for _, tag in cards] != ["SETUP", "P1", "P2", "P3", "P4", "END"]:
        raise ValueError("Unexpected card sequence. Check the QR warnings and inspect the export.")
    setup, first, second, third, late, end = [i for i, _ in cards]
    if late != end - 1 or late - third - 1 != 2 * len(ids):
        raise ValueError("Cannot establish the P3/P4 boundary. Check the photos by eye.")
    if any(tag == "SKIP" for _, tag in frames[:first] + frames[end + 1:]):
        raise ValueError("SKIP outside a terminal pass")
    for i, (path, _) in enumerate(frames[:first]):
        name = "setup_card" if i == setup else f"setup_{i + 1}"
        result.supporting.append((path, Path("setup") / (name + path.suffix.lower())))
    audit = frames[end + 1:]
    if len(audit) not in (5, 6):
        raise ValueError("Expected five sheets and an optional overview after END")
    for i, (path, _) in enumerate(audit, 1):
        name = f"parking_sheet_{i}" if i <= 5 else "parking_sheets_all"
        result.supporting.append((path, Path("audit") / (name + path.suffix.lower())))

    boundary = third + 1 + len(ids)
    blocks = [frames[first + 1:second], frames[second + 1:third],
              frames[third + 1:boundary], frames[boundary:late]]
    if review and set(review) != {path.name for path, _ in frames}:
        raise ValueError("Reviewed mapping does not cover this exact export")
    for number, block in enumerate(blocks, 1):
        ps = f"P{number}"
        short = len(block) != len(ids)
        if short and (number != 1 or not review or len(block) != len(ids) - 1):
            raise ValueError(f"{ps} has {len(block)} positions. Check the gap before sorting.")
        if short:
            result.warnings.append("P1 is one position short. Using the reviewed source mapping.")
        previous = -1
        for i, (path, tag) in enumerate(block):
            if tag == "SKIP":
                continue
            tid = ids[i]
            if review:
                row = review[path.name]
                if row["pass"] != ps:
                    raise ValueError(f"Pass disagrees with review for {path.name}")
                if row["status"] == "hold":
                    result.warnings.append(f"Held {path.name} ({ps})")
                    continue
                tid = row["slot"]
                if row["status"] != "active" or tid not in ids:
                    raise ValueError(f"Invalid review for {path.name}")
                position = ids.index(tid)
                if position <= previous or position - i not in ((0, 1) if short else (0,)):
                    raise ValueError(f"Slot disagrees with capture order for {path.name}")
                previous = position
            result.photos.append((path, tid, ps))
    return result
