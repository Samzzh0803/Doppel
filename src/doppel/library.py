"""FR-5.3 and learning loop section 4. Session 2 enrolment snapshot only."""

from enum import Enum
from typing import Literal

import numpy as np
from pydantic import BaseModel

from .index import LibraryIndex

# Temporary quarantine until physical review. Photos only. Catalogue lookup remains available.
HOLDS = {"T04"}


class View(str, Enum):
    TOP = "top"
    BOTTOM = "bottom"
    FLAT = "side_flat"
    EDGE = "side_on_edge"
    MATING = "mating_end"
    CRIMP = "crimp_end"


class Photo(BaseModel):
    photo_id: str
    terminal_id: str
    view: View
    source: Literal["enrolment_session2", "production_check"]
    status: Literal["pending", "approved", "rejected"]
    check_ref: str | None = None
    library_version: int
    approval_basis: str | None = None
    view_provisional: bool = True
    pd_verified: bool = False
    approved_by: str | None = None
    approved_at: str | None = None


class NextView(BaseModel):
    view_code: View
    reference_photo_id: str
    instruction_text: str


def session_records(rows: list[dict], frozen: set[str], clear_sides: set[str]) -> list[Photo]:
    """T4 signed off active identities on 15 Dec. P3 pose remains provisional."""
    photos = []
    for row in rows:
        tid, capture = row["slot"], row["pass"]
        if row["status"] != "active" or tid in frozen or capture == "P4":
            continue
        view = {"P1": View.TOP, "P2": View.BOTTOM,
                "P3": View.EDGE if row["view"] == "side" and tid in clear_sides else View.FLAT}[capture]
        held = tid in HOLDS
        photos.append(Photo(photo_id=f"{tid}_{capture}", terminal_id=tid, view=view,
                            source="enrolment_session2", library_version=1,
                            status="pending" if held else "approved",
                            approval_basis=None if held else "identity sign-off T4, 2026-12-15",
                            approved_by=None if held else "Sameer",
                            approved_at=None if held else "2026-12-15"))
    return photos


def build_library(z: dict, photos: list[Photo], frozen: set[str], variant: str) -> LibraryIndex:
    """Join by exact photo ID, never by row position. Fail on missing approved embeddings."""
    positions = {f"{tid}_{p}": i for i, (tid, p) in enumerate(zip(z["ids"], z["passes"]))}
    if len(positions) != len(z["ids"]):
        raise ValueError("Duplicate embedding IDs")
    approved = [p for p in photos if p.status == "approved" and p.terminal_id not in frozen | HOLDS
                and p.source == "enrolment_session2" and p.library_version == 1
                and p.photo_id in {f"{p.terminal_id}_P{i}" for i in (1, 2, 3)}]
    if not approved or len({p.photo_id for p in approved}) != len(approved):
        raise ValueError("Expected unique approved enrolment photos")
    rows = np.array([positions[p.photo_id] for p in approved])
    return LibraryIndex(z[variant][rows], z["ids"][rows], variant, str(z["model_id"]),
                        library_version=1, photos=[p.model_dump(mode="json") for p in approved])


def coverage(idx: LibraryIndex | None, tid: str) -> dict:
    views = {p["view"] for p in idx.photos if p["terminal_id"] == tid} if idx else set()
    return {"approved_views": sorted(views), "missing_views": [v.value for v in View if v not in views]}
