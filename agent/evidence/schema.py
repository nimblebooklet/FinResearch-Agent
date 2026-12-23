from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Finding:
    requirement_id: str
    status: Literal["satisfied", "missing", "ambiguous", "conflict", "unavailable"]
    reason: str = ""
    evidence_ids: tuple[str, ...] = ()
    value: str = ""
    unit: str = ""
    scope: str = ""
    period: str = ""
    formula: str = ""
    # Local IDs are meaningful only inside this result part.
    part: int = 0
