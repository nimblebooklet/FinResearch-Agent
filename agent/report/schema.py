from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class Item:
    id: str
    task: str
    company: str
    period: str
    scope: str
    metric: str
    value: str
    unit: str
    refs: tuple[str, ...]
    formula: str = ""
    quote: str = ""
    operands: tuple[dict, ...] = ()


@dataclass
class Package:
    query: str
    titles: dict[str, str]
    items: dict[str, Item]
    gaps: list[str]
    sources: dict[str, dict]
    coverage: list[dict] = field(default_factory=list)


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=2, max_length=160)
    ids: list[str] = Field(min_length=1, max_length=5)


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: list[Claim] = Field(min_length=1, max_length=3)
    sections: dict[str, list[Claim]] = Field(max_length=12)


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    summary: list[int] = Field(min_length=1, max_length=3)
    sections: dict[str, list[int]] = Field(max_length=12)
