"""The task data model: defects, sources and the critique task itself."""

from dataclasses import asdict, dataclass, field

KINDS = ("plan", "diff", "report")
CLEAN_SHARE = 1 / 6


@dataclass
class Defect:
    id: str
    kind: str
    where: str  # "Step 4", "Acceptance", "orders.py:L13", "Claim 2", "Summary"
    acceptance_changing: bool
    keywords: list[str]  # lower-case stems; a finding about this defect uses at least one
    description: str


@dataclass
class Source:
    url: str
    title: str
    text: str


@dataclass
class CritiqueTask:
    id: str
    seed: int
    kind: str  # plan | diff | report
    family: str  # the task class inside the kind
    title: str
    goal: str
    artifact: str
    sources: list[Source] = field(default_factory=list)
    defects: list[Defect] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not [d for d in self.defects if d.acceptance_changing]

    @property
    def task_class(self) -> str:
        return f"{self.kind}/{self.family}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CritiqueTask":
        return cls(
            **{
                **data,
                "sources": [Source(**s) for s in data.get("sources", [])],
                "defects": [Defect(**d) for d in data.get("defects", [])],
            }
        )

    def urls(self) -> set[str]:
        return {s.url for s in self.sources}
