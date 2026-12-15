"""The task data model: defects, sources and the critique task itself."""

from dataclasses import asdict, dataclass, field

KINDS = ("plan", "diff", "report")
CLEAN_SHARE = 1 / 6


@dataclass
class Defect:
    """One injected defect with its ground truth: where, what kind, and a finding's keywords."""

    id: str
    kind: str
    where: str  # "Step 4", "Acceptance", "orders.py:L13", "Claim 2", "Summary"
    acceptance_changing: bool
    keywords: list[str]  # lower-case stems; a finding about this defect uses at least one
    description: str


@dataclass
class Source:
    """A source document the artifact may cite; its URL is the only one a critique may use."""

    url: str
    title: str
    text: str


@dataclass
class CritiqueTask:
    """A seeded-defect task: an artifact to critique, its sources and the defects injected."""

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
        """Whether no acceptance-changing defect was injected."""
        return not [d for d in self.defects if d.acceptance_changing]

    @property
    def task_class(self) -> str:
        """The task's class: its kind and family."""
        return f"{self.kind}/{self.family}"

    def to_dict(self) -> dict:
        """The task as a JSON-ready dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CritiqueTask":
        """Rebuild a task from its dict form."""
        return cls(
            **{
                **data,
                "sources": [Source(**s) for s in data.get("sources", [])],
                "defects": [Defect(**d) for d in data.get("defects", [])],
            }
        )

    def urls(self) -> set[str]:
        """The URLs of the task's sources."""
        return {s.url for s in self.sources}
