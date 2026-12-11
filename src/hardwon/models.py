"""Core data models: traces, lessons, and the library state.

Everything here is plain data - serializable, replayable, auditable.
No behavior on LLMs; behavior lives in distill/agent modules.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any


def now() -> float:
    return time.time()


@dataclass
class TraceStep:
    """One step of an agent run: a tool call, its result, and its outcome."""

    index: int
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    result: str = ""
    ok: bool = True
    error: str = ""
    ts: float = field(default_factory=now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TraceStep":
        return cls(**d)


@dataclass
class Trace:
    """Full execution trace of one task run. The single source of truth
    for attribution - if it is not in the trace, it did not happen."""

    task_id: str
    task: str
    steps: list[TraceStep] = field(default_factory=list)
    success: bool = False
    summary: str = ""
    started: float = field(default_factory=now)
    finished: float = 0.0

    def add_step(self, tool: str, args: dict[str, Any], result: str,
                 ok: bool = True, error: str = "") -> TraceStep:
        step = TraceStep(index=len(self.steps), tool=tool, args=args,
                         result=result, ok=ok, error=error)
        self.steps.append(step)
        return step

    def finish(self, success: bool, summary: str = "") -> None:
        self.success = success
        self.summary = summary
        self.finished = now()

    def fingerprint(self) -> str:
        """Stable hash of the trace SEMANTICS - used for idempotent
        distillation. Wall-clock timestamps are excluded so that a
        re-run of the same task dedupes."""
        steps = [{"index": s.index, "tool": s.tool, "args": s.args,
                  "result": s.result, "ok": s.ok, "error": s.error}
                 for s in self.steps]
        payload = json.dumps(
            {"task": self.task, "steps": steps, "success": self.success},
            sort_keys=True, ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Trace":
        t = cls(task_id=d["task_id"], task=d["task"], success=d["success"],
                summary=d.get("summary", ""), started=d.get("started", 0.0),
                finished=d.get("finished", 0.0))
        t.steps = [TraceStep.from_dict(s) for s in d.get("steps", [])]
        return t


# Lesson types - what kind of "how-to" knowledge this entry carries.
LESSON_TYPES = ("strategy", "pitfall", "template")


@dataclass
class Lesson:
    """A distilled, reusable piece of experience. Always tied to the trace
    it came from (auditability), always data (never an instruction)."""

    id: str
    kind: str              # strategy | pitfall | template
    condition: str         # when this lesson applies (task context pattern)
    body: str              # the lesson itself - HOW to do something
    source_task_id: str    # provenance: which task distilled this
    source_fp: str = ""    # trace fingerprint at distillation time
    created: float = field(default_factory=now)
    hits: int = 0          # retrieval hit count (lifecycle stats)
    useful: int = 0        # times the run that hit it ended in success
    pinned: bool = False   # human-pinned: exempt from eviction
    disputed: bool = False # conflicts with another lesson - awaiting adjudication
    disputed_with: str = ""  # id of the conflicting lesson
    quarantined: bool = False  # failed write validation - kept for audit, never injected

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Lesson":
        known = {f for f in cls.__dataclass_fields__}  # noqa: C416
        return cls(**{k: v for k, v in d.items() if k in known})


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"
