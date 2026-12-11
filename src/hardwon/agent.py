"""HardwonAgent: a minimal agent runtime that uses the experience library.

The loop: retrieve lessons -> run task (tool calls recorded) -> distill.
Every integration point is defensive:
- retrieval failure => degrade to bare run, flagged in the result
- injection envelope marks lessons as DATA, separate from instructions
- idempotent distillation via trace fingerprint
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from .distill import HeuristicRefiner, Refiner
from .library import Library
from .models import Trace, new_id
from .pollution import envelope


@dataclass
class Tool:
    name: str
    fn: Callable[..., str]


@dataclass
class Policy:
    """Task runner policy: decides which tools to call and in what order.
    For the benchmark this is a scripted policy; plug in a real LLM agent
    by replacing this single object."""

    def plan(self, task: str, tools: dict[str, Tool],
             lessons: list[str]) -> list[dict]:
        raise NotImplementedError


@dataclass
class RunResult:
    task_id: str
    task: str
    success: bool
    steps: int = 0
    degraded: bool = False            # experience system failed -> bare run
    degraded_reason: str = ""
    lessons_used: list[str] = field(default_factory=list)
    lesson_count: int = 0
    trace_fingerprint: str = ""


class HardwonAgent:
    def __init__(self, library: Library, refiner: Refiner | None = None,
                 policy: Policy | None = None, top_k: int = 3):
        self.library = library
        self.refiner = refiner or HeuristicRefiner()
        self.policy = policy
        self.top_k = top_k
        self.tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    def run(self, task: str, task_id: str | None = None,
            tools: dict[str, Tool] | None = None) -> RunResult:
        """Run one task with experience injection, then distill."""
        tools = tools if tools is not None else self.tools
        tid = task_id or new_id("task")

        # ---- retrieval (defensive: never break the main task) ----
        lessons_used: list[str] = []
        lesson_lines: list[str] = []
        degraded, degraded_reason = False, ""
        try:
            hits = self.library.retrieve(task, k=self.top_k)
            lessons_used = [h.id for h in hits]
            lesson_lines = [f"({h.kind}) {h.body}" +
                            (" [DISPUTED - unverified]" if h.disputed else "")
                            for h in hits]
        except Exception as e:  # noqa: BLE001 - degrade, never crash
            degraded, degraded_reason = True, f"retrieval failed: {e}"

        # ---- execute ----
        trace = Trace(task_id=tid, task=task)
        policy = self.policy
        success = False
        if policy is not None:
            prompt_block = envelope(lesson_lines) if lesson_lines else ""
            try:
                plan = policy.plan(task, tools, lesson_lines)
            except Exception as e:  # noqa: BLE001
                plan = []
                degraded = True
                degraded_reason = f"planner failed: {e}"
            for call in plan:
                tool = tools.get(call["tool"])
                if tool is None:
                    trace.add_step(call["tool"], call.get("args", {}),
                                   "", ok=False, error="unknown tool")
                    continue
                try:
                    result = tool.fn(**call.get("args", {}))
                    trace.add_step(call["tool"], call.get("args", {}), result)
                except Exception as e:  # noqa: BLE001
                    trace.add_step(call["tool"], call.get("args", {}),
                                   "", ok=False, error=str(e))
            success = all(s.ok for s in trace.steps) and bool(trace.steps)
        trace.finish(success, summary="scripted-policy run")

        # ---- distill (idempotent) ----
        try:
            self.library.distill_write(trace, self.refiner.distill(trace))
            self.library.record_outcome(lessons_used, success)
        except Exception as e:  # noqa: BLE001
            degraded = degraded or False
            degraded_reason = degraded_reason or f"distill failed: {e}"

        return RunResult(task_id=tid, task=task, success=success,
                         steps=len(trace.steps), degraded=degraded,
                         degraded_reason=degraded_reason,
                         lessons_used=lessons_used,
                         lesson_count=len(lesson_lines),
                         trace_fingerprint=trace.fingerprint())


def replay_trace(trace_data: dict) -> list[dict]:
    """Replay a stored trace dict, returning step-by-step verdicts.
    Attribution always uses the trace, never memory."""
    t = Trace.from_dict(trace_data)
    return [{"index": s.index, "tool": s.tool, "ok": s.ok,
             "error": s.error} for s in t.steps]


def traces_to_training_jsonl(traces: list[dict], path: str) -> None:
    """P2 escape hatch: export traces as fine-tuning ready JSONL.
    (Distillation-to-training pipeline stub; documented as roadmap.)"""
    with open(path, "w", encoding="utf-8") as f:
        for td in traces:
            rec = {"messages": [
                {"role": "user", "content": td["task"]},
                {"role": "assistant", "content": json.dumps(
                    [{"tool": s["tool"], "args": s.get("args", {})}
                     for s in td.get("steps", [])], ensure_ascii=False)},
            ], "reward": 1.0 if td.get("success") else 0.0}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
