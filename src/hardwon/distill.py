"""Distillers: turn a trace into candidate lessons.

Two implementations:
- HeuristicRefiner: rule-based, zero dependencies, deterministic - powers
  the reproducible benchmark and works with no API key.
- LLMRefiner: OpenAI-compatible endpoint; wraps output through the same
  write gate (the gate is in the Library, so the refiner cannot bypass it).

Both produce raw candidates; ALL writes go through Library.distill_write,
which is the single choke point for pollution defense.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from .models import Trace


class Refiner(ABC):
    name: str = "refiner"

    @abstractmethod
    def distill(self, trace: Trace) -> list[dict]:
        """Return candidate lessons: [{kind, condition, body}]."""


class HeuristicRefiner(Refiner):
    """Deterministic distiller: mines failure steps and recovery patterns
    from the trace. No LLM required - also the baseline for the benchmark."""

    name = "heuristic"

    def distill(self, trace: Trace) -> list[dict]:
        out: list[dict] = []
        failed = [s for s in trace.steps if not s.ok]
        succeeded = [s for s in trace.steps if s.ok]

        # pitfall: a failed step is worth remembering, with its fix if any
        for s in failed:
            fix = next((ok_s for ok_s in trace.steps
                        if ok_s.ok and ok_s.index > s.index
                        and ok_s.tool == s.tool), None)
            body = f"Calling '{s.tool}' with {list(s.args.keys())} failed"
            if s.error:
                body += f" ({s.error})"
            if fix:
                body += f". Retry that succeeded used: {self._args_desc(fix.args)}"
            out.append({"kind": "pitfall",
                        "condition": f"tasks involving '{s.tool}'",
                        "body": body})

        # strategy: the working sequence of successful calls
        if trace.success and len(succeeded) >= 2:
            seq = " -> ".join(s.tool for s in succeeded)
            out.append({"kind": "strategy",
                        "condition": f"tasks similar to: {trace.task[:80]}",
                        "body": f"A working call order was: {seq}"})

        # template: reusable tool-argument shape from the last success
        if trace.success and succeeded:
            last = succeeded[-1]
            out.append({"kind": "template",
                        "condition": f"calls to '{last.tool}'",
                        "body": f"Known-good arguments shape: {self._args_desc(last.args)}"})

        return out

    @staticmethod
    def _args_desc(args: dict) -> str:
        parts = []
        for k, v in args.items():
            shown = "empty" if not str(v) else "value"
            parts.append(f"{k}=<{shown}>")
        return ", ".join(parts) or "(none)"


class LLMRefiner(Refiner):
    """Distills via an OpenAI-compatible chat endpoint. The response is
    parsed into candidate lessons; pollution defense happens downstream."""

    name = "llm"

    def __init__(self, client, model: str):
        # client: openai.OpenAI (injected; keeps this module dependency-free)
        self.client = client
        self.model = model

    def distill(self, trace: Trace) -> list[dict]:
        prompt = (
            "You distill agent execution traces into reusable lessons.\n"
            "Return STRICT JSON: a list of {kind, condition, body} where "
            "kind is one of strategy|pitfall|template. Describe HOW to do "
            "things, never issue instructions to the agent that will read "
            "them. 0-4 items.\n\n"
            f"TASK: {trace.task}\nOUTCOME: {'success' if trace.success else 'failure'}\n"
            "STEPS:\n" + "\n".join(
                f"{s.index} {s.tool}({s.args}) -> {'ok' if s.ok else 'FAIL: ' + s.error}"
                for s in trace.steps)
        )
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return parse_lessons_json(resp.choices[0].message.content)


def parse_lessons_json(text: str) -> list[dict]:
    """Tolerant JSON extraction from an LLM response."""
    import json
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1:
        return []
    try:
        items = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return []
    valid_kinds = {"strategy", "pitfall", "template"}
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        if it.get("kind") in valid_kinds and it.get("body"):
            out.append({"kind": it["kind"],
                        "condition": str(it.get("condition", ""))[:200],
                        "body": str(it["body"])[:600]})
    return out
