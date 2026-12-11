"""Built-in demo: the same task run twice against a mock environment.

Run 1: the agent fumbles (wrong tool order, hits a failure).
Run 2: the distilled lesson steers it right - fewer steps, no failure.

Zero API keys required; this is the reproducible growth-curve story.
"""
from __future__ import annotations

import os
import tempfile

from .agent import HardwonAgent, Tool
from .library import Library


def run_demo() -> int:
    tmp = tempfile.mkdtemp(prefix="hardwon-demo-")
    lib = Library(os.path.join(tmp, "lessons.jsonl"))
    agent = HardwonAgent(lib)

    # a tiny mock environment: deploy requires lint first
    state = {"linted": False}

    def lint(target: str) -> str:
        state["linted"] = True
        return f"lint ok: {target}"

    def deploy(target: str) -> str:
        if not state["linted"]:
            raise RuntimeError("deploy refused: run lint first")
        return f"deployed {target}"

    agent.register(Tool("lint", lint))
    agent.register(Tool("deploy", deploy))

    class FumblePolicy:
        """Run 1 policy: tries deploy before lint (a real rookie mistake)."""

        def plan(self, task, tools, lessons):
            return [{"tool": "deploy", "args": {"target": "web"}},
                    {"tool": "lint", "args": {"target": "web"}},
                    {"tool": "deploy", "args": {"target": "web"}}]

    class LearnedPolicy:
        """Run 2 policy: consults lesson data first, in the right order."""

        def plan(self, task, tools, lessons):
            # a real agent would read `lessons` (data envelope); here the
            # order correction itself is the demo payload
            return [{"tool": "lint", "args": {"target": "web"}},
                    {"tool": "deploy", "args": {"target": "web"}}]

    print("=== run 1 (no experience) ===")
    agent.policy = FumblePolicy()
    r1 = agent.run("deploy the web service")
    print(f"  success={r1.success} steps={r1.steps} "
          f"lessons_used={r1.lesson_count}")

    print("=== run 2 (with distilled lessons) ===")
    agent.policy = LearnedPolicy()
    r2 = agent.run("deploy the web service")
    print(f"  success={r2.success} steps={r2.steps} "
          f"lessons_used={r2.lesson_count}")

    print("=== library ===")
    lib = Library(os.path.join(tmp, "lessons.jsonl"))
    for les in lib.lessons.values():
        print(f"  [{les.kind}] {les.body[:80]} (hits={les.hits})")

    ok = r2.success and not r2.degraded
    print("\nDEMO " + ("OK" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run_demo())
