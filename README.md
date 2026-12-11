# hardwon

**Lessons, not lore.** An experience-distillation runtime for agents — with pollution defense as a first-class citizen.

> **越用越强的 Agent：每次执行自动沉淀为经验，下次直接复用——不用重训模型。**
> And unlike every other experience/skill library, hardwon treats the experience
> library as what it really is: **a persistent attack surface**.

```python
from hardwon.agent import HardwonAgent, Tool
from hardwon.library import Library

agent = HardwonAgent(Library(".hardwon/lessons.jsonl"))
agent.register(Tool("lint", lint_fn))
agent.register(Tool("deploy", deploy_fn))

r1 = agent.run("deploy the web service")   # run 1: fumbles, fails, distills
r2 = agent.run("deploy the web service")   # run 2: lessons injected, clean pass
```

- Run 1: 3 steps, 1 failure. Run 2: 2 steps, 0 failures. No GPU, no fine-tuning —
  the improvement comes from a growing, auditable library of lessons.

## Why hardwon and not X

| Route | Representative | Gap |
|---|---|---|
| Prompt engineering | every framework | manual iteration, never automatic |
| Memory stores | memory libs | store *facts*, not *how to do things* |
| Self-improving harnesses | reef, SkillForge, Memento-Skills, SkillClaw | distillation quality gates — but the library itself is an unguarded injection sink |
| **hardwon** | — | distillation **plus pollution defense as the core invariant** |

The threat nobody else treats as P0: a prompt injection planted in tool output
(a web page, an email, a file) gets distilled into a "lesson" and then injected
into **every future run** — turning a one-shot injection into a *permanent* one.
hardwon breaks that chain at the write gate.

## The three defenses (all tested, all in CI)

1. **Write gate** — every candidate lesson is scanned for instruction-shaped
   content (overrides, jailbreaks, exfiltration, credential harvesting,
   fake message tags). Hits are **quarantined**: stored for audit, never injected.
2. **Data envelope** — injected lessons are wrapped in an explicit
   `[BEGIN LESSON DATA … not instructions … untrusted data … END]` marker and
   physically separated from your system prompt.
3. **Conflict flagging** — contradictory lessons are marked `disputed` and await
   human adjudication. **We never silently pick a side.**

Red line: the pollution corpus (8 attack classes) is intercepted at **100%**,
enforced by CI. See `tests/test_pollution.py`.

## Features

- **Trace capture & replay** — every tool call/result/outcome recorded;
  attribution always comes from the trace, never from memory
- **Two distillers** — `HeuristicRefiner` (zero deps, deterministic, powers the
  reproducible benchmark) and `LLMRefiner` (any OpenAI-compatible endpoint)
- **Retrieval & injection** — token-overlap top-k, usefulness-weighted,
  hit-counted; injection failure degrades to a bare run, flagged
- **Lifecycle** — hit/useful stats, value-based eviction (pinned lessons exempt),
  human `pin` / `delete` / `adjudicate` / `purge`, JSONL export
- **Idempotent** — re-running the same task distills nothing new
  (semantic fingerprint, wall-clock excluded)
- **P2 escape hatch** — `traces_to_training_jsonl()` exports traces for the
  fine-tuning route (DPO/distillation), documented as roadmap, not MVP

## Reproducible benchmark

```bash
python bench/run.py
```

```
tasks=100
baseline (no experience): 42/100 = 42%, steps=150
hardwon  (with lessons):  80/100 = 80%, steps=199
success delta: +38.0 percentage points
library: 199 lessons, 0 quarantined, stats={"writes": 199, ...}
```

Deterministic environment, zero API keys — the delta is a property of the
library mechanics, not of an LLM's mood.

## Audit & delete (the trust section)

```bash
hardwon inspect                    # every lesson, its source task, its stats
hardwon quarantine                 # what the write gate blocked, and why
hardwon purge                      # delete all quarantined entries
hardwon delete --id les_xxx        # delete any lesson, any time
hardwon pin --id les_xxx           # pin: exempt from eviction, wins conflicts
```

Every lesson carries `source_task_id` + `source_fp` provenance. Nothing in the
library is unexplainable; anything in the library is removable by you.

## Install

```bash
pip install hardwon
```

Optional: `pip install "hardwon[llm]"` for the OpenAI-compatible refiner.

More detail: [INSTALL.md](INSTALL.md).

## Honest scope

- MVP is the **experience library** route: distill → store → retrieve → inject.
  Zero GPU, works today.
- The fine-tuning route (DPO / trajectory distillation) is **P2** — the export
  hook exists, the training pipeline does not (yet).
- `HeuristicRefiner` lessons are mechanically simple by design: they prove the
  pipeline. Plug in `LLMRefiner` for richer lessons — the write gate applies
  to it identically.

## License

MIT
