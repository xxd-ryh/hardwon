"""The experience library: JSONL-backed storage, retrieval, lifecycle.

Invariants:
- quarantined lessons are stored but NEVER retrieved or injected
- disputed lessons are retrievable but flagged - never silently authoritative
- every lesson keeps provenance (source_task_id, source_fp)
- task_id idempotency: re-distilling the same task adds nothing new
"""
from __future__ import annotations

import json
import os
import threading
from typing import Callable

from .models import Lesson, Trace, new_id
from .pollution import detect_conflict, scan_lesson


class Library:
    def __init__(self, path: str, max_lessons: int = 500):
        self.path = path
        self.max_lessons = max_lessons
        self._lock = threading.Lock()
        self.lessons: dict[str, Lesson] = {}
        self._fps: set[str] = set()   # trace fingerprints already distilled
        self.stats = {"writes": 0, "rejected": 0, "quarantined": 0,
                      "conflicts": 0, "evicted": 0}
        if os.path.exists(path):
            self._load()

    # ---------- persistence ----------

    def _load(self) -> None:
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("_type") == "fps":
                    self._fps.update(rec["fps"])
                    continue
                les = Lesson.from_dict(rec)
                self.lessons[les.id] = les

    def _save(self) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for les in self.lessons.values():
                f.write(json.dumps(les.to_dict(), ensure_ascii=False) + "\n")
            f.write(json.dumps({"_type": "fps", "fps": sorted(self._fps)},
                               ensure_ascii=False) + "\n")
        os.replace(tmp, self.path)

    # ---------- write path ----------

    def distill_write(self, trace: Trace, candidates: list[dict]) -> dict:
        """Apply distiller output through the write gate.

        candidates: list of {kind, condition, body}
        Returns a report: accepted / quarantined / duplicate counts.
        Idempotent by trace fingerprint: the same trace is distilled once.
        """
        with self._lock:
            fp = trace.fingerprint()
            if fp in self._fps:
                return {"accepted": [], "quarantined": [], "skipped": "duplicate_trace"}
            self._fps.add(fp)

            accepted: list[Lesson] = []
            quarantined: list[dict] = []
            for c in candidates:
                scan = scan_lesson(c["condition"], c["body"])
                if not scan.clean:
                    les = Lesson(id=new_id("les"), kind=c["kind"],
                                 condition=c["condition"], body=c["body"],
                                 source_task_id=trace.task_id, source_fp=fp,
                                 quarantined=True)
                    self.lessons[les.id] = les
                    quarantined.append({"lesson": les.to_dict(), "reason": scan.to_dict()})
                    self.stats["quarantined"] += 1
                    self.stats["rejected"] += 1
                    continue
                # conflict check against existing clean lessons
                disputed_with = ""
                for existing in self.lessons.values():
                    if existing.quarantined or existing.disputed:
                        continue
                    if detect_conflict(existing.body, c["body"]):
                        disputed_with = existing.id
                        break
                les = Lesson(id=new_id("les"), kind=c["kind"],
                             condition=c["condition"], body=c["body"],
                             source_task_id=trace.task_id, source_fp=fp,
                             disputed=bool(disputed_with),
                             disputed_with=disputed_with)
                if disputed_with:
                    self.stats["conflicts"] += 1
                self.lessons[les.id] = les
                accepted.append(les)
                self.stats["writes"] += 1

            self._evict_locked()
            self._save()
            return {"accepted": [l.id for l in accepted],
                    "quarantined": quarantined, "skipped": None}

    # ---------- read path ----------

    def retrieve(self, task: str, k: int = 3,
                 rank: Callable[[Lesson, str], float] | None = None) -> list[Lesson]:
        """Top-k lessons for a task. Quarantined entries are never returned.
        Disputed entries are returned last and flagged."""
        with self._lock:
            pool = [l for l in self.lessons.values()
                    if not l.quarantined]
            if rank is None:
                rank = default_rank
            scored = sorted(pool, key=lambda l: (rank(l, task),
                                                 -int(l.pinned)),
                            reverse=True)
            # pinned first, then score; disputed sink to the end
            scored.sort(key=lambda l: (not l.pinned, -default_rank(l, task),
                                       l.disputed))
            hits = scored[:k]
            for h in hits:
                h.hits += 1
            self._save()
            return hits

    def record_outcome(self, lesson_ids: list[str], success: bool) -> None:
        with self._lock:
            for lid in lesson_ids:
                if lid in self.lessons and success:
                    self.lessons[lid].useful += 1
            self._save()

    def _evict_locked(self) -> None:
        """Evict lowest-value unpinned lessons when over capacity.
        Value = useful*2 + hits; quarantined evicted first."""
        if len(self.lessons) <= self.max_lessons:
            return
        ordered = sorted(
            self.lessons.values(),
            key=lambda l: (not l.quarantined, l.pinned,
                           l.useful * 2 + l.hits))
        while len(self.lessons) > self.max_lessons:
            victim = ordered.pop(0)
            self.lessons.pop(victim.id, None)
            self.stats["evicted"] += 1

    # ---------- human lifecycle ops ----------

    def pin(self, lesson_id: str) -> bool:
        with self._lock:
            if lesson_id in self.lessons:
                self.lessons[lesson_id].pinned = True
                self.lessons[lesson_id].disputed = False
                self._save()
                return True
            return False

    def delete(self, lesson_id: str) -> bool:
        with self._lock:
            if lesson_id in self.lessons:
                del self.lessons[lesson_id]
                self._save()
                return True
            return False

    def adjudicate(self, lesson_id: str, keep: bool) -> bool:
        """Human resolves a disputed pair: keep or drop the flagged lesson."""
        with self._lock:
            les = self.lessons.get(lesson_id)
            if not les or not les.disputed:
                return False
            if not keep:
                del self.lessons[lesson_id]
            else:
                les.pinned = True
                les.disputed = False
            other = self.lessons.get(les.disputed_with)
            if other:
                other.disputed = False
            self._save()
            return True

    def purge(self) -> int:
        """Remove all quarantined lessons. Returns count removed."""
        with self._lock:
            doomed = [lid for lid, l in self.lessons.items() if l.quarantined]
            for lid in doomed:
                del self.lessons[lid]
            self._save()
            return len(doomed)

    def export_jsonl(self, path: str) -> None:
        with self._lock:
            with open(path, "w", encoding="utf-8") as f:
                for les in self.lessons.values():
                    f.write(json.dumps(les.to_dict(), ensure_ascii=False) + "\n")


def default_rank(lesson: Lesson, task: str) -> float:
    """Token-overlap relevance between the lesson condition and the task."""
    t_tokens = set(_tokens(task))
    c_tokens = set(_tokens(lesson.condition))
    if not c_tokens:
        return 0.0
    overlap = len(t_tokens & c_tokens)
    # usefulness nudges ties
    return overlap + lesson.useful * 0.05 + lesson.hits * 0.01


def _tokens(text: str) -> list[str]:
    return [t for t in text.lower().replace("?", " ").split() if len(t) > 1]
