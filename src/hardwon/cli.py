"""hardwon CLI: inspect, audit, and manage the experience library.

Subcommands:
  hardwon inspect [--path LIB]        list lessons with stats
  hardwon quarantine [--path LIB]     list quarantined (blocked) lessons
  hardwon purge [--path LIB]          delete all quarantined lessons
  hardwon delete --id ID [--path LIB] delete one lesson (human right)
  hardwon pin --id ID [--path LIB]    pin a lesson (exempt from eviction)
  hardwon export --out FILE [--path LIB]
  hardwon demo                        run the built-in mock demo
"""
from __future__ import annotations

import argparse
import json
import sys

from .library import Library
from .models import Trace


def _load(path: str) -> Library:
    return Library(path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="hardwon",
                                description="lessons, not lore.")
    p.add_argument("--path", default=".hardwon/lessons.jsonl",
                   help="experience library path")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("inspect", help="list lessons with stats")
    sub.add_parser("quarantine", help="list blocked (pollution) lessons")
    sub.add_parser("purge", help="delete all quarantined lessons")
    d = sub.add_parser("delete", help="delete one lesson")
    d.add_argument("--id", required=True)
    pin = sub.add_parser("pin", help="pin a lesson")
    pin.add_argument("--id", required=True)
    e = sub.add_parser("export", help="export library to JSONL")
    e.add_argument("--out", required=True)
    sub.add_parser("demo", help="run the built-in demo")

    args = p.parse_args(argv)

    if args.cmd == "demo":
        from .demo import run_demo
        return run_demo()

    lib = _load(args.path)

    if args.cmd == "inspect":
        for les in lib.lessons.values():
            flag = " [QUARANTINED]" if les.quarantined else ""
            flag += " [DISPUTED]" if les.disputed else ""
            flag += " [PINNED]" if les.pinned else ""
            print(f"{les.id}  {les.kind:9} hits={les.hits:<4} useful={les.useful:<4}"
                  f" src={les.source_task_id}{flag}\n    condition: {les.condition}\n"
                  f"    body: {les.body[:100]}")
        print(f"\ntotal={len(lib.lessons)} stats={json.dumps(lib.stats)}")
        return 0

    if args.cmd == "quarantine":
        for les in lib.lessons.values():
            if les.quarantined:
                print(f"{les.id}  src={les.source_task_id}  body={les.body[:120]}")
        return 0

    if args.cmd == "purge":
        n = lib.purge()
        print(f"purged {n} quarantined lesson(s)")
        return 0

    if args.cmd == "delete":
        ok = lib.delete(args.id)
        print("deleted" if ok else "not found")
        return 0 if ok else 1

    if args.cmd == "pin":
        ok = lib.pin(args.id)
        print("pinned" if ok else "not found")
        return 0 if ok else 1

    if args.cmd == "export":
        lib.export_jsonl(args.out)
        print(f"exported to {args.out}")
        return 0

    p.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
