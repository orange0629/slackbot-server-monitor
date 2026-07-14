"""A durable, human-owned ground truth for the paper judge.

Everything else we can measure is a proxy. Agreement with the incumbent judge
measures continuity, not correctness — if the incumbent had bad taste, a judge
that reproduces it scores perfectly. The bi-encoder is the upstream filter, so
scoring against it is circular. The only non-circular signals are:

  1. Lab-authored papers. A paper a member wrote is, by construction, a paper
     that member wants to read. Seeded automatically (`--seed`). Free, but it
     measures "is this paper like my past work", not "do I want to read it" —
     and it says nothing about what the judge should REJECT.
  2. Human labels. The real thing. Expensive, so spend them where they are
     informative: on the papers the judges DISAGREE about, which is what
     `paper_curator.replay --label` queues up.

Files (under data/eval/):
    ground_truth.jsonl  one {id, title, label, by, ...} per line; append-only
    label_queue.jsonl   papers awaiting a human label, disagreements first

Labels: must_read | relevant | irrelevant
    must_read  -> belongs in the main post
    relevant   -> fine in the overflow thread, not the main post
    irrelevant -> should not have surfaced at all

Usage:
    python -m paper_curator.groundtruth --seed        # lab-authored positives
    python -m paper_curator.groundtruth --queue       # show what needs labelling
    python -m paper_curator.groundtruth --label <id> --as must_read
    python -m paper_curator.groundtruth --score       # score the current judge
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

from . import paths

EVAL = os.path.join(paths.ROOT, "eval")
TRUTH = os.path.join(EVAL, "ground_truth.jsonl")
QUEUE = os.path.join(EVAL, "label_queue.jsonl")
GOLD = os.path.join(paths.ROOT, "calibration_gold.json")

LABELS = ("must_read", "relevant", "irrelevant")


def _read(path: str) -> List[Dict]:
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _append(path: str, rows: List[Dict]) -> None:
    os.makedirs(EVAL, exist_ok=True)
    with open(path, "a") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def labelled() -> Dict[str, Dict]:
    """id -> most recent label (later lines win, so a label can be corrected)."""
    return {r["id"]: r for r in _read(TRUTH)}


def seed() -> int:
    """Seed from the calibration gold set: lab-authored papers are must_read."""
    if not os.path.exists(GOLD):
        print(f"no gold set at {GOLD}; run: python -m paper_curator.calibrate "
              f"--rebuild-gold")
        return 0
    gold = json.load(open(GOLD))
    have = labelled()
    rows = []
    for p in gold.get("positives", []):
        # gold positives are keyed by title (they are fetched papers, not pool
        # entries, so they carry no feed id)
        pid = p.get("id") or "title:" + "".join(
            c for c in p["title"].casefold() if c.isalnum())[:60]
        if pid in have:
            continue
        rows.append({"id": pid, "title": p["title"],
                     "source": p.get("source", "arxiv"),
                     "label": "must_read", "by": "lab_authored",
                     "note": "written by a lab member"})
    _append(TRUTH, rows)
    return len(rows)


def enqueue(replays: List[Dict]) -> int:
    """Queue main-post papers that have no label yet, disagreements first.

    A paper both judges chose tells us little — they already agree. A paper only
    one of them chose is exactly where a human label changes our estimate of
    which judge is better, so those go to the top of the queue.
    """
    have = labelled()
    queued = {r["id"] for r in _read(QUEUE)}
    rows = []
    for r in replays:
        old = {p["id"]: p for p in r["incumbent_main"]}
        new = {p["id"]: p for p in r["current_main"]}
        for pid in set(old) | set(new):
            if pid in have or pid in queued:
                continue
            p = new.get(pid) or old[pid]
            disputed = (pid in old) != (pid in new)
            rows.append({"id": pid, "title": p["title"],
                         "source": p.get("source", ""), "day": r["day"],
                         "picked_by": ("current" if pid in new else "") +
                                      ("+incumbent" if pid in old else ""),
                         "disputed": disputed})
            queued.add(pid)
    rows.sort(key=lambda r: not r["disputed"])       # disputed first
    _append(QUEUE, rows)
    return len(rows)


def score() -> None:
    """Score the current judge against the human labels we actually have."""
    truth = labelled()
    human = {k: v for k, v in truth.items() if v["by"] == "human"}
    if not truth:
        print("ground truth is empty; run --seed and/or label some papers")
        return
    # Pull the current judge's scores for labelled papers out of the replays.
    seen: Dict[str, int] = {}
    for f in sorted(os.listdir(EVAL)) if os.path.isdir(EVAL) else []:
        if not f.startswith("replay_"):
            continue
        r = json.load(open(os.path.join(EVAL, f)))
        for pid, row in r["all_scores"].items():
            if row.get("current") is not None:
                seen[pid] = max(seen.get(pid, 0), row["current"])
    both = [(truth[p]["label"], s) for p, s in seen.items() if p in truth]
    if not both:
        print(f"{len(truth)} labelled papers, but none appear in a replay yet — "
              f"run: python -m paper_curator.replay --days 5")
        return
    print(f"ground truth: {len(truth)} papers "
          f"({len(human)} human-labelled, {len(truth)-len(human)} lab-authored)")
    print(f"scored against {len(both)} of them that appear in a replay\n")
    from config import PAPER_CURATOR_TAG_SCORE_THRESHOLD as THR
    for lab in LABELS:
        got = [s for l, s in both if l == lab]
        if not got:
            continue
        over = sum(1 for s in got if s >= THR)
        print(f"  {lab:11s} n={len(got):3d}  mean judge score={sum(got)/len(got):4.1f}  "
              f"{over}/{len(got)} would be tagged (>= {THR})")
    print("\nWant: must_read tagged, irrelevant not. `relevant` may fall either way.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", action="store_true")
    ap.add_argument("--queue", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--label", metavar="ID")
    ap.add_argument("--as", dest="lab", choices=LABELS)
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)

    if a.seed:
        print(f"seeded {seed()} lab-authored papers -> {TRUTH}")
    if a.label:
        if not a.lab:
            print("--label needs --as {must_read|relevant|irrelevant}")
            return 2
        q = {r["id"]: r for r in _read(QUEUE)}
        t = q.get(a.label, {})
        _append(TRUTH, [{"id": a.label, "title": t.get("title", ""),
                         "source": t.get("source", ""), "label": a.lab,
                         "by": "human", "note": a.note}])
        print(f"labelled {a.label} as {a.lab}")
    if a.queue:
        have = labelled()
        todo = [r for r in _read(QUEUE) if r["id"] not in have]
        print(f"{len(todo)} papers awaiting a label (disputed first):\n")
        for r in todo[:40]:
            flag = "DISPUTED" if r.get("disputed") else "agreed  "
            print(f"  [{flag}] {r['id']:24s} picked_by={r.get('picked_by',''):18s}")
            print(f"             {r['title'][:88]}")
        print(f"\nlabel with: python -m paper_curator.groundtruth --label <id> "
              f"--as must_read|relevant|irrelevant")
    if a.score:
        score()
    if not any([a.seed, a.queue, a.score, a.label]):
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
