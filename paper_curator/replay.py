"""Replay archived digest days through the CURRENT judge, one day at a time.

Every scheduled run archives its candidate pool and the judge's output to
`runs/<stamp>/{in,out}.json`. `in.json` is the post-bi-encoder candidate pool —
exactly what the judge saw — so re-scoring it is a faithful replay of the LLM
stage without re-crawling. The archived `out.json` scores are the judgments that
produced the digests the lab actually received, so they serve as the incumbent
baseline to compare a new judge against.

    python -m paper_curator.replay --days 5              # 5 most recent days
    python -m paper_curator.replay --day 20260708T130900Z
    python -m paper_curator.replay --days 5 --label      # emit a labelling file

Writes per-day results to data/eval/replay_<stamp>.json and prints, per day,
which papers the current judge would put in the main post vs which the incumbent
actually did.

IMPORTANT: the baseline is the incumbent judge, NOT ground truth. Agreement with
it measures continuity, not correctness. For correctness use --label to emit the
disagreements for human review, and score against data/eval/ground_truth.jsonl
(see paper_curator.groundtruth).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Optional

from config import (PAPER_CURATOR_MAX_MAIN_POST, PAPER_CURATOR_MAX_TAGS_PER_MEMBER,
                    PAPER_CURATOR_TAG_SCORE_THRESHOLD)

from . import curator, llm, paths

RUNS = os.path.join(paths.ROOT, "runs")
EVAL = os.path.join(paths.ROOT, "eval")


def _run_dirs() -> List[str]:
    out = []
    for d in sorted(glob.glob(os.path.join(RUNS, "2026*"))):
        if (os.path.exists(os.path.join(d, "in.json"))
                and os.path.exists(os.path.join(d, "out.json"))):
            out.append(d)
    return out


def _main_post(papers: List[Dict], judgments: List[Optional[Dict]],
               members: List[Dict]) -> List[Dict]:
    """Papers -> the main post, through the production ranking."""
    items = curator.rank_items(papers, judgments, members)
    items = curator._apply_tag_cap(items, PAPER_CURATOR_MAX_TAGS_PER_MEMBER)
    main, _ = curator._split_main(items)
    return main


def replay_day(dirs: List[str]) -> Dict:
    """Replay one CALENDAR DAY.

    A day's candidate pool is judged in batches of PAPER_CURATOR_REMOTE_BATCH_SIZE,
    and each batch archives its own in/out pair. Ranking happens across the whole
    day, so the batches must be reassembled — replaying a single batch ranks
    within a fragment of the pool and understates what the digest contained.
    """
    stamp = os.path.basename(dirs[0])[:8]
    papers, members, old_raw = [], [], {}
    seen = set()
    for d in dirs:
        src = json.load(open(os.path.join(d, "in.json")))
        members = members or src["members"]
        for p in src["papers"]:
            if p["id"] not in seen:
                seen.add(p["id"])
                papers.append(p)
        for j in json.load(open(os.path.join(d, "out.json")))["judgments"]:
            old_raw.setdefault(j["id"], j)

    # Incumbent: the judgments that actually shipped that day. Deep-copied
    # because rank_items mutates the judgment dicts (prestige, rank_score).
    old_j = [json.loads(json.dumps(old_raw.get(p["id"]))) if p["id"] in old_raw else None
             for p in papers]
    # The incumbent predates n_interested; recover it from its per_member scores
    # so both judges are ranked by the same rule.
    for j in old_j:
        if j and "n_interested" not in j:
            j["n_interested"] = sum(
                1 for v in (j.get("per_member") or {}).values()
                if v.get("score", 0) >= PAPER_CURATOR_TAG_SCORE_THRESHOLD)

    new_j = llm.judge_papers([dict(p) for p in papers], members)

    old_main = _main_post([dict(p) for p in papers], old_j, members)
    new_main = _main_post([dict(p) for p in papers], new_j, members)

    def brief(items):
        return [{"id": i["paper"]["id"], "title": i["paper"]["title"],
                 "source": i["paper"].get("source", ""),
                 "score": i["judgment"].get("score"),
                 "n_interested": i["judgment"].get("n_interested"),
                 "tags": i["judgment"].get("tags", [])} for i in items]

    return {
        "day": stamp,
        "n_candidates": len(papers),
        "incumbent_main": brief(old_main),
        "current_main": brief(new_main),
        "all_scores": {p["id"]: {"title": p["title"], "source": p.get("source", ""),
                                 "incumbent": (old_j[i] or {}).get("score"),
                                 "current": (new_j[i] or {}).get("score")}
                       for i, p in enumerate(papers)},
    }


def _print_day(r: Dict) -> None:
    old = {p["id"]: p for p in r["incumbent_main"]}
    new = {p["id"]: p for p in r["current_main"]}
    both = set(old) & set(new)
    print(f"\n=== {r['day']}  ({r['n_candidates']} candidates) ===")
    print(f"    incumbent main={len(old)}  current main={len(new)}  "
          f"overlap={len(both)}")
    for pid, p in new.items():
        mark = "=" if pid in both else "+"
        print(f"  {mark} [{p['source'][:10]:10s}] s={p['score']} n={p['n_interested']} "
              f"{p['title'][:78]}")
    for pid, p in old.items():
        if pid not in both:
            print(f"  - [{p['source'][:10]:10s}] s={p['score']} "
                  f"{p['title'][:78]}   (incumbent only)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", help="a single run stamp, e.g. 20260708T130900Z")
    ap.add_argument("--days", type=int, default=5,
                    help="replay the N most recent archived days")
    ap.add_argument("--label", action="store_true",
                    help="append the main-post papers to the labelling queue")
    a = ap.parse_args(argv)

    os.makedirs(EVAL, exist_ok=True)
    # Group the archived batches back into calendar days.
    by_day: Dict[str, List[str]] = {}
    for d in _run_dirs():
        by_day.setdefault(os.path.basename(d)[:8], []).append(d)
    if a.day:
        key = a.day[:8]
        days = [by_day[key]] if key in by_day else []
    else:
        days = [by_day[k] for k in sorted(by_day)][-a.days:]

    results = []
    for dirs in days:
        print(f"replaying {os.path.basename(dirs[0])[:8]} "
              f"({len(dirs)} batch(es)) ...", flush=True)
        r = replay_day(dirs)
        json.dump(r, open(os.path.join(EVAL, f"replay_{r['day']}.json"), "w"), indent=1)
        _print_day(r)
        results.append(r)

    tot_o = sum(len(r["incumbent_main"]) for r in results)
    tot_n = sum(len(r["current_main"]) for r in results)
    tot_b = sum(len({p["id"] for p in r["incumbent_main"]}
                    & {p["id"] for p in r["current_main"]}) for r in results)
    print(f"\n{'='*70}\n{len(results)} days: incumbent posted {tot_o}, current posts "
          f"{tot_n}, {tot_b} in common "
          f"({100*tot_b/max(tot_o,1):.0f}% of the incumbent's picks retained)")
    print(f"per-day detail -> {EVAL}/replay_*.json")

    if a.label:
        from .groundtruth import enqueue
        n = enqueue(results)
        print(f"queued {n} unlabelled papers -> {EVAL}/label_queue.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
