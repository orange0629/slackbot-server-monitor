"""Calibrate the judge's score scale for a model, against a gold set.

The tag gate (PAPER_CURATOR_TAG_SCORE_THRESHOLD) is only meaningful relative to
the scale a given model actually uses, and small models do NOT use the whole
0-10 range. Run this BEFORE adding a model to PAPER_CURATOR_VLLM_ENDPOINTS: if
its score ceiling sits below the threshold it can never tag anything, and the
digest silently comes out empty (exactly what gemma-4-E2B did from 2026-07-10).

Usage:
    # calibrate whichever calibrated endpoint is live
    python -m paper_curator.calibrate

    # calibrate a candidate model before trusting it
    python -m paper_curator.calibrate --endpoint http://burger:8003 --model Qwen/Qwen3.5-9B

Gold set (built fresh, cached to data/calibration_gold.json):
    positives    lab members' own arXiv papers — in-scope by construction
    hard_neg     mid-pool papers from today's crawl (plausible but not lab work)
    easy_neg     bottom-of-pool papers

Read the output as: pick the lowest threshold that still rejects the easy
negatives. Precision here is a LOWER bound — with a broad lab, some "hard
negatives" are genuinely interesting, so a false positive is not always false.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from typing import Dict, List

from config import (
    PAPER_CURATOR_TAG_SCORE_THRESHOLD,
    PAPER_CURATOR_VLLM_ENDPOINTS,
)

from . import embeddings, llm, paths, profiles, sources

GOLD = os.path.join(paths.ROOT, "calibration_gold.json")
ATOM = {"a": "http://www.w3.org/2005/Atom"}


def _fetch_lab_papers(arxiv_ids: List[str]) -> List[Dict]:
    """Abstracts for the lab's own arXiv papers, batched through the throttle."""
    out = []
    for i in range(0, len(arxiv_ids), 50):
        chunk = arxiv_ids[i:i + 50]
        r = sources._arxiv_get({"id_list": ",".join(chunk), "max_results": len(chunk)})
        for e in ET.fromstring(r.text).findall("a:entry", ATOM):
            abstract = (e.findtext("a:summary", "", ATOM) or "").strip()
            if abstract:
                out.append({"title": (e.findtext("a:title", "", ATOM) or "").strip(),
                            "abstract": abstract,
                            "source": "arxiv:lab-pub"})
        time.sleep(1)
    return out


def build_gold(members: List[Dict]) -> Dict:
    ids = []
    for m in members:
        for p in (m.get("publications") or []):
            mm = re.search(r"arxiv\.org/abs/([^v\s?]+)", p.get("url") or "")
            if mm:
                ids.append(mm.group(1))
    positives = _fetch_lab_papers(list(dict.fromkeys(ids)))

    blob = json.load(open(paths.ARXIV_CACHE))
    titles = {p["title"] for p in positives}
    pool = [p for p in blob.get("papers", [])
            if p.get("abstract") and p.get("title") not in titles]
    sim = embeddings.embed_papers(pool) @ embeddings.load_or_build_member_embeds(members)[1].T
    order = sorted(range(len(pool)), key=lambda i: -float(sim[i].max()))
    mid = len(order) // 2
    return {"positives": positives,
            "hard_neg": [pool[i] for i in order[mid - 15:mid + 15]],
            "easy_neg": [pool[i] for i in order[-15:]]}


def sweep(gold: Dict, members: List[Dict], base: str, model: str) -> None:
    papers = gold["positives"] + gold["hard_neg"] + gold["easy_neg"]
    kind = (["pos"] * len(gold["positives"]) + ["hard"] * len(gold["hard_neg"])
            + ["easy"] * len(gold["easy_neg"]))
    triples = llm._member_triples(papers, members)
    print(f"{len(papers)} papers ({dict(collections.Counter(kind))}) "
          f"x {len(members)} members = {len(triples)} prompts -> {model}\n")

    rows = llm._run_fanout(
        triples,
        lambda p, t, e: llm._judge_one_endpoint(base, model, p, t, e),
        max_workers=16, max_failures=100, label=model)
    if rows is None:
        print("judge aborted (backend down or wedged)")
        return

    best: Dict[int, int] = collections.defaultdict(int)
    for p_idx, _, _, score, _ in rows:
        best[p_idx] = max(best[p_idx], score)
    by = collections.defaultdict(list)
    for i, k in enumerate(kind):
        by[k].append(best[i])

    ceiling = max(best.values())
    print(f"score ceiling: {ceiling}   (tag threshold is "
          f"{PAPER_CURATOR_TAG_SCORE_THRESHOLD})")
    if ceiling < PAPER_CURATOR_TAG_SCORE_THRESHOLD:
        print("  *** UNUSABLE: this model can never reach the threshold. It would "
              "tag nothing and the digest would be empty. ***")
    for k in ("pos", "hard", "easy"):
        print(f"  {k:5s} {sorted(by[k], reverse=True)}")

    print(f"\n  {'th':>3s} {'recall(pos)':>13s} {'FP hard':>9s} {'FP easy':>9s}")
    for th in range(4, 11):
        tp = sum(1 for s in by["pos"] if s >= th)
        fh = sum(1 for s in by["hard"] if s >= th)
        fe = sum(1 for s in by["easy"] if s >= th)
        star = "  <-- configured" if th == PAPER_CURATOR_TAG_SCORE_THRESHOLD else ""
        print(f"  {th:3d} {tp:6d}/{len(by['pos']):<6d} {fh:4d}/{len(by['hard']):<4d} "
              f"{fe:4d}/{len(by['easy']):<4d}{star}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", help="vLLM base URL (default: first live "
                                       "calibrated endpoint)")
    ap.add_argument("--model", help="model id the endpoint serves")
    ap.add_argument("--rebuild-gold", action="store_true",
                    help="refetch the gold set instead of reusing the cache")
    args = ap.parse_args(argv)

    cache = profiles.refresh_profiles()
    members = [m for m in cache["members"]
               if llm._interest_themes(m.get("interests"))]

    if args.endpoint:
        if not args.model:
            print("--model is required with --endpoint", file=sys.stderr)
            return 2
        base, model = args.endpoint, args.model
    else:
        picked = llm._pick_endpoint()
        if not picked:
            print("no live calibrated endpoint; pass --endpoint/--model",
                  file=sys.stderr)
            return 1
        base, model = picked

    if args.rebuild_gold or not os.path.exists(GOLD):
        gold = build_gold(members)
        json.dump(gold, open(GOLD, "w"))
        print(f"built gold set -> {GOLD}")
    else:
        gold = json.load(open(GOLD))

    sweep(gold, members, base, model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
