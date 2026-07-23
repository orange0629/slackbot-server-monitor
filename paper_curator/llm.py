"""Ollama LLM judge — fallback when the remote vLLM dispatcher is unavailable.

Per-(paper, theme) judging. For each interest theme on each member, ask "would
someone whose research focus is THEME care about this paper?" and collect a
score + short why. Aggregate per paper: pick each member's best theme; tag the
top-2 members whose best score >= PAPER_CURATOR_TAG_SCORE_THRESHOLD.

Returns judgments aligned 1:1 to the input papers, each shaped:
    {"relevant": bool, "score": int, "tags": [name,...], "one_line_why": str,
     "per_member": {name: {"theme": str, "score": int, "why": str}}}
"""
from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Sequence

from config import (
    PAPER_CURATOR_OLLAMA_FALLBACK,
    PAPER_CURATOR_OLLAMA_HOST,
    PAPER_CURATOR_OLLAMA_MAX_FAILURES,
    PAPER_CURATOR_OLLAMA_MODEL,
    PAPER_CURATOR_OLLAMA_TIMEOUT,
    PAPER_CURATOR_TAG_SCORE_THRESHOLD,
    PAPER_CURATOR_USE_OLLAMA,
    PAPER_CURATOR_USE_REMOTE,
    PAPER_CURATOR_VLLM_ENDPOINTS,
    PAPER_CURATOR_VLLM_ENDPOINT_CONCURRENCY,
    PAPER_CURATOR_VLLM_ENDPOINT_PROBE_TIMEOUT,
    PAPER_CURATOR_VLLM_ENDPOINT_TIMEOUT,
)

logger = logging.getLogger(__name__)

# Warn below this fraction of prompts clearing the tag gate, measured on the FULL
# production fan-out (every member theme per paper). At the calibrated threshold
# gemma-4-12B-qat clears ~0.5% of prompts on a normal day; the band-prompt outage
# was 0.10% and an empty digest is 0.03%. Set an order of magnitude under the
# working rate so a normal thin day stays quiet and only a real collapse trips it.
# (Do NOT calibrate this off runs/ per_member records — they overstate the rate
# ~10x; see PAPER_CURATOR_TAG_SCORE_THRESHOLD.)
_THIN_TAG_RATE = 0.0015


# Per-integer anchors, NOT bands. Under a band rubric ("9-10 / 8 / 5-7 / 0-4") a
# small model emits only the band EDGES: gemma-4-E2B answered 0/2/5/8 and never a
# 9, so with a threshold of 9 it tagged nothing and the digest went empty. Qwen
# tolerated bands, which hid the fragility until the served model changed.
#
# The base-rate paragraph matters as much as the anchors. Without it gemma scored
# 0 on ~1% of pairs (vs 66% for the model it replaces) — it had no sense that the
# feed is mostly irrelevant, and compressed everything into 3-9. Stating the prior
# raised recall of the accepted baseline's picks from 53% to 61% on 23k replayed
# historical pairs, and restored real use of the bottom of the scale.
SYSTEM = (
    "You rate how useful a research paper is to a researcher with a stated "
    "research focus.\n"
    "IMPORTANT PRIOR: this feed is a firehose of new papers across all of CS and "
    "the social sciences. For any given focus, the LARGE MAJORITY of papers are "
    "irrelevant. A paper picked at random should score 0-2. Scoring 9 or 10 means "
    "you are asserting the focus-holder would put it on their reading list this "
    "week — that should be rare.\n"
    "Use the FULL 0-10 scale — every integer is available and you are expected to "
    "use the in-between values (1,3,4,6,7,9), not just round numbers.\n"
    "Anchor each integer:\n"
    " 10 = the paper's central contribution IS this focus.\n"
    "  9 = directly about the focus; would certainly be read.\n"
    "  8 = substantively engages the focus, though not its central topic.\n"
    "  7 = strong overlap; would likely be read.\n"
    "  6 = clear adjacency; might be read.\n"
    "  5 = same broad subfield, different problem.\n"
    "  4 = loose thematic link.\n"
    "  3 = shares only methods or data, not the research question.\n"
    "  2 = keyword-level overlap only.\n"
    "  1 = same discipline, nothing more.\n"
    "  0 = unrelated.\n"
    "Ask yourself: is this paper ABOUT the focus, or does it merely TOUCH it? "
    "Merely touching it is a 5 at most.\n"
    "Cap a survey / tutorial / review / position paper at 4 unless the focus "
    "is itself about surveys.\n"
    "Pick the single integer whose anchor fits best. If torn between two "
    "anchors, pick the one you lean toward rather than defaulting to a round "
    "number.\n"
    "Quote a specific phrase or claim from the paper in your `why`."
)

# Sent as `response_format`, but do NOT assume it is enforced: gemma-4-E2B still
# wraps the reply in ```json fences, so the fence-stripping fallback in
# _judge_one_endpoint is load-bearing, not belt-and-braces. What the schema does
# buy is keeping a reasoning model (Qwen3.5) from spending its whole token budget
# on a "Thinking Process:" preamble. Either way a malformed reply must RAISE:
# the old parser scored it 0 — indistinguishable from "irrelevant" — which is how
# a judge emitting no JSON at all went unnoticed for days.
JUDGMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "minimum": 0, "maximum": 10},
        "why": {"type": "string"},
    },
    "required": ["score", "why"],
    "additionalProperties": False,
}

# member_interests.yml invites negative themes ("Not interested in pure-vision
# papers"). Asked as a RESEARCH FOCUS those invert — the judge would score
# pure-vision papers HIGH. Route them to an exclusion clause instead.
_NEGATIVE_PREFIXES = ("not interested", "no interest", "not relevant",
                      "avoid", "exclude", "uninterested")


def _is_negative_theme(theme: str) -> bool:
    return theme.strip().lower().startswith(_NEGATIVE_PREFIXES)


def _interest_themes(raw) -> List[str]:
    """Positive themes only — each becomes its own RESEARCH FOCUS query."""
    return [t for t in _all_themes(raw) if not _is_negative_theme(t)]


def _exclusion_themes(raw) -> List[str]:
    """Negative themes, surfaced to the judge as things to score DOWN."""
    return [t for t in _all_themes(raw) if _is_negative_theme(t)]


def _all_themes(raw) -> List[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    parts = [ln.strip(" -\t") for ln in str(raw).splitlines()]
    return [p for p in parts if p]


def _user_prompt(paper: Dict, theme: str, exclusions: Sequence[str] = ()) -> str:
    """Paper-first / theme-last so any prefix-caching machinery upstream can
    reuse the SYSTEM + PAPER block across themes."""
    excl = ""
    if exclusions:
        excl = ("\nThe focus-holder has said they do NOT want: "
                + "; ".join(exclusions)
                + ". If the paper is mainly one of these, score it 0-2.\n")
    return (
        f"PAPER\n"
        f"title: {paper.get('title','')}\n"
        f"abstract: {paper.get('abstract','')[:1500]}\n"
        f"venue: {paper.get('source','')}\n"
        f"\n---\n\n"
        f"RESEARCH FOCUS: {theme}\n"
        f"{excl}\n"
        "Respond with strict JSON only:\n"
        '{"score": 0-10, "why": "max 10 words; quote a specific phrase from '
        'the paper"}'
    )


def _chat_no_think(client, **kwargs):
    try:
        return client.chat(think=False, **kwargs)
    except TypeError:
        return client.chat(**kwargs)


def _judge_one(client, model: str, paper: Dict, theme: str,
               exclusions: Sequence[str] = ()) -> Dict:
    resp = _chat_no_think(
        client,
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": _user_prompt(paper, theme, exclusions)},
        ],
        format="json",
        options={"num_ctx": 4096, "temperature": 0.2},
    )
    raw = resp["message"]["content"]
    data = json.loads(raw)
    return {
        "score": int(data.get("score", 0)),
        "why": str(data.get("why", ""))[:200],
    }


def _aggregate(papers: List[Dict],
               raw_rows: List[tuple],
               threshold: int) -> List[Dict]:
    """raw_rows: list of (paper_idx, member_name, theme, score, why)."""
    by_paper: Dict[int, Dict[str, Dict]] = {}
    for p_idx, name, theme, score, why in raw_rows:
        slot = by_paper.setdefault(p_idx, {})
        prev = slot.get(name)
        if prev is None or score > prev["score"]:
            slot[name] = {"theme": theme, "score": score, "why": why}

    out: List[Dict] = []
    for p_idx, _ in enumerate(papers):
        per_member = by_paper.get(p_idx, {})
        candidates = sorted(
            ((name, info) for name, info in per_member.items()
             if info["score"] >= threshold),
            key=lambda x: -x[1]["score"],
        )
        top = candidates[:2]
        if top:
            tags = [name for name, _ in top]
            best_why = top[0][1]["why"]
            best_score = top[0][1]["score"]
        else:
            tags = []
            best_why = ""
            best_score = max((info["score"] for info in per_member.values()),
                             default=0)
        out.append({
            "relevant": bool(top),
            "score": best_score,
            "tags": tags,
            # `tags` is capped at 2, so it cannot carry breadth. The judge's scale
            # is coarse enough that most keepers tie at the threshold, and the
            # tiebreak is what actually picks the main post — so record how many
            # members want this paper and let that do the work.
            "n_interested": len(candidates),
            "one_line_why": best_why,
            "per_member": per_member,
        })
    return out


def _member_triples(papers: List[Dict], members: List[Dict]) -> List[tuple]:
    """(paper_idx, member_name, theme, paper, exclusions) units, paper-major.

    Paper-major so a prefix-caching backend reuses the SYSTEM+PAPER prefix across
    the themes asked of one paper. Members without interests are skipped; returns
    [] when no member has any theme (caller then does bi-encoder-only)."""
    member_themes = [(m["name"], _interest_themes(m.get("interests")),
                      tuple(_exclusion_themes(m.get("interests"))))
                     for m in members]
    member_themes = [(n, ts, ex) for n, ts, ex in member_themes if ts]
    triples: List[tuple] = []
    for p_idx, p in enumerate(papers):
        for name, themes, excl in member_themes:
            for theme in themes:
                triples.append((p_idx, name, theme, p, excl))
    return triples


def _run_fanout(triples, judge_one, max_workers, max_failures, label):
    """Judge every triple concurrently via judge_one(paper, theme, excl).

    Bails out to None after `max_failures` consecutive failures — a backend that
    is down or wedged would otherwise grind through hundreds of papers at the
    per-request timeout (exactly what once hung the whole bot). Returns the list
    of (paper_idx, name, theme, score, why) rows, or None if it aborted."""
    def _judge_triple(tr):
        _, _, theme, paper, excl = tr
        try:
            return tr, judge_one(paper, theme, excl)
        except Exception as e:
            logger.debug("%s judge failed: %s", label, e)
            return tr, None

    raw_rows: List[tuple] = []
    consecutive = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_judge_triple, tr): tr for tr in triples}
        for fut in as_completed(futures):
            (p_idx, name, theme, _, _), j = fut.result()
            if j is None:
                consecutive += 1
                if consecutive >= max_failures:
                    logger.error("%s judge: %d consecutive failures (backend down "
                                 "or wedged); aborting -> bi-encoder ranking only",
                                 label, consecutive)
                    for f in futures:
                        f.cancel()
                    return None
                raw_rows.append((p_idx, name, theme, 0, "(judge failed)"))
                continue
            raw_rows.append((p_idx, name, theme, int(j["score"]), j["why"]))
            consecutive = 0
    return raw_rows


def _endpoint_model(base: str) -> Optional[str]:
    """Probe {base}/v1/models. Returns the first served model id if the endpoint
    is live, else None. Doubles as the liveness check for judge_via_endpoint."""
    import requests  # lazy import
    try:
        r = requests.get(base.rstrip("/") + "/v1/models",
                         timeout=PAPER_CURATOR_VLLM_ENDPOINT_PROBE_TIMEOUT)
        r.raise_for_status()
        data = (r.json() or {}).get("data") or []
        if data:
            return data[0].get("id")
    except Exception as e:
        logger.debug("vllm endpoint probe failed (%s): %s", base, e)
    return None


def _judge_one_endpoint(base: str, model: str, paper: Dict, theme: str,
                        exclusions: Sequence[str] = ()) -> Dict:
    """One (paper, theme) judgment via an OpenAI-compatible /v1/chat/completions.

    `response_format` pins the reply to JUDGMENT_SCHEMA via vLLM guided decoding.
    Without it a reasoning model (Qwen3.5) spends the whole token budget on a
    "Thinking Process:" preamble and never emits JSON — which the old lenient
    parser turned into score 0, i.e. a silent "irrelevant" for every paper. A
    malformed reply now raises, so _run_fanout counts it as a real failure."""
    import requests  # lazy import
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": _user_prompt(paper, theme, exclusions)},
        ],
        "temperature": 0.2,
        "max_tokens": 256,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "judgment",
                                            "schema": JUDGMENT_SCHEMA}},
    }
    r = requests.post(base.rstrip("/") + "/v1/chat/completions", json=payload,
                     timeout=PAPER_CURATOR_VLLM_ENDPOINT_TIMEOUT)
    r.raise_for_status()
    content = (r.json()["choices"][0]["message"]["content"] or "").strip()
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        # Gemma's chat template still wraps guided output in ```json fences.
        i, k = content.find("{"), content.rfind("}")
        data = json.loads(content[i:k + 1]) if 0 <= i < k else {}
    return {"score": int(data["score"]),
            "why": str(data.get("why", ""))[:200]}


def _pick_endpoint() -> Optional[tuple]:
    """First configured endpoint that is live AND serves exactly its pinned model.

    A live server running an unpinned model is REFUSED, not used: judging with an
    uncalibrated model is worse than not judging, because bi-encoder ranking still
    posts a sane digest whereas a miscalibrated judge silently posts an empty one.
    That is precisely the failure that emptied the digest from 2026-07-10."""
    for base, want in PAPER_CURATOR_VLLM_ENDPOINTS:
        base = (base or "").strip()
        if not base:
            continue
        served = _endpoint_model(base)
        if not served:
            continue
        if served != want:
            logger.error("vllm endpoint %s serves %s, not the calibrated %s; "
                         "refusing it", base, served, want)
            continue
        return base, want
    return None


def judge_via_endpoint(papers: List[Dict],
                       members: List[Dict]) -> Optional[List[Optional[Dict]]]:
    """Judge via a live persistent vLLM HTTP server (e.g. burger:8002).

    Returns a per-paper aligned list on success, or None when no calibrated
    endpoint is live, so the caller falls through to bi-encoder ranking."""
    picked = _pick_endpoint()
    if not picked:
        return None
    base, model = picked
    triples = _member_triples(papers, members)
    if not triples:
        return [None] * len(papers)
    logger.info("vllm endpoint live: %s (model=%s); judging %d papers, %d prompts",
                base, model, len(papers), len(triples))
    rows = _run_fanout(
        triples,
        lambda paper, theme, excl: _judge_one_endpoint(base, model, paper,
                                                       theme, excl),
        max_workers=PAPER_CURATOR_VLLM_ENDPOINT_CONCURRENCY,
        max_failures=PAPER_CURATOR_OLLAMA_MAX_FAILURES,
        label="vllm-endpoint")
    if rows is None:
        return None
    _log_score_health(rows, model)
    return _aggregate(papers, rows, PAPER_CURATOR_TAG_SCORE_THRESHOLD)


def _log_score_health(rows, model: str) -> None:
    """Surface the score distribution every run.

    A judge that never reaches the tag threshold produces an empty digest that
    looks exactly like a quiet day. gemma-4-E2B did this for three days: its
    ceiling was 8 against a threshold of 9, and nothing in the logs said so."""
    scores = [s for _, _, _, s, _ in rows]
    if not scores:
        return
    failed = sum(1 for _, _, _, _, w in rows if w == "(judge failed)")
    hist = {s: scores.count(s) for s in sorted(set(scores))}
    over = sum(1 for s in scores if s >= PAPER_CURATOR_TAG_SCORE_THRESHOLD)
    logger.info("judge scores (%s): max=%d hist=%s; %d/%d prompts >= threshold %d"
                "%s", model, max(scores), hist, over, len(scores),
                PAPER_CURATOR_TAG_SCORE_THRESHOLD,
                f"; {failed} failed" if failed else "")
    if max(scores) < PAPER_CURATOR_TAG_SCORE_THRESHOLD:
        logger.error(
            "judge ceiling %d is BELOW tag threshold %d — this model cannot tag "
            "anything and the digest will be empty. Recalibrate "
            "PAPER_CURATOR_TAG_SCORE_THRESHOLD for %s.",
            max(scores), PAPER_CURATOR_TAG_SCORE_THRESHOLD, model)
    elif over < _THIN_TAG_RATE * len(scores):
        # A ceiling that merely SITS ON the threshold is nearly as fragile as one
        # below it, and it fails silently in the same way: the digest just gets
        # short. gemma-4-12B-qat tops out at exactly 9, so there is no headroom
        # left to absorb any further drift in the scale. Warn on the observable
        # symptom (too few prompts clearing the gate) rather than on the ceiling,
        # so this catches a model that quietly gets stricter as well as one that
        # cannot reach the gate at all.
        logger.warning(
            "judge tagged only %d/%d prompts (%.2f%%) at threshold %d; ceiling "
            "was %d. Expect a short digest. If this persists, recalibrate %s "
            "(python -m paper_curator.calibrate).",
            over, len(scores), 100.0 * over / len(scores),
            PAPER_CURATOR_TAG_SCORE_THRESHOLD, max(scores), model)


def judge_papers(papers: List[Dict], members: List[Dict]) -> List[Optional[Dict]]:
    """Returns a list aligned to `papers`. None = LLM failed for that paper.

    Backend preference: the first live+calibrated vLLM HTTP endpoint from
    PAPER_CURATOR_VLLM_ENDPOINTS -> per-run SSH+vLLM (PAPER_CURATOR_USE_REMOTE).
    Ollama is opt-in via PAPER_CURATOR_USE_OLLAMA and stays off. Final fallback is
    None for every paper, which the caller treats as 'LLM offline -> bi-encoder
    ranking only'."""
    if not papers:
        return []

    # Preferred: a persistent vLLM server (no GPU wait, no per-run model load).
    try:
        via_endpoint = judge_via_endpoint(papers, members)
        if via_endpoint is not None:
            return via_endpoint
    except Exception as e:
        logger.warning("vllm endpoint judge errored (%s); falling back", e)

    ollama_note = "Ollama" if PAPER_CURATOR_USE_OLLAMA else "bi-encoder ranking"
    if PAPER_CURATOR_USE_REMOTE:
        try:
            from .remote_dispatch import judge_remotely
            remote = judge_remotely(papers, members)
            if remote is not None:
                return [r for r in remote]
            logger.info("remote judge unavailable; falling back to %s",
                        ollama_note)
        except Exception as e:
            logger.warning("remote judge errored (%s); falling back to %s",
                           e, ollama_note)

    # Ollama is opt-in. When disabled, return all-None so the caller ranks by
    # bi-encoder similarity rather than spinning up the local Ollama judge.
    if not PAPER_CURATOR_USE_OLLAMA:
        logger.info("Ollama disabled; LLM judging skipped "
                    "(bi-encoder ranking only)")
        return [None] * len(papers)

    try:
        import ollama  # lazy import
    except ImportError:
        logger.error("ollama python client not installed; skipping LLM step")
        return [None] * len(papers)

    # A per-request timeout is essential: without it a wedged Ollama (e.g. a
    # large model paged onto CPU) blocks each call forever, and because the
    # scheduler runs tasks synchronously that hangs the entire bot.
    client = ollama.Client(host=PAPER_CURATOR_OLLAMA_HOST,
                           timeout=PAPER_CURATOR_OLLAMA_TIMEOUT)
    triples = _member_triples(papers, members)
    if not triples:
        return [None] * len(papers)

    primary = PAPER_CURATOR_OLLAMA_MODEL
    fallback = PAPER_CURATOR_OLLAMA_FALLBACK

    def _ollama_judge(paper: Dict, theme: str,
                      exclusions: Sequence[str] = ()) -> Dict:
        """Primary model, then fallback model. A raise propagates to _run_fanout,
        which counts it toward the consecutive-failure abort threshold."""
        try:
            return _judge_one(client, primary, paper, theme, exclusions)
        except Exception as e:
            logger.debug("ollama primary failed (%s): %s", primary, e)
        return _judge_one(client, fallback, paper, theme, exclusions)

    rows = _run_fanout(triples, _ollama_judge, max_workers=2,
                       max_failures=PAPER_CURATOR_OLLAMA_MAX_FAILURES, label="ollama")
    if rows is None:
        return [None] * len(papers)

    return _aggregate(papers, rows, PAPER_CURATOR_TAG_SCORE_THRESHOLD)
