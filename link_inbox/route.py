"""Decide where a link goes: "papers" (#interesting-papers) or "other" (#random).

Host rules settle most links. Ambiguous ones go to the pinned vLLM endpoint
on burger; if that is down, the link defaults to "other" and the preview says
it was a guess, so the owner can hit Switch.
"""
from __future__ import annotations

import logging
from typing import Dict, Iterable, Optional, Tuple
from urllib.parse import urlparse

from config import (
    LINK_INBOX_BLOG_HOSTS, LINK_INBOX_LLM_TIMEOUT, LINK_INBOX_OTHER_HOSTS,
    LINK_INBOX_PAPER_HOSTS,
)

logger = logging.getLogger(__name__)

PAPERS, OTHER = "papers", "other"

ROUTE_SYSTEM = (
    "You sort links that a computer-science professor (NLP, computational social "
    "science) reshares to their lab's Slack. Pick exactly one channel.\n"
    "- interesting-papers: research papers and preprints, technical or research "
    "blog posts, essays and explainers about AI/ML/NLP/social-science research, "
    "announcements of research datasets, models, or tools.\n"
    "- random: everything else, such as news, general tech or business news, "
    "products, humor, entertainment, videos, and social posts not about research.\n"
    "Reply as JSON with the channel and a reason of at most 12 words."
)
ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "channel": {"type": "string", "enum": ["interesting-papers", "random"]},
        "reason": {"type": "string"},
    },
    "required": ["channel", "reason"],
}


def _host_path(url: str) -> Tuple[str, str]:
    p = urlparse(url)
    host = (p.netloc or "").lower().split(":")[0].removeprefix("www.")
    return host, (p.path or "/").lower()


def host_matches(url: str, patterns: Iterable[str]) -> Optional[str]:
    """First pattern that matches. 'example.com' matches the host and its
    subdomains; 'example.com/blog' also requires the path prefix."""
    host, path = _host_path(url)
    for pat in patterns:
        pat = pat.lower()
        phost, _, ppath = pat.partition("/")
        if host == phost or host.endswith("." + phost):
            if not ppath or path.startswith("/" + ppath):
                return pat
    return None


def is_paper_url(url: str, *, doi=None, arxiv_id=None) -> bool:
    if doi or arxiv_id:
        return True
    _, path = _host_path(url)
    return path.endswith(".pdf") or host_matches(url, LINK_INBOX_PAPER_HOSTS) is not None


def rule_route(info: Dict) -> Optional[Tuple[str, str]]:
    url = info["url"]
    if info.get("paper") or is_paper_url(url, doi=info.get("doi"), arxiv_id=info.get("arxiv_id")):
        return PAPERS, "paper"
    m = host_matches(url, LINK_INBOX_BLOG_HOSTS)
    if m:
        return PAPERS, f"blog host {m}"
    m = host_matches(url, LINK_INBOX_OTHER_HOSTS)
    if m:
        return OTHER, f"host {m}"
    return None


def llm_route(info: Dict) -> Optional[Tuple[str, str]]:
    """Ask the pinned vLLM endpoint. None if unavailable or the reply is unusable."""
    from paper_curator.llm import _loads_lenient, _pick_endpoint
    picked = _pick_endpoint()
    if not picked:
        return None
    base, model = picked
    desc = (info.get("description") or "")[:600]
    user = (f"URL: {info['url']}\nSite: {info.get('site') or info.get('host')}\n"
            f"Title: {info.get('title')}\nDescription: {desc or '(none)'}")
    import requests
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": ROUTE_SYSTEM},
                     {"role": "user", "content": user}],
        "temperature": 0.0,
        "max_tokens": 80,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "route", "schema": ROUTE_SCHEMA}},
    }
    try:
        r = requests.post(base.rstrip("/") + "/v1/chat/completions", json=payload,
                          timeout=LINK_INBOX_LLM_TIMEOUT)
        r.raise_for_status()
        data = _loads_lenient((r.json()["choices"][0]["message"]["content"] or "").strip())
    except Exception as e:
        logger.warning("link_inbox: LLM routing failed for %s: %s", info["url"], e)
        return None
    ch = data.get("channel")
    if ch not in ("interesting-papers", "random"):
        return None
    return (PAPERS if ch == "interesting-papers" else OTHER), str(data.get("reason", ""))[:120]


def route(info: Dict) -> Tuple[str, str, str]:
    """(destination, reason, method) with method in {"rule", "llm", "guess"}."""
    r = rule_route(info)
    if r:
        return r[0], r[1], "rule"
    r = llm_route(info)
    if r:
        return r[0], r[1], "llm"
    return OTHER, "LLM unavailable", "guess"
