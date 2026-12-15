"""Fetch a link's title/snippet and format the reshare text.

    python -m link_inbox <url> [<url> ...]   # dry run: route + text + slot, no Slack
"""
from __future__ import annotations

import logging
import re
from typing import Dict, Optional
from urllib.parse import urlparse

from config import LINK_INBOX_SNIPPET_CHARS, PAPERS_HTTP_TIMEOUT
from paper_monitor.resolver import classify, resolve_url, scrape_html

from .route import is_paper_url

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")
_SLACK_LINK_RE = re.compile(r"<(https?://[^|>]+)(?:\|[^>]*)?>")
_BARE_URL_RE = re.compile(r"https?://[^\s<>|\]]+")


def _clean(s: Optional[str]) -> str:
    return _WS_RE.sub(" ", s or "").strip()


def trim_snippet(text: Optional[str], limit: int = LINK_INBOX_SNIPPET_CHARS) -> str:
    """Trim to `limit` chars, preferring a sentence end, then a word boundary."""
    text = _clean(text)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    # Last sentence end that keeps at least 40% of the budget.
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s)", cut)]
    ends = [e for e in ends if e >= limit * 0.4]
    if ends:
        return cut[:ends[-1]].strip()
    sp = cut.rfind(" ")
    return (cut[:sp] if sp > limit * 0.5 else cut).rstrip(" ,;:-") + "…"


def _slack_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _link_label(s: str) -> str:
    # `|` and `>` end a Slack <url|label> early.
    return _slack_escape(s).replace("|", "–")


def _strip_site_suffix(title: str, site: Optional[str]) -> str:
    """'How X works | Some Blog' -> 'How X works' when the suffix is the site name."""
    if not site:
        return title
    for sep in (" | ", " - ", " — ", " · "):
        if title.endswith(sep + site):
            return title[: -len(sep + site)].strip()
    return title


def byline(authors, year=None, venue=None) -> str:
    authors = [a for a in (authors or []) if a]
    who = ""
    if authors:
        last = authors[0].split()[-1]
        who = last if len(authors) == 1 else (
            f"{last} & {authors[1].split()[-1]}" if len(authors) == 2 else f"{last} et al.")
    venue = _clean(venue)
    if venue and venue.islower():
        venue = venue.title()
    if len(venue) > 40:  # OpenAlex's long-form venue names read badly in a byline
        venue = ""
    when = " · ".join(str(x) for x in (year, venue) if x)
    if who and when:
        return f"{who} ({when})"
    return who or when


def user_comment(message_text: str) -> str:
    """Whatever the owner typed around the link(s), with the URLs removed."""
    t = _SLACK_LINK_RE.sub(" ", message_text or "")
    t = _BARE_URL_RE.sub(" ", t)
    return _clean(t)


# Hosts whose pages are useless without JS but which offer oEmbed.
_OEMBED = {
    "youtube.com": "https://www.youtube.com/oembed",
    "youtu.be": "https://www.youtube.com/oembed",
    "vimeo.com": "https://vimeo.com/api/oembed.json",
}


def _oembed(url: str, host: str) -> Dict:
    for h, endpoint in _OEMBED.items():
        if host == h or host.endswith("." + h):
            try:
                import requests
                r = requests.get(endpoint, params={"url": url, "format": "json"},
                                 timeout=PAPERS_HTTP_TIMEOUT)
                if r.ok:
                    return r.json() or {}
            except Exception as e:
                logger.info("link_inbox: oembed failed for %s: %s", url, e)
            return {}
    return {}


def _strip_title_prefix(title: str, host: str) -> str:
    # "GitHub - owner/repo: description" -> "owner/repo: description"
    if host == "github.com" and title.startswith("GitHub - "):
        return title[len("GitHub - "):]
    return title


def _redundant(snippet: str, title: str) -> bool:
    a, b = snippet.lower(), title.lower()
    return not a or a in b or b in a or a[:40] in b


def gather(url: str) -> Dict:
    """Fetch metadata for `url`. Never raises on network errors."""
    doi, arxiv_id = classify(url)
    link = url
    # Link arXiv PDFs to the abstract page, and scrape that for the abstract.
    if arxiv_id:
        link = f"https://arxiv.org/abs/{arxiv_id}"
    scraped = scrape_html(link) or {}
    info = {
        "url": url,
        "link": link,
        "host": (urlparse(url).netloc or "").lower().removeprefix("www."),
        "doi": doi or None,
        "arxiv_id": arxiv_id or None,
        "title": None,
        "description": scraped.get("description"),
        "site": scraped.get("site_name"),
        "byline": "",
        "paper": False,
    }
    title = scraped.get("og_title") or scraped.get("title")
    if is_paper_url(url, doi=doi, arxiv_id=arxiv_id):
        try:
            res = resolve_url(url)
        except Exception as e:  # resolver is best-effort; keep the scrape
            logger.warning("link_inbox: resolve_url failed for %s: %s", url, e)
            res = {}
        if res.get("status") in ("resolved", "partial") and res.get("title"):
            info["paper"] = True
            title = res["title"]
            info["byline"] = byline(res.get("authors"), res.get("year"), res.get("venue"))
            info["doi"] = info["doi"] or res.get("doi")
            info["arxiv_id"] = info["arxiv_id"] or res.get("arxiv_id")
            # PDFs have no page to describe; prefer the canonical landing page.
            if link.lower().endswith(".pdf") and res.get("canonical_url"):
                info["link"] = res["canonical_url"]
    oe = _oembed(url, info["host"])
    if oe.get("title"):
        title = oe["title"]
        info["byline"] = info["byline"] or _clean(oe.get("author_name"))
        info["description"] = None  # the scraped one is the site's boilerplate
    # A paper page's description is often just its citation; drop it then.
    if info["paper"] and info["description"] and info["byline"]:
        surname = info["byline"].split()[0]
        if surname in info["description"]:
            info["description"] = None
    title = _strip_title_prefix(_strip_site_suffix(_clean(title), info["site"]), info["host"])
    if not title:
        p = urlparse(url)
        title = (info["host"] + p.path).rstrip("/")
    info["title"] = title
    return info


def format_post(info: Dict, comment: str = "") -> str:
    """Slack mrkdwn for the reshare. The owner's comment, when present, replaces
    the auto snippet."""
    lines = []
    if comment:
        lines.append(comment)
    lines.append(f"*<{info['link']}|{_link_label(info['title'])}>*")
    if info.get("byline"):
        lines.append(f"_{_slack_escape(info['byline'])}_")
    if not comment:
        snip = trim_snippet(info.get("description"))
        if snip and not _redundant(snip, info["title"]):
            lines.append("> " + _slack_escape(snip))
    return "\n".join(lines)

