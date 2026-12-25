"""Link inbox: slot picking, rule routing, snippet/format."""
import os
import sys
from datetime import date, datetime

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from link_inbox import compose, route  # noqa: E402
from link_inbox.schedule import floor_hour, is_holiday, next_free_slot  # noqa: E402

HOURS, DAYS = range(9, 18), [0, 1, 2, 3, 4]


def slot(now, occupied=()):
    occ = {int(o.timestamp()) for o in occupied}
    return next_free_slot(now, occ, hours=HOURS, weekdays=DAYS, min_lead=120)


# 2026-12-14 is a Monday.
def test_next_hour_midday():
    assert slot(datetime(2026, 12, 15, 13, 20)) == datetime(2026, 12, 15, 14, 0)


def test_friday_afternoon_rolls_to_monday():
    assert slot(datetime(2026, 12, 18, 16, 30)) == datetime(2026, 12, 18, 17, 0)
    assert slot(datetime(2026, 12, 18, 17, 5)) == datetime(2026, 12, 21, 9, 0)


def test_weekend_and_night():
    assert slot(datetime(2026, 12, 19, 11, 0)) == datetime(2026, 12, 21, 9, 0)
    assert slot(datetime(2026, 12, 15, 2, 0)) == datetime(2026, 12, 15, 9, 0)


def test_min_lead_skips_imminent_slot():
    assert slot(datetime(2026, 12, 15, 9, 59)) == datetime(2026, 12, 15, 11, 0)
    assert slot(datetime(2026, 12, 15, 9, 57)) == datetime(2026, 12, 15, 10, 0)


def test_occupied_slots_skipped():
    taken = [datetime(2026, 12, 15, 14, 0), datetime(2026, 12, 15, 15, 0)]
    assert slot(datetime(2026, 12, 15, 13, 20), taken) == datetime(2026, 12, 15, 16, 0)


def test_holidays_skipped():
    # Christmas 2026 is a Friday, so Thursday evening rolls to Monday.
    assert slot(datetime(2026, 12, 24, 17, 5)) == datetime(2026, 12, 28, 9, 0)
    assert slot(datetime(2026, 12, 25, 10, 0)) == datetime(2026, 12, 28, 9, 0)
    assert slot(datetime(2026, 11, 25, 17, 5)) == datetime(2026, 11, 27, 9, 0)


@pytest.mark.parametrize("day", [
    (2027, 1, 1), (2027, 1, 18), (2027, 5, 31), (2027, 6, 18), (2027, 7, 5),
    (2027, 9, 6), (2027, 11, 25), (2027, 12, 24), (2027, 12, 31),
])
def test_is_holiday(day):  # includes observed days for weekend holidays
    assert is_holiday(date(*day))


def test_ordinary_days_are_not_holidays():
    for day in [(2027, 1, 4), (2027, 5, 24), (2027, 11, 18), (2026, 12, 24), (2026, 12, 31)]:
        assert not is_holiday(date(*day))


def test_floor_hour():
    assert floor_hour(int(datetime(2026, 12, 15, 14, 37).timestamp())) == \
        int(datetime(2026, 12, 15, 14, 0).timestamp())


@pytest.mark.parametrize("url,dest", [
    ("https://arxiv.org/abs/2401.12345", route.PAPERS),
    ("https://arxiv.org/pdf/2401.12345v2", route.PAPERS),
    ("https://aclanthology.org/2024.acl-long.1.pdf", route.PAPERS),
    ("https://openreview.net/forum?id=abc", route.PAPERS),
    ("https://someone.substack.com/p/thoughts-on-llms", route.PAPERS),
    ("https://lilianweng.github.io/posts/2023-06-23-agent/", route.PAPERS),
    ("https://huggingface.co/blog/some-post", route.PAPERS),
    ("https://www.youtube.com/watch?v=xyz", route.OTHER),
    ("https://www.nytimes.com/2026/12/01/us/story.html", route.OTHER),
])
def test_rule_route(url, dest):
    info = {"url": url, "doi": None, "arxiv_id": None, "paper": False}
    info["doi"], info["arxiv_id"] = compose.classify(url)
    assert route.rule_route(info)[0] == dest


def test_rule_route_ambiguous_is_none():
    assert route.rule_route({"url": "https://example.com/neat-thing", "paper": False}) is None
    # huggingface.co itself (not /blog or /papers) is ambiguous
    assert route.rule_route({"url": "https://huggingface.co/meta-llama/x", "paper": False}) is None


def test_route_guess_when_llm_down(monkeypatch):
    monkeypatch.setattr(route, "llm_route", lambda info: None)
    assert route.route({"url": "https://example.com/x", "paper": False}) == \
        (route.OTHER, "LLM unavailable", "guess")


def test_trim_snippet():
    s = "First sentence here. " * 30
    out = compose.trim_snippet(s, 100)
    assert len(out) <= 100 and out.endswith(".")
    assert compose.trim_snippet("short", 100) == "short"
    long_word = "word " * 60
    assert compose.trim_snippet(long_word, 50).endswith("…")


def test_byline():
    assert compose.byline(["Emily M. Bender", "Timnit Gebru", "A", "B"], 2021, "FAccT") == \
        "Bender et al. (2021 · FAccT)"
    assert compose.byline(["Ada Lovelace", "Alan Turing"], 1950) == "Lovelace & Turing (1950)"
    assert compose.byline([], None, None) == ""


def test_user_comment_strips_urls():
    assert compose.user_comment("<https://x.com/a|x.com/a> this is great") == "this is great"
    assert compose.user_comment("https://a.b/c") == ""


def test_format_post_escapes_and_snippet():
    info = {"link": "https://e.com/p", "title": "A <b> | C & D", "byline": "",
            "description": "Snippet text."}
    txt = compose.format_post(info)
    assert txt.startswith("*<https://e.com/p|A &lt;b&gt; – C &amp; D>*")
    assert txt.endswith("> Snippet text.")
    with_comment = compose.format_post(info, "my take")
    assert with_comment.splitlines()[0] == "my take" and "Snippet" not in with_comment


def test_gather_paper_uses_resolution(monkeypatch):
    monkeypatch.setattr(compose, "scrape_html", lambda u: {
        "title": "[2401.12345] Paper", "og_title": "Paper", "description": "Abstract. More."})
    monkeypatch.setattr(compose, "resolve_url", lambda u: {
        "status": "resolved", "title": "A Real Paper Title", "authors": ["Jane Doe", "X Y", "Z"],
        "year": 2024, "venue": "ACL", "doi": None, "arxiv_id": "2401.12345"})
    info = compose.gather("https://arxiv.org/pdf/2401.12345v2")
    assert info["link"] == "https://arxiv.org/abs/2401.12345"
    assert info["title"] == "A Real Paper Title"
    assert info["byline"] == "Doe et al. (2024 · ACL)"
    assert info["paper"] is True


def test_gather_blog_strips_site_suffix(monkeypatch):
    monkeypatch.setattr(compose, "scrape_html", lambda u: {
        "title": "Why X | Cool Blog", "og_title": None, "site_name": "Cool Blog",
        "description": "d"})
    monkeypatch.setattr(compose, "resolve_url", lambda u: pytest.fail("should not resolve"))
    info = compose.gather("https://coolblog.example.com/why-x")
    assert info["title"] == "Why X" and info["paper"] is False
