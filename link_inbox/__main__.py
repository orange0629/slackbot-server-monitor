"""Dry run: python -m link_inbox <url> [<url> ...]  (no Slack calls)."""
import logging
import sys
from datetime import datetime

from .compose import format_post, gather
from .route import route
from .schedule import next_free_slot

logging.basicConfig(level=logging.WARNING)
for u in sys.argv[1:]:
    inf = gather(u)
    dest, why, how = route(inf)
    print(f"=== {u}\n-> {dest}  [{how}: {why}]")
    print(f"   slot if queue empty: {next_free_slot(datetime.now(), set()):%a %Y-%m-%d %H:%M}")
    print(format_post(inf))
    print()
