"""Top-of-hour slot picking plus the Slack calls, made with the owner's user
token so reshares appear as the owner.

No local state: occupied slots are read back from chat.scheduledMessages.list,
so cancels or edits made in Slack's own "Scheduled messages" view are respected.
"""
from __future__ import annotations

import logging
import threading
from datetime import date, datetime, timedelta
from typing import Iterable, Optional, Set

from slack_sdk import WebClient

from config import (
    LINK_INBOX_MIN_LEAD_SECONDS, LINK_INBOX_POST_HOURS, LINK_INBOX_POST_WEEKDAYS,
    LINK_INBOX_SKIP_HOLIDAYS, LINK_INBOX_UNFURL,
)

logger = logging.getLogger(__name__)

# Serialises "pick a slot, then schedule it" so two links handled at once
# can't both claim the same hour.
SLOT_LOCK = threading.Lock()


def floor_hour(epoch: int) -> int:
    dt = datetime.fromtimestamp(epoch).replace(minute=0, second=0, microsecond=0)
    return int(dt.timestamp())


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_monday_of_may(year: int) -> date:
    last = date(year, 5, 31)
    return last - timedelta(days=last.weekday())


# name -> date in a given year. LINK_INBOX_SKIP_HOLIDAYS picks from these.
HOLIDAYS = {
    "new_year": lambda y: date(y, 1, 1),
    "mlk_day": lambda y: _nth_weekday(y, 1, 0, 3),
    "presidents_day": lambda y: _nth_weekday(y, 2, 0, 3),
    "memorial_day": _last_monday_of_may,
    "juneteenth": lambda y: date(y, 6, 19),
    "independence_day": lambda y: date(y, 7, 4),
    "labor_day": lambda y: _nth_weekday(y, 9, 0, 1),
    "columbus_day": lambda y: _nth_weekday(y, 10, 0, 2),
    "veterans_day": lambda y: date(y, 11, 11),
    "thanksgiving": lambda y: _nth_weekday(y, 11, 3, 4),
    "christmas": lambda y: date(y, 12, 25),
}


def is_holiday(day: date, names: Iterable[str] = LINK_INBOX_SKIP_HOLIDAYS) -> bool:
    """True on a listed holiday or its observed weekday (Sat -> Fri, Sun -> Mon)."""
    for name in names:
        # Next year too: a Saturday Jan 1 is observed on Dec 31 of this year.
        for year in (day.year, day.year + 1):
            actual = HOLIDAYS[name](year)
            shift = {5: -1, 6: 1}.get(actual.weekday(), 0)
            if day in (actual, actual + timedelta(days=shift)):
                return True
    return False


def next_free_slot(now: datetime, occupied: Set[int],
                   hours: Iterable[int] = LINK_INBOX_POST_HOURS,
                   weekdays: Iterable[int] = LINK_INBOX_POST_WEEKDAYS,
                   min_lead: int = LINK_INBOX_MIN_LEAD_SECONDS) -> datetime:
    """Earliest top-of-hour (naive local time) within the allowed hours/weekdays
    that is not a holiday, is at least `min_lead` seconds away and is not in
    `occupied` (epochs floored to the hour)."""
    hours, weekdays = set(hours), set(weekdays)
    slot = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    earliest = now + timedelta(seconds=min_lead)
    for _ in range(24 * 7 * 16):  # 16 weeks is plenty; Slack caps at 120 days
        if (slot >= earliest and slot.hour in hours and slot.weekday() in weekdays
                and int(slot.timestamp()) not in occupied
                and not is_holiday(slot.date())):
            return slot
        slot += timedelta(hours=1)
    raise RuntimeError("no free slot in the next 16 weeks")


def user_client(token: Optional[str]) -> Optional[WebClient]:
    return WebClient(token=token) if token else None


def occupied_slots(client: WebClient, channel: str) -> Set[int]:
    taken: Set[int] = set()
    cursor = None
    while True:
        r = client.chat_scheduledMessages_list(channel=channel, limit=100, cursor=cursor)
        for m in r.get("scheduled_messages", []):
            taken.add(floor_hour(int(m["post_at"])))
        cursor = (r.get("response_metadata") or {}).get("next_cursor")
        if not cursor:
            return taken


def schedule_in_next_slot(client: WebClient, channel: str, text: str) -> tuple:
    """Schedule `text` in `channel`'s next free slot. Returns (scheduled_message_id, post_at)."""
    with SLOT_LOCK:
        slot = next_free_slot(datetime.now(), occupied_slots(client, channel))
        post_at = int(slot.timestamp())
        r = client.chat_scheduleMessage(channel=channel, text=text, post_at=post_at,
                                        unfurl_links=LINK_INBOX_UNFURL,
                                        unfurl_media=LINK_INBOX_UNFURL)
    logger.info("link_inbox: scheduled %s in %s at %s", r["scheduled_message_id"],
                channel, slot.isoformat())
    return r["scheduled_message_id"], post_at


def cancel(client: WebClient, channel: str, scheduled_message_id: str) -> None:
    client.chat_deleteScheduledMessage(channel=channel,
                                       scheduled_message_id=scheduled_message_id)


def post_now(client: WebClient, channel: str, text: str) -> str:
    r = client.chat_postMessage(channel=channel, text=text,
                                unfurl_links=LINK_INBOX_UNFURL,
                                unfurl_media=LINK_INBOX_UNFURL)
    return r["ts"]
