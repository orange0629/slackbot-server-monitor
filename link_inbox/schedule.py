"""Top-of-hour slot picking plus the Slack calls, made with the owner's user
token so reshares appear as the owner.

No local state: occupied slots are read back from chat.scheduledMessages.list,
so cancels or edits made in Slack's own "Scheduled messages" view are respected.
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta
from typing import Iterable, Optional, Set

from slack_sdk import WebClient

from config import (
    LINK_INBOX_MIN_LEAD_SECONDS, LINK_INBOX_POST_HOURS, LINK_INBOX_POST_WEEKDAYS,
    LINK_INBOX_UNFURL,
)

logger = logging.getLogger(__name__)

# Serialises "pick a slot, then schedule it" so two links handled at once
# can't both claim the same hour.
SLOT_LOCK = threading.Lock()


def floor_hour(epoch: int) -> int:
    dt = datetime.fromtimestamp(epoch).replace(minute=0, second=0, microsecond=0)
    return int(dt.timestamp())


def next_free_slot(now: datetime, occupied: Set[int],
                   hours: Iterable[int] = LINK_INBOX_POST_HOURS,
                   weekdays: Iterable[int] = LINK_INBOX_POST_WEEKDAYS,
                   min_lead: int = LINK_INBOX_MIN_LEAD_SECONDS) -> datetime:
    """Earliest top-of-hour (naive local time) within the allowed hours/weekdays
    that is at least `min_lead` seconds away and not in `occupied` (epochs
    floored to the hour)."""
    hours, weekdays = set(hours), set(weekdays)
    slot = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    earliest = now + timedelta(seconds=min_lead)
    for _ in range(24 * 7 * 16):  # 16 weeks is plenty; Slack caps at 120 days
        if (slot >= earliest and slot.hour in hours and slot.weekday() in weekdays
                and int(slot.timestamp()) not in occupied):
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
