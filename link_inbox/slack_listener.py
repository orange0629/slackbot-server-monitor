"""Slack glue for the link inbox.

The owner posts a link in LINK_INBOX_CHANNEL. With LINK_INBOX_PREVIEW_REPLY the
bot (bot token) replies in the thread with a preview, the destination and the
slot; otherwise it stays silent unless something fails. The reshare itself is
scheduled with the owner's user token. The buttons carry their state in their
`value` JSON, so nothing is stored locally.
"""
from __future__ import annotations

import json
import logging
import threading
from typing import Dict, List, Optional

from slack_sdk.errors import SlackApiError

from config import (
    ENABLE_LINK_INBOX, LINK_INBOX_CHANNEL, LINK_INBOX_OTHER_CHANNEL, LINK_INBOX_OWNER,
    LINK_INBOX_PAPERS_CHANNEL, LINK_INBOX_PREVIEW_REPLY,
)
try:
    from config_secret import SLACK_USER_TOKEN
except ImportError:  # older config_secret without the user token: inbox previews only
    SLACK_USER_TOKEN = None
from paper_monitor.resolver import extract_urls

from . import schedule
from .compose import format_post, gather, user_comment
from .route import OTHER, PAPERS, route

logger = logging.getLogger(__name__)

CHANNEL_FOR = {PAPERS: LINK_INBOX_PAPERS_CHANNEL, OTHER: LINK_INBOX_OTHER_CHANNEL}
_BUTTON_VALUE_MAX = 2000  # Slack's limit on a button's value


def _other(dest: str) -> str:
    return OTHER if dest == PAPERS else PAPERS


def _when(post_at: int) -> str:
    # Rendered in the viewer's own timezone by Slack.
    return f"<!date^{post_at}^{{date_short_pretty}} at {{time}}|{post_at}>"


def _value(state: Dict) -> str:
    v = json.dumps(state, separators=(",", ":"))
    if len(v) > _BUTTON_VALUE_MAX:  # very long post: re-read the text from Slack instead
        v = json.dumps({k: x for k, x in state.items() if k != "text"}, separators=(",", ":"))
    return v


def _blocks(header: str, text: str, state: Optional[Dict]) -> List[Dict]:
    blocks = [
        {"type": "section", "text": {"type": "mrkdwn", "text": header}},
        {"type": "section", "text": {"type": "mrkdwn", "text": text}},
    ]
    if state:
        v = _value(state)
        blocks.append({"type": "actions", "elements": [
            {"type": "button", "action_id": "link_inbox_switch", "value": v,
             "text": {"type": "plain_text",
                      "text": "Move to #random" if state["dest"] == PAPERS
                      else "Move to #interesting-papers"}},
            {"type": "button", "action_id": "link_inbox_post_now", "value": v,
             "text": {"type": "plain_text", "text": "Post now"}},
            {"type": "button", "action_id": "link_inbox_cancel", "value": v, "style": "danger",
             "text": {"type": "plain_text", "text": "Cancel"}},
        ]})
    return blocks


def _scheduled_header(dest: str, post_at: int, note: str = "") -> str:
    h = f":calendar: Scheduled in <#{CHANNEL_FOR[dest]}> for {_when(post_at)}"
    return h + (f"  _({note})_" if note else "")


def _process(url: str, comment: str, channel: str, thread_ts: str, client) -> None:
    info = gather(url)
    dest, reason, method = route(info)
    text = format_post(info, comment)
    note = {"rule": reason, "llm": f"LLM: {reason}",
            "guess": "guess, LLM unavailable"}[method]
    uc = schedule.user_client(SLACK_USER_TOKEN)
    if uc is None:
        client.chat_postMessage(
            channel=channel, thread_ts=thread_ts, text=text,
            blocks=_blocks(f":warning: Would go to <#{CHANNEL_FOR[dest]}> ({note}), but "
                           "SLACK_USER_TOKEN is not set, so nothing was scheduled.", text, None))
        return
    try:
        sid, post_at = schedule.schedule_in_next_slot(uc, CHANNEL_FOR[dest], text)
    except SlackApiError as e:
        err = e.response.get("error")
        logger.error("link_inbox: scheduling failed for %s: %s", url, err)
        client.chat_postMessage(channel=channel, thread_ts=thread_ts, text=text,
                                blocks=_blocks(f":x: Couldn't schedule in <#{CHANNEL_FOR[dest]}>: "
                                               f"`{err}`", text, None))
        return
    if not LINK_INBOX_PREVIEW_REPLY:
        return
    state = {"sid": sid, "dest": dest, "at": post_at, "text": text}
    client.chat_postMessage(channel=channel, thread_ts=thread_ts, text=text,
                            blocks=_blocks(_scheduled_header(dest, post_at, note), text, state),
                            unfurl_links=False, unfurl_media=False)


def handle_link_message(event: Dict, client) -> bool:
    """Message-event hook. Returns True if the message belonged to the inbox."""
    if not ENABLE_LINK_INBOX:
        return False
    if event.get("channel") != LINK_INBOX_CHANNEL:
        return False
    if event.get("subtype") or event.get("bot_id") or event.get("user") != LINK_INBOX_OWNER:
        return True
    ts = event.get("ts") or ""
    if event.get("thread_ts") and event["thread_ts"] != ts:
        return True  # thread replies (incl. chatting under a preview) are ignored
    text = event.get("text") or ""
    urls = extract_urls(text)
    if not urls:
        return True
    # A note typed next to a single link becomes the post's comment.
    comment = user_comment(text) if len(urls) == 1 else ""
    channel = event["channel"]

    def _bg():
        for u in urls:
            try:
                _process(u, comment, channel, ts, client)
            except Exception as e:
                logger.exception("link_inbox: failed on %s", u)
                try:
                    client.chat_postMessage(channel=channel, thread_ts=ts,
                                            text=f":x: link inbox failed on {u}: {e}")
                except Exception:
                    pass

    threading.Thread(target=_bg, daemon=True, name="link-inbox").start()
    return True


# --- Button handlers -------------------------------------------------------

def _authorized(body: Dict) -> bool:
    return (body.get("user") or {}).get("id") == LINK_INBOX_OWNER


def _state_text(uc, state: Dict) -> Optional[str]:
    if state.get("text"):
        return state["text"]
    r = uc.chat_scheduledMessages_list(channel=CHANNEL_FOR[state["dest"]], limit=100)
    for m in r.get("scheduled_messages", []):
        if m["id"] == state["sid"]:
            return m.get("text")
    return None


def _update(client, body: Dict, header: str, text: str, state: Optional[Dict]) -> None:
    client.chat_update(channel=body["channel"]["id"], ts=body["message"]["ts"],
                       text=text, blocks=_blocks(header, text, state))


def _cancel_or_explain(uc, client, body: Dict, state: Dict, text: str) -> bool:
    """Delete the scheduled message. False (and the preview updated) if it's gone."""
    try:
        schedule.cancel(uc, CHANNEL_FOR[state["dest"]], state["sid"])
        return True
    except SlackApiError as e:
        err = e.response.get("error")
        if err == "invalid_scheduled_message_id":
            _update(client, body, f":information_source: No longer scheduled in "
                    f"<#{CHANNEL_FOR[state['dest']]}> (already posted, or deleted in Slack).",
                    text, None)
            return False
        raise


def _handle(action_name: str, ack, body: Dict, action: Dict, client) -> None:
    ack()
    if not _authorized(body):
        return
    state = json.loads(action["value"])
    uc = schedule.user_client(SLACK_USER_TOKEN)
    if uc is None:
        return
    try:
        text = _state_text(uc, state) or ""
        if not _cancel_or_explain(uc, client, body, state, text):
            return
        if action_name == "cancel":
            _update(client, body, ":wastebasket: Cancelled.", text, None)
        elif action_name == "post_now":
            schedule.post_now(uc, CHANNEL_FOR[state["dest"]], text)
            _update(client, body, f":white_check_mark: Posted in <#{CHANNEL_FOR[state['dest']]}>.",
                    text, None)
        elif action_name == "switch":
            dest = _other(state["dest"])
            sid, post_at = schedule.schedule_in_next_slot(uc, CHANNEL_FOR[dest], text)
            new = {"sid": sid, "dest": dest, "at": post_at, "text": text}
            _update(client, body, _scheduled_header(dest, post_at, "moved"), text, new)
    except SlackApiError as e:
        logger.error("link_inbox: %s failed: %s", action_name, e.response.get("error"))
        msg = body["message"]
        client.chat_postMessage(channel=body["channel"]["id"], thread_ts=msg.get("thread_ts") or msg["ts"],
                                text=f":x: {action_name} failed: `{e.response.get('error')}`")


def on_switch(ack, body, action, client):
    _handle("switch", ack, body, action, client)


def on_post_now(ack, body, action, client):
    _handle("post_now", ack, body, action, client)


def on_cancel(ack, body, action, client):
    _handle("cancel", ack, body, action, client)
