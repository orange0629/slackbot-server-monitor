"""Link inbox: drop a URL in a private channel, get a formatted, hour-slotted
reshare in #interesting-papers or #random, scheduled as the owner."""
from .slack_listener import handle_link_message, on_cancel, on_post_now, on_switch  # noqa: F401
