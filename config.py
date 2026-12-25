# config.py

# Slack settings
SLACK_CHANNEL = "#tech-support"  # or channel ID like "C12345678"

# Log and cache paths
USAGE_LOG_FILE = "usage_log.jsonl"
MONITOR_LOG_FILE = "monitor.log"
SCHEDULER_STATE_FILE = "scheduler_state.json" # For periodic monitoring
BOT_STATE_FILE = "bot_state.json" # Shared bot state between processes

# Exclude these usernames from monitoring
EXCLUDED_USERS = ["root", "sysadmin", "lucyli", "jurgens"]

# Admin users
ADMIN_USERS = ["jurgens", "leczhang", "elealin", "leczhang0629"]

# Home usage monitoring
ENABLE_HOME_MONITORING = True
SCAN_METHOD = "DU" # Scanning method: "NCDU" or "DU" or "FIND"
HOME_DIR = "/home"
NCDU_CACHE_PATH = "ncdu_cache.json"
USER_THRESHOLD_GB = 80 # Alert thresholds in GB
PARTITION_USAGE_THRESHOLD = 90  # in %
ENABLE_LEADERBOARD = True  # Enable or disable the leaderboard feature

# GPU usage monitoring
ENABLE_GPU_MONITORING = True
GPU_VRAM_THRESHOLD_PERCENT = 50
GPU_UTILIZATION_THRESHOLD_PERCENT = 8
AVAILABLE_SERVERS = ["sushi", "lackerli", "burger", "taco", "bagel"]

# Stuck-GPU detection: GPUs that nvidia-smi reports as ERR! / "Unknown Error" /
# "GPU requires reset" (seen on taco and sushi). Alerts GPU_ERR_ALERT_USERS by DM
# when a GPU goes bad, re-pings every GPU_ERR_REMINDER_HOURS while it stays bad,
# and says when it recovers.
ENABLE_GPU_ERR_MONITORING = True
GPU_ERR_SERVERS = AVAILABLE_SERVERS
GPU_ERR_ALERT_USERS = ["jurgens"]
GPU_ERR_REMINDER_HOURS = 12
# DRAIN the Slurm node (running jobs keep going, nothing new is scheduled there)
# when one of its GPUs errors, and RESUME it once every GPU is healthy again, but
# only if the bot was the one that drained it. The bot never runs scontrol
# update itself: it calls the root-owned wrapper admin/gpu-node-drain (node
# allowlist, fixed drain reason) through a one-line sudoers rule on
# SLURM_SERVER. Install steps are in the script's header. Until it's installed,
# `sudo -n` fails right away and the alert includes the command to run by hand.
GPU_ERR_AUTO_DRAIN = True
GPU_ERR_DRAIN_CMD = "sudo -n -u slurm /usr/local/sbin/gpu-node-drain"

# === SLURM Trigger & Event Queue ===
ENABLE_SLURM_MONITORING = True
SLURM_SERVER = "curry"
SLURM_SUPPORTED_SERVERS = ["sushi", "lackerli", "taco"]  # Servers managed by SLURM (for GPU-SLURM alignment check)
SLURM_USAGE_LOG_FILE = "slurm_usage_log.jsonl"

# === GIF reply ===
ENABLE_GIF_REPLY = True  # master kill switch
GIF_REPLY_BACKEND = "siglip_ft"  # "siglip" | "pepe" | "siglip_ft" (PEPE-v2 fine-tuned dual encoder)
GIF_REPLY_CHANNELS = []  # mention-only allowlist (channel IDs); merged with runtime overrides in bot_state.json
GIF_REPLY_ALWAYS_REPLY_CHANNELS = ["general", "interesting-papers", "gif-testing"]  # channel names; bot replies to every top-level user message AND on @mention
GIF_REPLY_RATE_LIMIT_PER_USER_HOUR = 5
GIF_REPLY_RATE_LIMIT_PER_CHANNEL_HOUR = 20
GIF_REPLY_RECENT_HISTORY = 50  # avoid repeating the last N gifs per channel
GIF_REPLY_SAMPLE_TOP_K = 10  # softmax-sample from the top-K safe candidates (1 = deterministic argmax)
GIF_REPLY_SAMPLE_TEMPERATURE = 0.05  # cosine scores are small; low temp keeps the sample close to top results
# Minimum cosine score for the chosen gif. Below this the reply is suppressed
# (and logged with action="suppressed") rather than posting an off-topic gif.
# Tuned from gif_reply_log.jsonl: good matches land ~0.40-0.50, junk < 0.20.
GIF_REPLY_MIN_SCORE = 0.20
GIF_REPLY_INDEX_DIR = "/shared/0/projects/gif-reply-slack-bot/index_pepe_v2"
# Auxiliary indexes searched alongside the primary at retrieval time. Each is
# its own {backend}_embeddings.npy + index_metadata.jsonl. Built incrementally
# by the slow Giphy discoverer (gif_reply.training.giphy_discover) so the
# primary 147k matrix is never rewritten.
GIF_REPLY_AUX_INDEX_DIRS = [
    "/shared/0/projects/gif-reply-slack-bot/index_pepe_v2_aux",
]
GIF_REPLY_DATA_DIR = "/shared/0/projects/gif-reply-slack-bot"  # parent for cached gifs, downloads, hf cache
GIF_REPLY_SIGLIP_MODEL = "google/siglip-base-patch16-224"
GIF_REPLY_PEPE_CHECKPOINT = "/shared/2/projects/gif-reply/data/release/PEPE-model-checkpoint.pth"
GIF_REPLY_FT_CHECKPOINT = "/shared/0/projects/gif-reply-slack-bot/models/pepe_v2/best.pt"
GIF_REPLY_GIPHY_REFRESH_HOURS = 24
# Append-only audit log: one JSON row per gif reply (and per suppressed reply),
# pairing the trigger text with the chosen gif + retrieval score. Drives later
# relevance audits / threshold tuning.
GIF_REPLY_LOG_FILE = "gif_reply_log.jsonl"

# === Paper monitor ===
ENABLE_PAPER_MONITOR = True
PAPERS_CHANNEL = "interesting-papers"  # channel name (no '#') or channel ID
PAPERS_LOG_FILE = "papers_log.jsonl"  # append-only; one row per unique paper
PAPERS_BACKFILL_CUTOFF = "2024-01-01"  # backfill stops at this date (UTC, inclusive)
PAPERS_HTTP_TIMEOUT = 15  # seconds, for OpenAlex / Semantic Scholar / page fetches
PAPERS_PDF_MAX_BYTES = 25 * 1024 * 1024  # skip PDFs larger than 25 MB

# === Link inbox (drop a URL in a private channel -> formatted, hour-slotted reshare) ===
# The owner posts a link in LINK_INBOX_CHANNEL; the bot fetches title + snippet,
# routes it to papers/other, and schedules it AS THE OWNER (SLACK_USER_TOKEN in
# .env, user scope chat:write) at the next free top-of-hour slot in that channel.
ENABLE_LINK_INBOX = True
LINK_INBOX_CHANNEL = "C0CSBG7CTM5"          # #link-inbox (private)
LINK_INBOX_OWNER = "U02DKND9KQC"            # only this user's messages/clicks are acted on
LINK_INBOX_PAPERS_CHANNEL = "CD9N5JD4Z"     # #interesting-papers
LINK_INBOX_OTHER_CHANNEL = "CE3TSE97F"      # #random
LINK_INBOX_POST_HOURS = range(9, 18)        # top-of-hour slots 9:00 ... 17:00, server-local time
LINK_INBOX_POST_WEEKDAYS = [0, 1, 2, 3, 4]  # Mon–Fri (datetime.weekday())
# No posts on these US holidays or their observed weekday (names: HOLIDAYS in
# link_inbox/schedule.py, which also has presidents_day, columbus_day, veterans_day).
LINK_INBOX_SKIP_HOLIDAYS = [
    "new_year", "mlk_day", "memorial_day", "juneteenth", "independence_day",
    "labor_day", "thanksgiving", "christmas",
]
LINK_INBOX_MIN_LEAD_SECONDS = 120           # a slot closer than this to now is skipped
LINK_INBOX_UNFURL = False                   # the post carries its own title + snippet
# Reply in the inbox thread with the draft + Move/Post now/Cancel buttons after
# scheduling. Off: scheduled posts are visible in Slack's Scheduled messages
# view. Failures still get a thread reply either way.
LINK_INBOX_PREVIEW_REPLY = False
LINK_INBOX_SNIPPET_CHARS = 220
LINK_INBOX_LLM_TIMEOUT = 30                 # seconds for the routing fallback on burger
# Hosts whose links always go to the papers channel (suffix match on the hostname).
LINK_INBOX_PAPER_HOSTS = [
    "arxiv.org", "aclanthology.org", "openreview.net", "biorxiv.org", "medrxiv.org",
    "osf.io", "psyarxiv.com", "ssrn.com", "papers.ssrn.com", "dl.acm.org", "doi.org",
    "semanticscholar.org", "proceedings.neurips.cc", "proceedings.mlr.press",
    "jmlr.org", "aaai.org", "ojs.aaai.org", "ieeexplore.ieee.org", "nature.com",
    "science.org", "pnas.org", "journals.plos.org", "sciencedirect.com",
    "springer.com", "link.springer.com", "tandfonline.com", "sagepub.com",
    "wiley.com", "onlinelibrary.wiley.com", "researchgate.net", "pubmed.ncbi.nlm.nih.gov",
    "ncbi.nlm.nih.gov", "huggingface.co/papers", "paperswithcode.com",
]
# Blog-ish hosts that count as "interesting-papers" material.
LINK_INBOX_BLOG_HOSTS = [
    "substack.com", "medium.com", "github.io", "distill.pub", "huggingface.co/blog",
    "lesswrong.com", "alignmentforum.org", "thegradient.pub", "lilianweng.github.io",
    "transformer-circuits.pub", "bair.berkeley.edu", "ai.stanford.edu", "blog.ml.cmu.edu",
    "research.google", "ai.meta.com/blog", "anthropic.com/research", "anthropic.com/news",
    "openai.com/index", "openai.com/research", "deepmind.google", "magazine.sebastianraschka.com",
    "simonwillison.net", "jalammar.github.io", "colah.github.io", "gwern.net",
]
# Hosts that are clearly not papers/blogs; skip the LLM and send to "other".
LINK_INBOX_OTHER_HOSTS = [
    "youtube.com", "youtu.be", "tiktok.com", "instagram.com", "reddit.com",
    "nytimes.com", "washingtonpost.com", "theguardian.com", "cnn.com", "bbc.com",
    "bbc.co.uk", "espn.com", "imdb.com", "spotify.com", "amazon.com", "xkcd.com",
]

# === Paper curator (daily agentic digest) ===
ENABLE_PAPER_CURATOR = True
PAPER_CURATOR_CHANNEL = "interesting-papers"     # name (no '#') or channel ID
PAPER_CURATOR_POST_TIME = "09:00"                # local server time
PAPER_CURATOR_WEEKDAYS = [0, 1, 2, 3, 4]         # Mon–Fri (datetime.weekday())
PAPER_CURATOR_TOP_K_TO_LLM = 30                  # global top-k by max-sim across members
PAPER_CURATOR_TOP_K_PER_MEMBER = 5               # plus this many per-member best matches
PAPER_CURATOR_MAX_MAIN_POST = 10
PAPER_CURATOR_MAX_TAGS_PER_MEMBER = 2
# Per-(member, theme) score threshold. The judge asks "would someone whose
# focus is THEME care about this paper?" for each interest line. A member is
# only @-tagged if at least one of their themes scores >= this on a 0-10 scale.
# Higher = stricter (fewer tags, more silence on weak fits).
#
# The right value is MODEL-SPECIFIC — it is a point on whatever scale the served
# model actually uses, not an absolute. gemma-4-12B-qat's scale runs one integer
# BELOW gemma-4-E2B's: its ceiling is 9 (it never emitted a 10 in 6,000 judgments,
# and even the lab's own papers cap at 9 on the calibration gold set), so its 9
# is what the E2B called 10 — vanishingly rare — and its 8 is a strong match.
#
# Measured on TODAY's real candidate pool (147 papers x every member theme = the
# production fan-out, so these rates ARE what the scheduled run sees):
#
#            prompts>=t   tagged   digest   gold: pos kept   easy negs in
#     thr 9    2/5733        2        2         11/20            0/15
#     thr 8   29/5733       25       10         14/20            0/15
#     thr 7   ...           48       10          -                -
#
# So 9 near-empties the digest on this model (that IS the 2-pick day observed on
# 2026-07-22) and 8 is the correct gate: a full 10-paper post, the lab's own
# papers recovered 14/20, and every easy negative still rejected. Surveys are
# held out separately by PAPER_CURATOR_SURVEY_SCORE_CAP, not by the gate.
#
# CAUTION on measuring this: score the FULL theme fan-out per paper. The archived
# runs/ per_member records keep only each member's BEST theme, so sampling them
# overstates the tag rate ~10x and will fool you into setting the gate too high
# (it briefly set this to 9). llm._log_score_health warns when too few prompts
# clear the gate. Re-run paper_curator.calibrate before changing this or the model.
PAPER_CURATOR_TAG_SCORE_THRESHOLD = 8

# Prestige-venue boost. Keyed by paper["source"] (the sources.yml feed id).
# Papers from these venues are (1) force-included past the bi-encoder gate so
# the LLM always judges them, and (2) given this many points added to every
# per-member judge score (0-10 scale, capped at 10) before the tag threshold
# and final sort are applied — so they surface higher and tag more readily.
# Tier 1 (flagship) gets a bigger bump than the tier-2 sister journals.
PAPER_CURATOR_VENUE_PRESTIGE = {
    "science": 2,
    "nature": 2,
    "pnas": 2,
    "science-advances": 1,
    "nature-human-behaviour": 1,
    "pnas-nexus": 1,
}

# Hard cap on how many prestige-venue papers may take MAIN-post slots; the rest
# fall to the overflow thread. This — not the boost size — is what actually
# controls their share. Because the judge's scale is coarse, most keepers tie at
# the threshold, so the tiebreak decides the whole main post: with prestige in
# the tiebreak they took 9 of 10 slots (while being only 17% of the papers that
# passed the gate), and dropping the boost from 3/2 to 1/1 changed that by
# exactly zero. Measured 2026-07-13 on a 78-paper gate-passing set; cap 3 yields
# roughly 3 prestige / 6 arXiv / 1 other. Set high to disable.
PAPER_CURATOR_MAX_PRESTIGE_IN_MAIN = 3

# A prestige boost may only rescue a paper whose UNBOOSTED score already reaches
# this floor. Without it the boost manufactures a tag out of nothing: Nature's
# feed carries news and editorials, and on 2026-07-07 "Save Hubble: the race to
# preserve the space telescope kicks off" drew per-member scores of
# [7,3,2,2,1,1,1,0] — the judge correctly saw that nobody in an NLP/CSS lab wants
# a space-telescope funding editorial — and the +2 Nature boost lifted that 7 to a
# 9, tagged it, and led the digest with it. With the floor at threshold-1, the
# boost can still rescue a Science/Nature paper the judge nearly tagged (8 -> 9),
# which is what it was added for, but cannot resurrect one the judge rejected.
PAPER_CURATOR_PRESTIGE_RESCUE_FLOOR = PAPER_CURATOR_TAG_SCORE_THRESHOLD - 1

# Hard cap on how many MAIN-post slots any single journal may take; the rest fall
# to the overflow thread. A journal publishes an issue all at once, so on the day
# it lands it can flood the digest: one Journal of Sociolinguistics issue took 5
# of the 10 slots on both 2026-07-06 and 2026-07-07. Preprint servers below are
# exempt — they publish continuously, so a run of arXiv papers reflects the
# field rather than one editor's batch. Set to None to disable.
PAPER_CURATOR_MAX_PER_VENUE_IN_MAIN = 3
PAPER_CURATOR_CONTINUOUS_SOURCES = {"arxiv", "osf", "biorxiv", "medrxiv"}

# Literature reviews are capped at this score. The judge prompt already says to
# cap them, but a 4B model does not reliably obey: gemma scored "A Survey on LLM
# Watermarking: Theory and Deployment" a 10 and put it second in the digest. The
# pattern matches 16 of 3194 archived pool papers, all of them genuine reviews /
# meta-analyses. It deliberately does NOT match "Overview of <shared task>" (an
# NLP lab wants those) and does not fire on empirical work that merely uses
# survey methodology — "survey" must appear as the paper's own genre label.
# Set to None to disable and trust the prompt alone.
PAPER_CURATOR_SURVEY_SCORE_CAP = 4

# Broad multidisciplinary journals whose RSS carries no real abstract (just
# boilerplate), so the bi-encoder ranks them on title alone. To avoid sending
# off-discipline papers from these venues to the LLM judge, drop any whose max
# title similarity across lab members falls below PAPER_CURATOR_TITLE_SIM_FLOOR.
# This overrides the prestige force-pass for these sources only. Set the floor
# to 0 to disable. Calibrated 2026-06-23 against 103 previously-posted papers
# from these venues: their title sims ran 0.45 (min) / 0.53 (p5) / 0.62 (p25);
# 0.55 retains ~94% of that posted distribution while trimming the long tail.
PAPER_CURATOR_TITLE_FLOOR_SOURCES = {
    "science", "nature", "pnas",
    "science-advances", "nature-human-behaviour", "pnas-nexus",
}
PAPER_CURATOR_TITLE_SIM_FLOOR = 0.55

PAPER_CURATOR_BIENCODER = "BAAI/bge-small-en-v1.5"
# Ollama is disabled: when the vLLM endpoint and the SSH remote judge are both
# unavailable, skip Ollama entirely and let the caller fall back to bi-encoder
# ranking. Flip to True to re-enable the local Ollama judge.
PAPER_CURATOR_USE_OLLAMA = False
PAPER_CURATOR_OLLAMA_HOST = "http://localhost:11434"
PAPER_CURATOR_OLLAMA_MODEL = "qwen3.6:35b-a3b"   # confirm via paper_curator.bench
PAPER_CURATOR_OLLAMA_FALLBACK = "gemma4:26b"
PAPER_CURATOR_OLLAMA_TIMEOUT = 120               # per-request seconds; bounds a wedged Ollama
PAPER_CURATOR_OLLAMA_MAX_FAILURES = 12           # abort the Ollama fallback after this many
                                                 # *consecutive* judge failures (host down/wedged)
                                                 # and fall back to bi-encoder ranking instead of
                                                 # grinding through every paper forever
PAPER_CURATOR_PROFILE_REFRESH_DAYS = 7
PAPER_CURATOR_LAB_URL = "https://blablablab.si.umich.edu/"
PAPER_CURATOR_DRY_RUN = False                    # if True, scheduled runs print blocks instead of posting
PAPER_CURATOR_QUIET_DAY_NOTE = False             # if False, no message on empty days

# Persistent vLLM HTTP endpoints (OpenAI-compatible, e.g. `vllm serve` on burger).
# This is the preferred judge backend: no GPU wait, no per-run model load, just
# HTTP. (endpoint, model) pairs are tried IN ORDER; the first one that is live AND
# serves exactly the named model wins. Probed each run via GET /v1/models. Set to
# [] to disable the probe and fall through to the SSH path.
#
# The model is PINNED on purpose. With auto-detect the judge adopts whatever
# happens to be on that port, and on 2026-07-10 that became a general-purpose
# gemma server started for unrelated work. Under the old band-style rubric its
# score ceiling was 8 — below the tag threshold of 9 — so it could not tag
# anything and the digest came out empty for three days, silently.
#
# Only list models whose score scale has been calibrated against
# PAPER_CURATOR_TAG_SCORE_THRESHOLD:
#     python -m paper_curator.calibrate --endpoint <url> --model <id>
# An unlisted model is REFUSED — bi-encoder ranking still posts a sane digest,
# whereas an uncalibrated judge silently posts an empty one.
#
# Models are validated by replaying historical (paper, member) pairs from runs/
# — the judgments behind the digests the lab actually accepted (Jun 5 - Jul 8,
# produced by Qwen3.5-4B). Measured on 6,000 pairs with the anchored + base-rate
# prompt (ranking quality is what these compare — see the tag-rate CAUTION on
# PAPER_CURATOR_TAG_SCORE_THRESHOLD before reading any absolute rate off runs/):
#
#                    AUC vs unrelated   AUC vs adjacent   ceiling   survey rule
#   gemma-4-E2B           0.997             0.89            10       ignores it
#   gemma-4-12B-qat       0.999             0.951            9       obeys it
#
# The 12B quant is the better judge on the axis that matters: telling an ADJACENT
# paper from a real match (0.951 vs 0.89). Anyone can reject an unrelated paper.
# It also obeys the rubric the 4B ignored — it caps surveys at 4 unprompted — and
# returned clean JSON on 6,000/6,000 calls.
#
# Its ceiling is 9 (never a 10 in 6,000 judgments), so its whole scale sits one
# integer below the E2B's and the tag threshold moves with it: 8, not 9. See
# PAPER_CURATOR_TAG_SCORE_THRESHOLD.
PAPER_CURATOR_VLLM_ENDPOINTS = [
    ("http://burger.si.umich.edu:8001", "google/gemma-4-12B-it-qat-w4a16-ct"),
]
PAPER_CURATOR_VLLM_ENDPOINT_PROBE_TIMEOUT = 5 # seconds for the liveness probe
PAPER_CURATOR_VLLM_ENDPOINT_TIMEOUT = 120     # per-request seconds
PAPER_CURATOR_VLLM_ENDPOINT_CONCURRENCY = 16  # parallel requests to the server

# Remote vLLM judge (offload LLM step to a GPU box over SSH).
# When PAPER_CURATOR_USE_REMOTE is True, paper_curator dispatches the relevance
# judgment to PAPER_CURATOR_REMOTE_HOST instead of using local Ollama. Falls back
# to Ollama on any remote failure (no free GPU, ssh down, vllm crash, etc.).
PAPER_CURATOR_USE_REMOTE = True
PAPER_CURATOR_REMOTE_HOST = "burger.si.umich.edu"
PAPER_CURATOR_REMOTE_PYTHON = "/opt/anaconda/bin/python"  # interpreter on the remote that has vllm installed
PAPER_CURATOR_REMOTE_MODEL = "google/gemma-4-E2B-it"  # HF id; vLLM downloads + caches on first run
PAPER_CURATOR_REMOTE_MIN_GPU_FREE_GB = 16        # require this much free VRAM on the chosen GPU
PAPER_CURATOR_REMOTE_MAX_GPU_UTIL = 10           # require utilization <= this percent
PAPER_CURATOR_REMOTE_TIMEOUT = 1800              # seconds for the full remote run; must
                                                 # exceed model-load + generation wall time,
                                                 # which scales with the candidate count
                                                 # (a large backlog day is ~15 min)
# If no GPU meets the thresholds at dispatch time, poll instead of giving up.
PAPER_CURATOR_REMOTE_GPU_WAIT_TIMEOUT = 3 * 60 * 60  # max seconds to wait for a free GPU
PAPER_CURATOR_REMOTE_GPU_POLL_INTERVAL = 120         # seconds between polls while waiting
# Cap papers per remote vLLM invocation. Backlog/recovery days can balloon the
# candidate set (a missed week => hundreds of papers, ~10k judge prompts);
# splitting into batches keeps each remote call well under REMOTE_TIMEOUT and
# lets a failed batch be skipped without losing the rest.
PAPER_CURATOR_REMOTE_BATCH_SIZE = 120
# If the SSH client times out mid-run, the remote keeps going (it holds a flock
# and writes to the shared FS). Poll this many extra seconds for its output
# before giving up on the batch.
PAPER_CURATOR_REMOTE_SALVAGE_GRACE = 600

# Shared root for paper_curator runtime artifacts (logs, embeddings cache,
# scraped profiles, per-run inputs/outputs). Visible from both this host and
# burger.
PAPER_CURATOR_DATA_DIR = "/shared/6/projects/food-bot"

# Shared HuggingFace model cache. Lives on a separate volume optimized for
# large model weights so vLLM downloads on burger and sentence-transformers
# downloads here both land in one place.
PAPER_CURATOR_HF_HOME = "/shared/4/models"
