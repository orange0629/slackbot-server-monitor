import os
import subprocess
import json
import logging
from logging.handlers import RotatingFileHandler
import pwd
from tqdm import tqdm
from multiprocessing import Process
import time
from collections import defaultdict, deque
from filelock import FileLock
from datetime import datetime, timedelta
from slack_sdk.errors import SlackApiError
from slack_bolt import App
from slack_bolt.adapter.socket_mode.websocket_client import SocketModeHandler
from typing import Dict, List, Optional, Union, Any, Set, Tuple, Callable, Iterable
from config import (
    SLACK_CHANNEL, SCAN_METHOD, HOME_DIR, NCDU_CACHE_PATH,
    USER_THRESHOLD_GB, PARTITION_USAGE_THRESHOLD, AVAILABLE_SERVERS,
    EXCLUDED_USERS, ADMIN_USERS, USAGE_LOG_FILE, MONITOR_LOG_FILE, ENABLE_HOME_MONITORING, ENABLE_LEADERBOARD,
    ENABLE_GPU_MONITORING, GPU_UTILIZATION_THRESHOLD_PERCENT, GPU_VRAM_THRESHOLD_PERCENT, SCHEDULER_STATE_FILE,
    ENABLE_SLURM_MONITORING, SLURM_SERVER, SLURM_SUPPORTED_SERVERS, SLURM_USAGE_LOG_FILE, BOT_STATE_FILE,
    ENABLE_GIF_REPLY, GIF_REPLY_BACKEND, GIF_REPLY_CHANNELS, GIF_REPLY_ALWAYS_REPLY_CHANNELS,
    GIF_REPLY_RATE_LIMIT_PER_USER_HOUR,
    GIF_REPLY_RATE_LIMIT_PER_CHANNEL_HOUR, GIF_REPLY_RECENT_HISTORY,
    GIF_REPLY_SAMPLE_TOP_K, GIF_REPLY_SAMPLE_TEMPERATURE, GIF_REPLY_MIN_SCORE, GIF_REPLY_INDEX_DIR,
    GIF_REPLY_AUX_INDEX_DIRS,
    GIF_REPLY_DATA_DIR, GIF_REPLY_SIGLIP_MODEL, GIF_REPLY_PEPE_CHECKPOINT,
    GIF_REPLY_FT_CHECKPOINT, GIF_REPLY_GIPHY_REFRESH_HOURS, GIF_REPLY_LOG_FILE,
    ENABLE_PAPER_MONITOR,
    ENABLE_PAPER_CURATOR, PAPER_CURATOR_POST_TIME, PAPER_CURATOR_DRY_RUN,
    PAPER_CURATOR_WEEKDAYS,
    ENABLE_GPU_ERR_MONITORING, GPU_ERR_SERVERS, GPU_ERR_ALERT_USERS, GPU_ERR_REMINDER_HOURS,
    GPU_ERR_AUTO_DRAIN, GPU_ERR_DRAIN_CMD,
)
from paper_monitor import handle_paper_message
import link_inbox
from link_inbox import handle_link_message
try:
    from config_secret import GIPHY_API_KEY  # type: ignore
except ImportError:
    GIPHY_API_KEY = None
from config_secret import SLACK_TOKEN, SLACK_APP_TOKEN, require_slack_tokens
require_slack_tokens()
import disk_scan
import re
import shlex
import threading
import traceback
import concurrent.futures

# Logging setup
MAX_MONITOR_LOG_BYTES = 5 * 1024 * 1024  # 5 MB
MONITOR_LOG_BACKUP_COUNT = 5

class MultiProcessRotatingFileHandler(RotatingFileHandler):
    """RotatingFileHandler that several processes can share safely.

    The handler is created before the parent forks the `slack_bot` and
    `scheduler` workers (and the scheduler forks isolated task children), so
    every process holds its own fd for the same file. With the stock handler
    each one rotates on its own: the first to hit maxBytes renames the file and
    the others keep appending to the renamed (and later deleted) copy. In Dec
    2026 that left the scheduler and the parent writing to stale `.nfs*` files
    for days while monitor.log held only the Slack process's output.

    Fix: before each write, reopen if the path no longer points at our fd's
    inode (someone else rotated), and serialize rollover with a FileLock,
    re-checking the size once the lock is held so only one process rotates.
    """

    def __init__(self, filename, *args, **kwargs):
        super().__init__(filename, *args, **kwargs)
        self._rotate_lock = FileLock(self.baseFilename + ".lock", timeout=10)

    def _reopen_if_moved(self) -> None:
        if self.stream is None:
            return
        try:
            on_disk = os.stat(self.baseFilename)
            ours = os.fstat(self.stream.fileno())
            moved = (on_disk.st_dev, on_disk.st_ino) != (ours.st_dev, ours.st_ino)
        except FileNotFoundError:
            moved = True
        except OSError:
            return
        if moved:
            try:
                self.stream.close()
            finally:
                self.stream = self._open()

    def shouldRollover(self, record) -> bool:
        self._reopen_if_moved()
        return super().shouldRollover(record)

    def doRollover(self) -> None:
        try:
            with self._rotate_lock:
                self._reopen_if_moved()
                if self.stream is not None:
                    self.stream.seek(0, 2)
                    if self.stream.tell() < self.maxBytes:
                        return  # another process rotated while we waited
                super().doRollover()
        except Exception:
            # Never let rotation trouble (lock timeout, NFS hiccup) drop the
            # record; the next write will try again.
            if self.stream is None:
                self.stream = self._open()


file_handler = MultiProcessRotatingFileHandler(
    MONITOR_LOG_FILE,
    maxBytes=MAX_MONITOR_LOG_BYTES,
    backupCount=MONITOR_LOG_BACKUP_COUNT,
    encoding="utf-8"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        file_handler,
        logging.StreamHandler()
    ]
)

# Silence chatty third-party HTTP loggers (httpx logs every HEAD/GET at INFO,
# and HuggingFace's hub probes a dozen optional files on every model load).
for _noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

app = App(token=SLACK_TOKEN)

def send_slack_alert(message: str, recipient: str, notify_admin: bool = True) -> None:
    try:
        app.client.chat_postMessage(channel=recipient, text=message)
        for admin in ADMIN_USERS:
            if "@" in recipient and notify_admin:
                app.client.chat_postMessage(channel=f"@{admin}", text=f"Sent alert to {recipient}: {message}")
        # app.client.chat_postMessage(channel="@leczhang", text=f"Sent alert to {recipient}: {message}")
        logging.info(f"Sent alert to {recipient}: {message}")
    except SlackApiError as e:
        logging.error(f"Slack API error when sending {message} to {recipient}: {e.response['error']}")

def append_usage_log(log_entry: Dict[str, Any]) -> None:
    with open(USAGE_LOG_FILE, "a") as f:
        f.write(json.dumps(log_entry) + "\n")
    logging.info("Logged usage snapshot.")


def append_gif_reply_log(log_entry: Dict[str, Any]) -> None:
    """Append one JSON row pairing a trigger message with the chosen gif.

    Written for both posted replies (action="posted") and ones we declined
    (action="suppressed", with the reason). Append is guarded by a filelock so
    concurrent Slack handler threads don't interleave partial lines.
    """
    try:
        with FileLock(GIF_REPLY_LOG_FILE + ".lock"):
            with open(GIF_REPLY_LOG_FILE, "a") as f:
                f.write(json.dumps(log_entry) + "\n")
    except Exception as e:
        logging.warning(f"gif_reply audit log write failed: {e}")


def read_recent_log_lines(file_path: str, max_lines: int = 50) -> str:
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            recent_lines = deque(f, maxlen=max_lines)
    except FileNotFoundError:
        logging.warning(f"Log file not found at {file_path}")
        return ""
    except Exception as e:
        logging.error(f"Failed to read recent log lines from {file_path}: {e}")
        return ""

    joined = "".join(recent_lines).strip()
    if not joined:
        return ""

    max_chars = 3500  # keep messages within Slack limits
    if len(joined) > max_chars:
        return joined[-max_chars:]
    return joined


# Persistent SSH master connections: established once at startup so each
# subsequent run_remote_command reuses the existing socket and never
# triggers another password prompt.
SSH_CONTROL_DIR = os.path.expanduser("~/.ssh/cm-slackbot")
SSH_CONTROL_PATH = os.path.join(SSH_CONTROL_DIR, "%r@%h:%p")
SSH_CONTROL_PERSIST = "12h"


def _ssh_base_opts() -> List[str]:
    return [
        "-o", "StrictHostKeyChecking=no",
        "-o", "ControlMaster=auto",
        "-o", f"ControlPath={SSH_CONTROL_PATH}",
        "-o", f"ControlPersist={SSH_CONTROL_PERSIST}",
        "-o", "BatchMode=yes",  # never prompt from inside the running bot
    ]


def run_remote_command(cmd: str, server: str = "localhost", timeout: int = 10) -> Optional[str]:
    try:
        if server in ["localhost", None]:
            return subprocess.check_output(cmd, shell=True, text=True, timeout=timeout).strip()
        else:
            ssh_cmd = ["ssh", *_ssh_base_opts(), server, cmd]
            return subprocess.check_output(ssh_cmd, text=True, timeout=timeout).strip()
    except subprocess.CalledProcessError as e:
        logging.error(f"Failed to run command on {server}: {e}")
        return None
    except subprocess.TimeoutExpired:
        logging.error(f"Command {cmd} on {server} timed out after {timeout} seconds")
        return None


def warm_up_ssh_connections(servers: Iterable[str]) -> None:
    """Open a persistent SSH master to each server one at a time.

    Runs before the bot/scheduler processes start so password prompts are
    not interleaved with logging output. Once a master is up, every later
    ssh call (with the same ControlPath) reuses it without prompting.
    """
    os.makedirs(SSH_CONTROL_DIR, mode=0o700, exist_ok=True)

    # Silence the console logger during interactive auth so prompts stay clean.
    root = logging.getLogger()
    stream_handlers = [h for h in root.handlers if isinstance(h, logging.StreamHandler)
                       and not isinstance(h, RotatingFileHandler)]
    for h in stream_handlers:
        root.removeHandler(h)

    try:
        seen: Set[str] = set()
        ordered = [s for s in servers if s and s not in ("localhost",)]
        for server in ordered:
            if server in seen:
                continue
            seen.add(server)
            while True:
                print(f"\n=== Connecting to {server} (opening persistent SSH master) ===", flush=True)
                # Interactive: inherit stdin/stdout/stderr so the password prompt is visible.
                interactive_opts = [
                    "-o", "StrictHostKeyChecking=no",
                    "-o", "ControlMaster=auto",
                    "-o", f"ControlPath={SSH_CONTROL_PATH}",
                    "-o", f"ControlPersist={SSH_CONTROL_PERSIST}",
                ]
                rc = subprocess.call(["ssh", *interactive_opts, server, "true"])
                if rc == 0:
                    print(f"=== {server}: connected ===", flush=True)
                    break
                ans = input(f"SSH to {server} failed (exit {rc}). Retry? [Y/n]: ").strip().lower()
                if ans in ("n", "no"):
                    print(f"Skipping {server}; live commands to it will fail until restart.", flush=True)
                    break
    finally:
        for h in stream_handlers:
            root.addHandler(h)


def get_username_from_pid(pid: int, server: str = "localhost") -> str:
    try:
        result = run_remote_command(f"ps -o user= -p {pid}", server)
        return result if result is not None else "unknown"
    except:
        return "unknown"


def get_all_usernames(server: str = "localhost") -> dict:
    try:
        output = run_remote_command("ps -e -o pid=,user=", server)
    except subprocess.CalledProcessError:
        logging.error(f"Failed to get process list from {server}")
        return {}

    if not output:
        return {}

    pid_user_map = {}
    for line in output.strip().splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            pid, user = parts
            pid_user_map[int(pid)] = user
    return pid_user_map


def get_gpu_snapshot(server: str = "localhost") -> Dict[str, Dict[str, Any]]:
    # Step 1: Get per-GPU summary info
    gpu_info_raw = run_remote_command(
        "nvidia-smi --query-gpu=index,uuid,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits",
        server
    )
    if not gpu_info_raw:
        return {}
    gpu_info_lines = gpu_info_raw.splitlines()

    gpu_map = {}  # uuid -> info
    for line in gpu_info_lines:
        try:
            gpu_index, uuid, mem_total, mem_used, util = line.split(",")
            gpu_map[uuid.strip()] = {
                "gpu_index": int(gpu_index.strip()),
                "mem_total": int(mem_total),
                "mem_used": int(mem_used),
                "util": int(util),
                "processes": []  # (username, pid, used_memory)
            }
        except ValueError:
            # An errored GPU reports "[Unknown Error]" etc.; skip it (gpu_err_check
            # reports it) instead of failing the whole server.
            logging.warning(f"Skipping unparseable nvidia-smi row on {server}: {line.strip()}")

    # Step 2: Query running GPU processes
    try:
        proc_raw = run_remote_command(
            "nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader,nounits",
            server
        )
        proc_lines = proc_raw.splitlines() if proc_raw else []
    except subprocess.CalledProcessError:
        logging.warning("No compute processes found, skipping GPU-level alerts.")
        return {}

    pid_user_map = get_all_usernames(server)

    for line in proc_lines:
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 3:
            continue
        pid, uuid, used_memory = fields
        pid, uuid, used_memory = int(pid), uuid.strip(), int(used_memory)

        username = pid_user_map.get(pid, "unknown")
        if not username or uuid not in gpu_map:
            continue
        gpu_map[uuid]["processes"].append((username, pid, used_memory))

    return gpu_map


def generate_usage_report(gpu_map: Dict[str, Dict[str, Any]]) -> str:
    lines = []
    user_summary = defaultdict(lambda: {"gpus": set(), "mem": 0})

    for uuid, info in gpu_map.items():
        gpu_index = info["gpu_index"]
        for username, pid, used_mem in info["processes"]:
            user_summary[username]["gpus"].add(gpu_index)
            user_summary[username]["mem"] += used_mem

    lines.append("=" * 40)
    lines.append("📊 Per-user Summary")
    lines.append("-" * 40)
    for user, d in sorted(user_summary.items()):
        lines.append(f"{user:>12}: {len(d['gpus'])} GPU(s), {d['mem']:>6} MiB")
    lines.append("")

    lines.append("=" * 40)
    lines.append("💻 GPU Details")
    lines.append("-" * 40)
    for uuid, info in gpu_map.items():
        lines.append(f"GPU {info['gpu_index']}: {info['mem_used']:>5}/{info['mem_total']} MiB  "
                     f"{info['util']:>3}% util")
        if not info["processes"]:
            lines.append("   (no active processes)")
        else:
            for username, pid, used_mem in info["processes"]:
                lines.append(f"   PID {pid:>6}  {username:<10} {used_mem:>5} MiB")

    return "\n".join(lines)


# --- Dispatch to scan method ---
def get_all_user_usages(scan_method: str = "DU") -> Dict[str, Any]:
    logging.info(f"Running disk usage scan using method: {scan_method}")
    if scan_method == "LOG":
        usage_log = disk_scan.read_last_jsonl_line(file_path=USAGE_LOG_FILE)
    elif scan_method == "NCDU":
        usage_log = disk_scan.scan_with_ncdu(home_dir=HOME_DIR, excluded_users=[], ncdu_cache_path=NCDU_CACHE_PATH)
        append_usage_log(usage_log)      
    elif scan_method == "DU":
        usage_log = disk_scan.scan_with_du(home_dir=HOME_DIR, excluded_users=[])
        append_usage_log(usage_log)
    elif scan_method == "FIND":
        usage_log = disk_scan.scan_with_find(home_dir=HOME_DIR, excluded_users=[])
        append_usage_log(usage_log)
    else:
        raise ValueError(f"Unknown scan method: {scan_method}")
    logging.info(f"Completed disk usage scan. Users found: {len(usage_log.get('usages', {}))}")
    return usage_log

# --- Check /home partition usage ---
def check_partition_usage(path: str) -> int:
    try:
        output = subprocess.check_output(["df", path], text=True).splitlines()
        if len(output) >= 2:
            usage_percent = int(output[1].split()[4].replace('%', ''))
            logging.info(f"Partition usage for {path}: {usage_percent}%")
            return usage_percent
    except Exception as e:
        logging.error(f"df error: {e}")
    return 0

def check_partition_usage_and_alert(skip_alert: bool = False) -> bool:
    home_usage_percent = check_partition_usage(HOME_DIR)
    if home_usage_percent >= PARTITION_USAGE_THRESHOLD:
        if not skip_alert:
            df_output = subprocess.check_output(["df", "-h", HOME_DIR], text=True)
            send_slack_alert(f":warning: `/home` partition usage is at {home_usage_percent}%, exceeding the threshold of {PARTITION_USAGE_THRESHOLD}%.\n```{df_output.strip()}```", SLACK_CHANNEL)
        return True
    else:
        logging.info(f"/home partition usage is OK: {home_usage_percent}%")
        return False
    

def check_home_usage_and_alert() -> None:
    logging.info("=== Disk usage monitoring started ===")
    usage_log = get_all_user_usages(scan_method=SCAN_METHOD)
    usage_dict = usage_log.get("usages", {})

    for username, usage in usage_dict.items():
        if usage > USER_THRESHOLD_GB and username not in EXCLUDED_USERS:
            send_slack_alert(f":warning: User `{username}` is using {usage:.2f} GB in `/home`, exceeding the threshold of {USER_THRESHOLD_GB} GB.", f"@{username}")
    logging.info("=== Disk usage monitoring completed ===\n")


# --- Check GPU usage ---
def check_gpu_usage_and_alert(local_only: bool = False, skip_alert: bool = False) -> str:
    """
    GPU underutilization check.
    - skip_alert=True: diagnostic mode — just returns message string, no state changes.
    - skip_alert=False (scheduled): two-strike alerting with per-user merging.
    """
    logging.info("=== GPU usage monitoring started ===")
    read_bot_state_from_file()
    concatenated_message = ""
    try:
        server_list = AVAILABLE_SERVERS if not local_only else ["localhost"]
        current_flags: Set[str] = set()
        user_alerts: Dict[str, List[str]] = defaultdict(list)

        for server in server_list:
            gpu_map = get_gpu_snapshot(server=server)
            for uuid, info in gpu_map.items():
                gpu_index = info["gpu_index"]
                util = info["util"]
                mem_total = info["mem_total"]
                mem_used = info["mem_used"]
                processes = info["processes"]

                if util < GPU_UTILIZATION_THRESHOLD_PERCENT and mem_used > mem_total * (GPU_VRAM_THRESHOLD_PERCENT / 100):
                    if not processes:
                        continue

                    top_user_proc = max(processes, key=lambda x: x[2])
                    username, pid, vram = top_user_proc

                    if skip_alert:
                        # Diagnostic mode: just collect messages, no state changes
                        concatenated_message += (
                            f":warning: GPU {gpu_index} on `{server}` is underutilized (utilization {util}%) "
                            f"but VRAM usage is {mem_used}/{mem_total} MiB. "
                            f"Top user: `{username}` (PID {pid}) using {vram} MiB.\n"
                        )
                    else:
                        # Skip users in GPU cooldown
                        if is_user_muted(username, "gpu_check"):
                            continue
                        # Two-strike logic
                        flag_key = f"{server}|{gpu_index}|{username}"
                        current_flags.add(flag_key)
                        detail = (
                            f"    •  GPU {gpu_index} on `{server}`: utilization {util}%, "
                            f"VRAM {mem_used}/{mem_total} MiB (PID {pid}, {vram} MiB)"
                        )
                        if flag_key in BOT_STATE["gpu_flags"]:
                            user_alerts[username].append(detail)
                        else:
                            BOT_STATE["gpu_flags"][flag_key] = datetime.now().isoformat()
                            logging.info(f"GPU Low Utilization flag (first strike): {flag_key}")

        if not skip_alert:
            # Clear flags for entries no longer underutilized
            stale_keys = [k for k in BOT_STATE["gpu_flags"] if k not in current_flags]
            for k in stale_keys:
                del BOT_STATE["gpu_flags"][k]

            # Send merged alerts per user, then set 12h cooldown
            for username, details in user_alerts.items():
                message = (
                    f":warning: Underutilized GPU alert for `{username}`. Please check if the job(s) are active:\n" + "\n".join(details)
                )
                send_slack_alert(message, recipient=f"@{username}")
                set_user_mute(username, "gpu_check", timedelta(hours=12))

    except Exception as e:
        logging.error(f"GPU check failed: {e}")

    # GPU-SLURM alignment check (also runs in diagnostic mode for info)
    try:
        alignment_msg = _check_gpu_slurm_alignment()
        if alignment_msg:
            concatenated_message += alignment_msg
    except Exception as e:
        logging.error(f"GPU-SLURM alignment check failed: {e}")

    persist_bot_state(["gpu_flags", "user_mutes"])
    logging.info("=== GPU usage monitoring completed ===\n")
    return concatenated_message



# --- Bot state (shared between processes via file persistence) ---
BOT_STATE: Dict[str, Any] = {
    "slurm_jobs": {},   # job_id(str) -> {"user": str, "name": str, "state": str, "last_seen": str, "opt_out": bool, "queued_time": str, "running_time": str|None}
    "gpu_flags": {},    # "server|gpu_idx|user" -> first_flag_iso (two-strike tracking)
    "gpu_errors": {},   # server -> {"gpus": {label: detail}, "first_seen", "last_alert": iso, "drained": bool}
    "user_mutes": {
        "slurm_notification": {},  # username -> expiry_iso (24h mute for slurm alerts)
        "gpu_check": {},           # username -> expiry_iso (12h cooldown after GPU alert)
        "slurm_gpu_mismatch": {},  # username -> expiry_iso (12h cooldown after mismatch alert)
        "gif_reply": {},           # username -> expiry_iso (user opted out of GIF replies)
    },
    "gif_reply": {
        "channel_overrides": {},   # channel_id -> bool (True=enabled, False=force-disabled, overrides static allowlist)
        "user_calls": {},          # username -> [iso_ts, ...] (rolling 1h window for rate limit)
        "channel_calls": {},       # channel_id -> [iso_ts, ...]
        "recent_per_channel": {},  # channel_id -> [gif_id, ...] (most recent first, capped at GIF_REPLY_RECENT_HISTORY)
        "replied_threads": [],     # ["channel_id:thread_root_ts", ...] most recent first, capped — ensures only one gif per thread
    },
    "arxiv_papers": {
        "seen": {},                # canonical_id -> first_posted_iso_date (for dedup)
        "last_run": None,          # iso timestamp of last successful curation post
    },
}


def _load_json_file(path: str) -> Optional[Dict[str, Any]]:
    """Load a JSON file. Return None if missing or corrupted."""
    try:
        with open(path, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except json.JSONDecodeError:
        # The file may be partially written due to a crash.
        logging.warning(f"Json file is corrupted (JSONDecodeError): {path}")
        return None
    except Exception as e:
        logging.warning(f"Failed to read json file {path}: {e}")
        return None

def _atomic_write_json(path: str, data: Dict[str, Any]) -> None:
    """Atomically write JSON by writing to a temp file then os.replace."""
    tmppath = f"{path}.tmp.{os.getpid()}"
    with open(tmppath, "w") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmppath, path)

def persist_bot_state(updated_keys: Iterable[str]) -> None:
    """
    Merge-write BOT_STATE into BOT_STATE_FILE safely across processes.

    Behavior:
      1. Acquire a file lock.
      2. Load the latest on-disk state.
      3. Only overwrite top-level keys listed in updated_keys.
      4. If those keys are unchanged compared to disk, do not write.
      5. Otherwise, atomically write the merged JSON.

    This prevents lost updates between processes, and avoids unnecessary writes.
    """
    keys = list(dict.fromkeys(updated_keys))  # stable de-dup
    try:
        with FileLock(BOT_STATE_FILE + ".lock"):
            disk = _load_json_file(BOT_STATE_FILE) or {}

            # Check whether any of the requested keys actually changed.
            changed = False
            for k in keys:
                disk_val = disk.get(k, {})
                mem_val = BOT_STATE.get(k, {})
                if disk_val != mem_val:
                    changed = True
                    break

            if not changed:
                return

            # Merge: only override the specified top-level keys.
            for k in keys:
                disk[k] = BOT_STATE.get(k, {})

            _atomic_write_json(BOT_STATE_FILE, disk)

    except Exception as e:
        logging.error(f"Failed to persist bot state: {e}")


def read_bot_state_from_file() -> None:
    try:
        with FileLock(BOT_STATE_FILE + ".lock"):
            with open(BOT_STATE_FILE, "r") as f:
                data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return
    except Exception as e:
        logging.warning(f"Could not read bot state: {e}")
        return
    BOT_STATE["slurm_jobs"] = data.get("slurm_jobs", {})
    BOT_STATE["gpu_flags"] = data.get("gpu_flags", {})
    BOT_STATE["gpu_errors"] = data.get("gpu_errors", {})
    for mute_type in BOT_STATE["user_mutes"]:
        BOT_STATE["user_mutes"][mute_type] = data.get("user_mutes", {}).get(mute_type, {})
    disk_gif = data.get("gif_reply", {}) or {}
    for k in ("channel_overrides", "user_calls", "channel_calls", "recent_per_channel"):
        BOT_STATE["gif_reply"][k] = disk_gif.get(k, {})
    BOT_STATE["gif_reply"]["replied_threads"] = disk_gif.get("replied_threads", []) or []
    disk_arx = data.get("arxiv_papers", {}) or {}
    BOT_STATE["arxiv_papers"]["seen"] = disk_arx.get("seen", {}) or {}
    BOT_STATE["arxiv_papers"]["last_run"] = disk_arx.get("last_run")


def is_user_muted(username: str, mute_type: str) -> bool:
    mutes = BOT_STATE["user_mutes"].get(mute_type, {})
    expiry = mutes.get(username)
    if not expiry:
        return False
    if datetime.now() < datetime.fromisoformat(expiry):
        return True
    # Expired, clean up
    del mutes[username]
    return False


def set_user_mute(username: str, mute_type: str, duration: timedelta) -> str:
    expiry = (datetime.now() + duration).isoformat()
    BOT_STATE["user_mutes"][mute_type][username] = expiry
    return expiry

# --- GIF reply ---
_GIF_REPLY_ENGINE = None
_GIF_REPLY_LOAD_FAILED = False


def _get_gif_reply_engine():
    """Lazy-load the GIF reply engine. Returns None if disabled or load failed."""
    global _GIF_REPLY_ENGINE, _GIF_REPLY_LOAD_FAILED
    if not ENABLE_GIF_REPLY or _GIF_REPLY_LOAD_FAILED:
        return None
    if _GIF_REPLY_ENGINE is not None:
        return _GIF_REPLY_ENGINE
    try:
        from gif_reply import GifReplyEngine
        from gif_reply.safety import SafetyFilter
        encoder_kwargs: Dict[str, Any] = {}
        if GIF_REPLY_BACKEND == "siglip":
            encoder_kwargs = {
                "model_name": GIF_REPLY_SIGLIP_MODEL,
                "cache_dir": os.path.join(GIF_REPLY_DATA_DIR, "hf_cache"),
            }
        elif GIF_REPLY_BACKEND == "pepe":
            encoder_kwargs = {"checkpoint_path": GIF_REPLY_PEPE_CHECKPOINT}
        elif GIF_REPLY_BACKEND == "siglip_ft":
            encoder_kwargs = {
                "checkpoint_path": GIF_REPLY_FT_CHECKPOINT,
                "model_name": GIF_REPLY_SIGLIP_MODEL,
            }
        safety = SafetyFilter(
            banned_words_path=os.path.join(GIF_REPLY_DATA_DIR, "offensive-words.txt"),
            banned_ids_path=os.path.join(GIF_REPLY_DATA_DIR, "banned-giphy-gifs.txt"),
        )
        engine = GifReplyEngine(
            index_dir=[GIF_REPLY_INDEX_DIR, *GIF_REPLY_AUX_INDEX_DIRS],
            backend=GIF_REPLY_BACKEND,
            encoder_kwargs=encoder_kwargs,
            safety=safety,
        )
        # Trigger encoder + index load now so the first request isn't a multi-second cold start.
        # Pre-warming the encoder also avoids a thread race in transformers 5.x's _LazyModule
        # (concurrent `from transformers import AutoModel` from two Slack handler threads can
        # raise `cannot import name 'AutoModel'`).
        engine._get_encoder()
        size = engine.index_size()
        if size == 0:
            logging.warning("GIF reply index is empty; replies will be suppressed")
        logging.info(f"GIF reply engine ready: backend={GIF_REPLY_BACKEND}, index_size={size}")
        _GIF_REPLY_ENGINE = engine
        return engine
    except Exception as e:
        logging.error(f"Failed to load GIF reply engine: {e}")
        _GIF_REPLY_LOAD_FAILED = True
        return None


_CHANNEL_NAME_CACHE: Dict[str, str] = {}
_BOT_USER_ID: Optional[str] = None


def _resolve_channel_name(client, channel_id: str) -> Optional[str]:
    if channel_id in _CHANNEL_NAME_CACHE:
        return _CHANNEL_NAME_CACHE[channel_id]
    try:
        info = client.conversations_info(channel=channel_id)
        name = info["channel"]["name"]
    except SlackApiError as e:
        logging.warning(f"conversations_info failed for {channel_id}: {e.response.get('error')}")
        return None
    _CHANNEL_NAME_CACHE[channel_id] = name
    return name


def _get_bot_user_id(client) -> Optional[str]:
    global _BOT_USER_ID
    if _BOT_USER_ID is not None:
        return _BOT_USER_ID
    try:
        _BOT_USER_ID = client.auth_test()["user_id"]
    except SlackApiError as e:
        logging.warning(f"auth_test failed: {e.response.get('error')}")
    return _BOT_USER_ID


def _gif_reply_channel_enabled(channel_id: str, channel_name: Optional[str] = None) -> bool:
    overrides = BOT_STATE["gif_reply"]["channel_overrides"]
    if channel_id in overrides:
        return bool(overrides[channel_id])
    if channel_id in GIF_REPLY_CHANNELS:
        return True
    if channel_name and channel_name in GIF_REPLY_ALWAYS_REPLY_CHANNELS:
        return True
    return False


def _gif_reply_check_rate(bucket: str, key: str, limit: int) -> bool:
    """Returns True if the call is allowed; mutates the bucket to record this call."""
    now = datetime.now()
    cutoff = now - timedelta(hours=1)
    store: Dict[str, List[str]] = BOT_STATE["gif_reply"][bucket]
    history = [t for t in store.get(key, []) if datetime.fromisoformat(t) > cutoff]
    if len(history) >= limit:
        store[key] = history
        return False
    history.append(now.isoformat())
    store[key] = history
    return True


_GIF_REPLY_THREAD_HISTORY = 500


def _gif_reply_thread_key(channel_id: str, thread_root_ts: str) -> str:
    return f"{channel_id}:{thread_root_ts}"


def _gif_reply_thread_already_replied(channel_id: str, thread_root_ts: str) -> bool:
    key = _gif_reply_thread_key(channel_id, thread_root_ts)
    return key in BOT_STATE["gif_reply"].get("replied_threads", [])


def _gif_reply_mark_thread(channel_id: str, thread_root_ts: str) -> None:
    replied = BOT_STATE["gif_reply"].setdefault("replied_threads", [])
    key = _gif_reply_thread_key(channel_id, thread_root_ts)
    if key in replied:
        replied.remove(key)
    replied.insert(0, key)
    del replied[_GIF_REPLY_THREAD_HISTORY:]


def _gif_reply_record_use(channel_id: str, gif_id: str) -> None:
    recent = BOT_STATE["gif_reply"]["recent_per_channel"].setdefault(channel_id, [])
    if gif_id in recent:
        recent.remove(gif_id)
    recent.insert(0, gif_id)
    del recent[GIF_REPLY_RECENT_HISTORY:]


def _gif_reply_clean_text(text: str) -> str:
    """Normalize Slack markup before encoding for gif retrieval.

    Drops user mentions, and unwraps Slack's `<...>` links: `<url|label>` and
    `<#C123|chan>` keep just the label, bare `<url>` is removed entirely. This
    keeps a paper post's *title* as signal while discarding the URL noise that
    otherwise dominates the embedding (e.g. `<https://arxiv.org/...|Title>`).
    """
    t = text or ""
    t = re.sub(r"<@[A-Z0-9]+>", "", t)                  # user mentions
    t = re.sub(r"<[#!][^>|]+\|([^>]+)>", r"\1", t)       # <#chan|label>, <!subteam|label>
    t = re.sub(r"<[^>|]+\|([^>]+)>", r"\1", t)           # <url|label> -> label
    t = re.sub(r"<https?://[^>]+>", "", t)               # bare <url> -> drop
    t = re.sub(r"https?://\S+", "", t)                   # any leftover raw url
    return re.sub(r"\s+", " ", t).strip()


# Back-compat alias; `_gif_reply_clean_text` supersedes the mention-only strip.
_gif_reply_strip_mention = _gif_reply_clean_text


def run_giphy_refresh_task() -> bool:
    if not ENABLE_GIF_REPLY:
        return False
    try:
        from gif_reply.giphy_refresh import run_giphy_refresh
        encoder_kwargs: Dict[str, Any] = {}
        if GIF_REPLY_BACKEND == "siglip":
            encoder_kwargs = {"model_name": GIF_REPLY_SIGLIP_MODEL,
                              "cache_dir": os.path.join(GIF_REPLY_DATA_DIR, "hf_cache")}
        elif GIF_REPLY_BACKEND == "pepe":
            encoder_kwargs = {"checkpoint_path": GIF_REPLY_PEPE_CHECKPOINT}
        elif GIF_REPLY_BACKEND == "siglip_ft":
            encoder_kwargs = {"checkpoint_path": GIF_REPLY_FT_CHECKPOINT,
                              "model_name": GIF_REPLY_SIGLIP_MODEL}
        return bool(run_giphy_refresh(GIPHY_API_KEY, GIF_REPLY_INDEX_DIR, GIF_REPLY_BACKEND,
                                      encoder_kwargs=encoder_kwargs))
    except Exception as e:
        logging.error(f"giphy_refresh failed: {e}")
        return False


def _do_gif_reply(channel_id: str, user_id: str, ts: str, text: str, client, thread_root_ts: Optional[str] = None) -> None:
    text = _gif_reply_clean_text(text)
    if not text:
        return

    if thread_root_ts is None:
        thread_root_ts = ts
    if _gif_reply_thread_already_replied(channel_id, thread_root_ts):
        logging.info(f"gif_reply: thread {channel_id}:{thread_root_ts} already replied to, skipping")
        return

    username = user_id
    try:
        info = client.users_info(user=user_id)
        username = info["user"]["name"]
    except SlackApiError as e:
        logging.warning(f"users_info failed for {user_id}: {e.response.get('error')}")

    if is_user_muted(username, "gif_reply"):
        return
    if not _gif_reply_check_rate("user_calls", username, GIF_REPLY_RATE_LIMIT_PER_USER_HOUR):
        logging.info(f"gif_reply: rate-limited user {username}")
        persist_bot_state(["gif_reply"])
        return
    if not _gif_reply_check_rate("channel_calls", channel_id, GIF_REPLY_RATE_LIMIT_PER_CHANNEL_HOUR):
        logging.info(f"gif_reply: rate-limited channel {channel_id}")
        persist_bot_state(["gif_reply"])
        return

    engine = _get_gif_reply_engine()
    if engine is None:
        return

    recent = BOT_STATE["gif_reply"]["recent_per_channel"].get(channel_id, [])
    try:
        suggestion = engine.suggest(
            text,
            exclude_ids=set(recent),
            sample_top_k=GIF_REPLY_SAMPLE_TOP_K,
            temperature=GIF_REPLY_SAMPLE_TEMPERATURE,
        )
    except Exception as e:
        logging.error(f"gif_reply suggest failed: {e}")
        return
    if suggestion is None or not suggestion.giphy_id:
        return

    if suggestion.score < GIF_REPLY_MIN_SCORE:
        logging.info(
            f"gif_reply: best candidate score {suggestion.score:.3f} < floor "
            f"{GIF_REPLY_MIN_SCORE}; suppressing reply for {text[:60]!r}"
        )
        append_gif_reply_log({
            "ts": datetime.now().isoformat(),
            "action": "suppressed",
            "reason": "low_score",
            "channel_id": channel_id,
            "thread_ts": thread_root_ts,
            "user": username,
            "text": text,
            "gif_id": suggestion.gif_id,
            "giphy_id": suggestion.giphy_id,
            "alt_text": suggestion.alt_text,
            "score": round(float(suggestion.score), 4),
            "backend": GIF_REPLY_BACKEND,
        })
        return

    image_url = f"https://media.giphy.com/media/{suggestion.giphy_id}/giphy.gif"
    blocks = [{
        "type": "image",
        "image_url": image_url,
        "alt_text": suggestion.alt_text or text[:200],
    }]
    try:
        client.chat_postMessage(channel=channel_id, thread_ts=thread_root_ts, blocks=blocks, text=suggestion.alt_text or "(gif)")
    except SlackApiError as e:
        logging.error(f"gif_reply post failed: {e.response.get('error')}")
        return

    _gif_reply_record_use(channel_id, suggestion.gif_id)
    _gif_reply_mark_thread(channel_id, thread_root_ts)
    persist_bot_state(["gif_reply"])

    append_gif_reply_log({
        "ts": datetime.now().isoformat(),
        "action": "posted",
        "channel_id": channel_id,
        "thread_ts": thread_root_ts,
        "user": username,
        "text": text,
        "gif_id": suggestion.gif_id,
        "giphy_id": suggestion.giphy_id,
        "alt_text": suggestion.alt_text,
        "score": round(float(suggestion.score), 4),
        "backend": GIF_REPLY_BACKEND,
    })


@app.event("app_mention")
def handle_app_mention(event, client, logger):
    logging.info(
        "mention event: channel=%s user=%s text=%r",
        event.get("channel"), event.get("user"),
        (event.get("text") or "")[:80],
    )
    if not ENABLE_GIF_REPLY:
        return
    channel_id = event.get("channel", "")
    user_id = event.get("user", "")
    ts = event.get("ts", "")
    text = event.get("text", "") or ""
    if not channel_id or not user_id or not text:
        return
    name = _resolve_channel_name(client, channel_id)
    if not _gif_reply_channel_enabled(channel_id, name):
        return
    thread_root_ts = event.get("thread_ts") or ts
    _do_gif_reply(channel_id, user_id, ts, text, client, thread_root_ts=thread_root_ts)


@app.event("message")
def handle_message(event, client, logger):
    """Dispatch a channel message to the paper monitor and GIF reply paths.

    Paper monitor cares about any non-bot message in PAPERS_CHANNEL (threads
    included). GIF reply skips bot messages, edits/joins, thread replies, and
    @mentions (those are handled by handle_app_mention).
    """
    # Debug breadcrumb: log every inbound message event so we can tell
    # whether events are even reaching the bot. Remove once the wiring is
    # confirmed stable.
    logging.info(
        "msg event: channel=%s type=%s user=%s subtype=%s bot_id=%s text=%r",
        event.get("channel"), event.get("channel_type"), event.get("user"),
        event.get("subtype"), event.get("bot_id"),
        (event.get("text") or "")[:80],
    )
    if event.get("subtype"):
        return
    if event.get("bot_id"):
        return

    try:
        if handle_link_message(event, client):
            return  # link-inbox channel: nothing else (GIFs, paper log) applies
    except Exception as e:
        logging.error(f"link_inbox handler failed: {e}")

    if ENABLE_PAPER_MONITOR:
        try:
            handle_paper_message(
                event, client,
                channel_name_resolver=_resolve_channel_name,
            )
        except Exception as e:
            logging.error(f"paper_monitor handler failed: {e}")

    if not ENABLE_GIF_REPLY:
        return
    thread_ts = event.get("thread_ts")
    ts = event.get("ts", "")
    if thread_ts and thread_ts != ts:
        return
    user_id = event.get("user", "")
    channel_id = event.get("channel", "")
    text = event.get("text", "") or ""
    if not user_id or not channel_id or not text:
        return
    bot_uid = _get_bot_user_id(client)
    if bot_uid and f"<@{bot_uid}>" in text:
        return
    name = _resolve_channel_name(client, channel_id)
    if not name or name not in GIF_REPLY_ALWAYS_REPLY_CHANNELS:
        return
    thread_root_ts = thread_ts or ts
    _do_gif_reply(channel_id, user_id, ts, text, client, thread_root_ts=thread_root_ts)


def _fmt_duration(start_iso: str, end: datetime = None) -> str:
    """Format elapsed time between an ISO timestamp and now (or end) as e.g. '2h 15m'."""
    if end is None:
        end = datetime.now()
    secs = (end - datetime.fromisoformat(start_iso)).total_seconds()
    h, m = int(secs // 3600), int((secs % 3600) // 60)
    return f"{h}h {m}m" if h else f"{m}m"


def parse_squeue(server: str = "localhost") -> Optional[List[Dict[str, str]]]:
    """
    Returns list of jobs with fields: id, user, state, name, node_list, num_gpus.
    Uses a stable, machine-parsable format: %i|%u|%T|%j|%N|%b
    Returns None if the command failed (timeout, SSH error, etc.).
    Returns [] if the command succeeded but there are no jobs.
    """
    cmd = r"export PATH=$PATH:/usr/local/slurm/bin; squeue -h -o '%i|%u|%T|%j|%N|%b'"
    out = run_remote_command(cmd, server)
    if out is None:
        return None
    jobs = []
    if not out:
        return jobs
    for line in out.splitlines():
        parts = [p.strip() for p in line.split("|", 5)]
        if len(parts) != 6:
            continue
        jid, usr, state, name, node_list, tres = parts
        # Parse GPU count from tres-per-node (e.g. "gpu:2" or "gres/gpu:4")
        num_gpus = 0
        for part in tres.split(","):
            if "gpu" in part.lower() and ":" in part:
                try:
                    num_gpus = int(part.split(":")[-1])
                except ValueError:
                    pass
        jobs.append({"id": jid, "user": usr, "state": state, "name": name, "node_list": node_list, "num_gpus": num_gpus})
    return jobs


def _parse_gres_gpu_indices(gres_str: str) -> Set[int]:
    """Parse GPU indices from GRES string like 'gpu:A6000:1(IDX:6)' or 'gpu:2(IDX:0-1,4)'."""
    indices = set()
    m = re.search(r"\(IDX:([\d,\-]+)\)", gres_str)
    if not m:
        return indices
    for part in m.group(1).split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            indices.update(range(int(lo), int(hi) + 1))
        else:
            indices.add(int(part))
    return indices


def parse_scontrol_jobs() -> Optional[List[Dict[str, Any]]]:
    """
    Run `scontrol show jobid -d` on SLURM_SERVER to get all jobs with
    per-node GPU allocation details, CPU count, and memory.
    Returns list of dicts per job:
        {"job_id", "user", "num_cpus", "mem_mb",
         "nodes": [{"node": str, "gpu_indices": set[int]}, ...]}
    Only includes RUNNING jobs.
    """
    cmd = r"export PATH=$PATH:/usr/local/slurm/bin; scontrol show jobid -d"
    out = run_remote_command(cmd, SLURM_SERVER, timeout=15)
    if out is None:
        return None  # command failed / timed out
    if not out:
        return []

    results = []
    job_blocks = re.split(r"\n\s*\n", out)
    for block in job_blocks:
        if not block.strip():
            continue
        state_m = re.search(r"JobState=(\S+)", block)
        if not state_m or state_m.group(1) != "RUNNING":
            continue
        user_m = re.search(r"UserId=(\w+)", block)
        job_id_m = re.search(r"JobId=(\d+)", block)
        if not user_m or not job_id_m:
            continue

        # Parse CPU count
        num_cpus = 0
        cpus_m = re.search(r"NumCPUs=(\d+)", block)
        if cpus_m:
            num_cpus = int(cpus_m.group(1))

        # Parse memory (e.g. mem=515546M or mem=64G)
        mem_mb = 0
        mem_m = re.search(r"\bmem=(\d+)([MmGg])", block)
        if mem_m:
            val = int(mem_m.group(1))
            unit = mem_m.group(2).upper()
            mem_mb = val * 1024 if unit == "G" else val

        # Parse per-node GPU allocations
        nodes = []
        for line in block.splitlines():
            node_m = re.search(r"Nodes=(\S+)", line)
            gres_m = re.search(r"GRES=(\S*gpu\S*)", line)
            if node_m and gres_m:
                gpu_indices = _parse_gres_gpu_indices(gres_m.group(1))
                if gpu_indices:
                    nodes.append({"node": node_m.group(1), "gpu_indices": gpu_indices})

        results.append({
            "job_id": job_id_m.group(1),
            "user": user_m.group(1),
            "num_cpus": num_cpus,
            "mem_mb": mem_mb,
            "nodes": nodes,
        })
    
    return results


def _find_gpu_slurm_mismatches(servers: List[str] = None) -> Dict[Tuple[str, int, str], List[Tuple[int, int]]]:
    """
    Single pass: snapshot GPUs on servers, query scontrol, return mismatches.
    Returns {(server, gpu_index, username): [(pid, vram), ...]} for GPU
    processes that have no matching SLURM allocation.
    """
    if servers is None:
        servers = SLURM_SUPPORTED_SERVERS

    # Collect GPU processes concurrently across all servers
    gpu_processes: Dict[Tuple[str, int, str], List[Tuple[int, int]]] = defaultdict(list)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(servers)) as executor:
        future_to_server = {executor.submit(get_gpu_snapshot, server=s): s for s in servers}
        for future in concurrent.futures.as_completed(future_to_server):
            server = future_to_server[future]
            try:
                gpu_map = future.result()
            except Exception:
                continue
            for uuid, info in gpu_map.items():
                for username, pid, vram in info["processes"]:
                    gpu_processes[(server, info["gpu_index"], username)].append((pid, vram))

    if not gpu_processes:
        return {}

    # Collect SLURM allocations
    scontrol_jobs = parse_scontrol_jobs()
    if scontrol_jobs is None:
        logging.warning("Skipping GPU-SLURM alignment check: scontrol command failed or timed out")
        return {}
    slurm_set: Set[Tuple[str, int, str]] = set()
    for alloc in scontrol_jobs:
        for node_info in alloc["nodes"]:
            for idx in node_info["gpu_indices"]:
                slurm_set.add((node_info["node"], idx, alloc["user"]))

    return {key: procs for key, procs in gpu_processes.items() if key not in slurm_set}


def _check_gpu_slurm_alignment() -> str:
    """
    Detect GPU processes without matching SLURM jobs.
    Runs the check twice (with a short delay) and only acts on mismatches
    that appear in both passes. Returns diagnostic message.
    """
    try:
        first = _find_gpu_slurm_mismatches()
        if not first:
            return ""

        logging.info(f"GPU-SLURM mismatch candidates (first pass): {list(first.keys())}")
        time.sleep(1)

        # Re-check only the affected servers
        affected_servers = list({s for s, _, _ in first})
        second = _find_gpu_slurm_mismatches(servers=affected_servers)

        # Keep only mismatches present in both passes
        confirmed = {key: second[key] for key in first if key in second}
        if not confirmed:
            logging.info("GPU-SLURM mismatches not confirmed on re-check, clearing.")
            return ""

        logging.info(f"Confirmed GPU-SLURM mismatches: {list(confirmed.keys())}")

        # Alert per user
        user_details: Dict[str, List[str]] = defaultdict(list)
        for (server, gpu_idx, user), procs in confirmed.items():
            proc_info = ", ".join(f"PID {pid}; VRAM {vram} MiB" for pid, vram in procs)
            user_details[user].append(f"    •  GPU {gpu_idx} on `{server}` ({proc_info})")

        diagnostic = ""
        for username, details in user_details.items():
            msg = (
                f":warning: GPU usage without *SLURM* detected for `{username}`. Please ensure your jobs are submitted through *SLURM*.:\n"
                + "\n".join(details)
            )
            diagnostic += msg + "\n"
            if not is_user_muted(username, "slurm_gpu_mismatch"):
                send_slack_alert(msg, recipient=f"@{username}")
                set_user_mute(username, "slurm_gpu_mismatch", timedelta(hours=6))

        return diagnostic

    except Exception as e:
        logging.error(f"GPU-SLURM alignment check failed: {e}")
        return ""


def _slack_dm_when_new_slurm_job_detected(job: Dict[str, str]) -> None:
    job_id = job["id"]
    text = (
        f"👋 Detected your new Slurm job `{job_id}` ({job['name']}) now *{job['state']}*. "
        f"You will be notified on state changes. "
        f"If you do not want notifications for this job, click Don't track."
    )
    logging.info(f"Detected new Slurm job `{job_id}` ({job['name']}) now *{job['state']}*. Sending DM to user `{job['user']}`.")
    try:
        app.client.chat_postMessage(
            channel=f"@{job["user"]}",
            text=text,
            blocks=[
                {"type": "section", "text": {"type": "mrkdwn", "text": text}},
                {
                    "type": "actions",
                    "elements": [
                        {
                            "type": "button",
                            "text": {"type": "plain_text", "text": "Don't track"},
                            "style": "danger",
                            "action_id": "slurm_dont_track",
                            "value": f"{job_id}|{job['user']}"
                        },
                    ]
                }
            ]
        )
    except SlackApiError as e:
        logging.error(f"Slack error prompting tracking for job {job_id}: {e.response.get('error')}")



def _log_slurm_job_usage(rec: Dict[str, Any], jid: str) -> None:
    now = datetime.now()
    running_time = rec.get("running_time")
    queued_time = rec.get("queued_time", now.isoformat())
    if running_time:
        run_hours = (now - datetime.fromisoformat(running_time)).total_seconds() / 3600
        wait_hours = (datetime.fromisoformat(running_time) - datetime.fromisoformat(queued_time)).total_seconds() / 3600
    else:
        run_hours = 0.0
        wait_hours = 0.0
    entry = {
        "user": rec["user"], "job_id": jid, "job_name": rec["name"],
        "queued_time": queued_time, "running_time": running_time,
        "end_time": now.isoformat(),
        "run_duration_hours": round(run_hours, 2),
        "wait_duration_hours": round(wait_hours, 2),
        "node_list": rec.get("node_list", ""),
        "num_gpus": rec.get("num_gpus", 0),
        "num_cpus": rec.get("num_cpus", 0),
        "mem_mb": rec.get("mem_mb", 0),
    }
    with open(SLURM_USAGE_LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")


def generate_slurm_usage_report(start_date: datetime, end_date: datetime, title: str = None) -> str:
    if title is None:
        title = f"📊 *Slurm Usage Report ({start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')})*"

    user_stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"run_hours": 0.0, "wait_hours": 0.0, "jobs": 0, "gpu_hours": 0.0})
    try:
        with open(SLURM_USAGE_LOG_FILE, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                end_time = datetime.fromisoformat(entry["end_time"])
                if start_date <= end_time < end_date:
                    user = entry["user"]
                    user_stats[user]["run_hours"] += entry.get("run_duration_hours", 0)
                    user_stats[user]["wait_hours"] += entry.get("wait_duration_hours", 0)
                    user_stats[user]["jobs"] += 1
                    user_stats[user]["gpu_hours"] += entry.get("run_duration_hours", 0) * entry.get("num_gpus", 1)
    except FileNotFoundError:
        return f"No usage data found (file `{SLURM_USAGE_LOG_FILE}` does not exist).", {}

    if not user_stats:
        return f"No Slurm job records for the selected period.", {}

    lines = [title, ""]
    lines.append("```")
    lines.append(f"{'User':<12} {'# Jobs':>6} {'Total Wait Time(h)':>19} {'Total Run Time(h)':>18} {'Total GPU Hours(h)':>19}")
    lines.append("-" * 76)
    for user, stats in sorted(user_stats.items(), key=lambda x: -x[1]["gpu_hours"]):
        lines.append(f"{user:<12} {stats['jobs']:>6} {stats['wait_hours']:>19.1f} {stats['run_hours']:>18.1f} {stats['gpu_hours']:>19.1f}")
    lines.append("```")
    return "\n".join(lines), user_stats


def _get_report_date_range(period: str) -> Tuple[datetime, datetime, str]:
    """Return (start_date, end_date, title) for a named period."""
    now = datetime.now()
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if period == "last_7_days":
        start = today - timedelta(days=7)
        end = today + timedelta(days=1)
        title = f"📊 *Slurm Usage Report — Last 7 Days ({start.strftime('%m/%d')} – {today.strftime('%m/%d')})*"
    elif period == "this_month":
        start = today.replace(day=1)
        end = (start + timedelta(days=32)).replace(day=1)
        title = f"📊 *Slurm Usage Report — {start.strftime('%B %Y')}*"
    elif period == "last_month":
        first_this = today.replace(day=1)
        end = first_this
        start = (first_this - timedelta(days=1)).replace(day=1)
        title = f"📊 *Slurm Usage Report — {start.strftime('%B %Y')}*"
    elif period == "this_year":
        start = today.replace(month=1, day=1)
        end = today.replace(month=12, day=31) + timedelta(days=1)
        title = f"📊 *Slurm Usage Report — {start.year}*"
    elif period == "all_time":
        start = datetime(2000, 1, 1)
        end = datetime(9999, 12, 31)
        title = "📊 *Slurm Usage Report — All Time*"
    else:
        start = today.replace(day=1)
        end = (start + timedelta(days=32)).replace(day=1)
        title = f"📊 *Slurm Usage Report — {start.strftime('%B %Y')}*"
    return start, end, title


def send_monthly_slurm_report() -> None:
    """Auto-send a fun Slurm usage report on the 1st of each month to the channel."""
    now = datetime.now()
    if now.day != 1:
        return
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)

    # Generate last month's report
    end = today
    start = (today - timedelta(days=1)).replace(day=1)
    month_name = start.strftime("%B %Y")
    title = f"📊 *Monthly Slurm Usage Report — {month_name}*"
    report, user_stats = generate_slurm_usage_report(start, end, title)

    if not user_stats:
        return

    # Add fun flavor text
    lines = [report, ""]
    top_user = max(user_stats.items(), key=lambda x: x[1]["gpu_hours"])
    lines.append(f"🏆 Top GPU user: *{top_user[0]}* with {top_user[1]['gpu_hours']:.1f} GPU hours!")
    total_jobs = sum(s["jobs"] for s in user_stats.values())
    total_gpu_h = sum(s["gpu_hours"] for s in user_stats.values())
    lines.append(f"🔢 Total: {total_jobs} jobs, {total_gpu_h:.1f} GPU hours across {len(user_stats)} users")

    # Yearly easter egg: January 1st
    if now.month == 1:
        last_year = now.year - 1
        year_start = datetime(last_year, 1, 1)
        year_end = datetime(now.year, 1, 1)
        year_title = f"🎆 *{last_year} Year in Review*"
        year_report, year_stats = generate_slurm_usage_report(year_start, year_end, year_title)
        if year_stats:
            lines.append("")
            lines.append(f"🎉 Happy New Year! Here's a look back at {last_year}:")
            lines.append(year_report)
            year_top = max(year_stats.items(), key=lambda x: x[1]["gpu_hours"])
            year_total_gpu = sum(s["gpu_hours"] for s in year_stats.values())
            lines.append(f"👑 {last_year} GPU champion: *{year_top[0]}* with {year_top[1]['gpu_hours']:.1f} GPU hours!")
            lines.append(f"⚡ The cluster crunched {year_total_gpu:.0f} GPU hours total in {last_year}. Here's to an even more productive {now.year}!")

    try:
        app.client.chat_postMessage(channel=SLACK_CHANNEL, text="\n".join(lines))
        logging.info(f"Sent monthly Slurm report for {month_name} to {SLACK_CHANNEL}")
    except Exception as e:
        logging.error(f"Failed to send monthly Slurm report: {e}")


# On the first poll after process start, jobs already running on the cluster
# get ingested into the tracker silently (no DMs). This prevents a flood of
# "detected your new job" messages — and Slack rate-limit errors — every time
# the bot restarts. Subsequent polls behave normally.
_SLURM_COLD_START = True

# Defensive cap: even outside cold start, never DM more than this many "new
# job" notifications in a single poll cycle. If we exceed it (e.g. someone
# wiped bot_state.json mid-run), the rest are tracked silently.
_SLURM_MAX_NEW_JOB_DMS_PER_CYCLE = 5


def poll_slurm_and_alert() -> None:
    """
    1) see new jobs → create records; DM once with opt-out buttons
    2) see state changes → notify (update running_time/node when RUNNING)
    3) see disappearances → log usage, notify completion, remove record
    Default behavior: tracked unless user clicked 'Don't track'.
    """
    global _SLURM_COLD_START
    try:
        read_bot_state_from_file()
        now = datetime.now()
        now_iso = now.isoformat()
        squeue_result = parse_squeue(server=SLURM_SERVER)
        if squeue_result is None:
            logging.warning("Skipping SLURM poll cycle: squeue command failed or timed out")
            return
        live = {j["id"]: j for j in squeue_result}
        tracked = BOT_STATE["slurm_jobs"]

        cold_start = _SLURM_COLD_START
        if cold_start:
            new_count = sum(1 for jid in live if jid not in tracked)
            if new_count:
                logging.info(f"SLURM cold-start: ingesting {new_count} pre-existing jobs without DMs")

        # 1) handle new jobs
        newly_running_jids = []
        new_job_dms_sent = 0
        for jid, job in live.items():
            if jid not in tracked:
                is_running = job["state"] == "RUNNING"
                tracked[jid] = {
                    "user": job["user"],
                    "name": job["name"],
                    "state": job["state"],
                    "last_seen": now_iso,
                    "opt_out": False,
                    "queued_time": now_iso,
                    "running_time": now_iso if is_running else None,
                    "node_list": job.get("node_list", ""),
                    "num_gpus": job.get("num_gpus", 0),
                    "num_cpus": 0,
                    "mem_mb": 0,
                }
                if is_running:
                    newly_running_jids.append(jid)
                if cold_start:
                    continue
                if new_job_dms_sent >= _SLURM_MAX_NEW_JOB_DMS_PER_CYCLE:
                    logging.warning(
                        f"Skipping new-job DM for {jid}: per-cycle cap "
                        f"({_SLURM_MAX_NEW_JOB_DMS_PER_CYCLE}) reached"
                    )
                    continue
                if not is_user_muted(job["user"], "slurm_notification"):
                    _slack_dm_when_new_slurm_job_detected(job)
                    new_job_dms_sent += 1
            else:
                # 2) handle state changes
                old_state = tracked[jid]["state"]
                new_state = job["state"]
                tracked[jid]["last_seen"] = now_iso
                # Update node_list whenever we see it (becomes available when running)
                if job.get("node_list"):
                    tracked[jid]["node_list"] = job["node_list"]
                if new_state != old_state:
                    if new_state == "RUNNING" and not tracked[jid].get("running_time"):
                        tracked[jid]["running_time"] = now_iso
                        newly_running_jids.append(jid)
                    if not tracked[jid].get("opt_out", False) and not is_user_muted(tracked[jid]["user"], "slurm_notification"):
                        extra = f" after waiting {_fmt_duration(tracked[jid]['queued_time'], now)}" if new_state == "RUNNING" and tracked[jid].get("queued_time") else ""
                        send_slack_alert(f"🔄 Your job `{jid}` ({tracked[jid]["name"]}) changed state: *{old_state}* → *{new_state}*{extra}", f"@{tracked[jid]["user"]}", notify_admin=False)
                tracked[jid]["state"] = new_state

        # Enrich newly running jobs with CPU/mem from scontrol
        if newly_running_jids:
            try:
                scontrol_data = {j["job_id"]: j for j in parse_scontrol_jobs()}
                for jid in newly_running_jids:
                    if jid in scontrol_data:
                        tracked[jid]["num_cpus"] = scontrol_data[jid]["num_cpus"]
                        tracked[jid]["mem_mb"] = scontrol_data[jid]["mem_mb"]
            except Exception as e:
                logging.warning(f"Failed to enrich jobs with scontrol data: {e}")

        # 3) handle gone jobs (in tracked but not live)
        gone_ids: List[str] = [jid for jid in tracked.keys() if jid not in live]
        for jid in gone_ids:
            rec = tracked.get(jid)
            if rec:
                _log_slurm_job_usage(rec, jid)
                if not rec.get("opt_out", False) and not is_user_muted(rec["user"], "slurm_notification"):
                    run_extra = f" after running {_fmt_duration(rec['running_time'], now)}" if rec.get("running_time") else ""
                    send_slack_alert(f"✅ Your job `{jid}` ({rec["name"]}) is now finished{run_extra}", f"@{rec["user"]}", notify_admin=False)
                del tracked[jid]

        persist_bot_state(["slurm_jobs"])
        _SLURM_COLD_START = False
    except Exception as e:
        logging.error(f"Slurm poll failed: {e}")


def run_paper_curator_task() -> bool:
    """Scheduled wrapper around paper_curator.run_curation. Weekday gate lives
    inside run_curation so the scheduler can fire daily without weekday logic."""
    if not ENABLE_PAPER_CURATOR:
        return False
    try:
        from paper_curator.curator import run_curation
        return bool(run_curation(dry_run=PAPER_CURATOR_DRY_RUN))
    except Exception as e:
        logging.exception(f"paper_curator task failed: {e}")
        tb = "\n".join(traceback.format_exc().splitlines()[-15:])
        send_slack_alert(
            f":rotating_light: paper_curator failed: "
            f"`{type(e).__name__}: {e}`\n```{tb}```",
            "@jurgens",
            notify_admin=False,
        )
        return False


def paper_curator_catch_up_due() -> bool:
    """Should the scheduler fire paper_curator immediately on startup?

    True only when today's digest is genuinely owed but missing: the curator
    is enabled, today is a configured weekday, today's post time has already
    passed, and no digest was posted today. This makes a restart recover a
    run that was missed (e.g. a crash, or the stale-process bug where the
    function ran but posted nothing) instead of waiting until tomorrow.
    """
    if not ENABLE_PAPER_CURATOR:
        return False
    now = datetime.now()
    if now.weekday() not in PAPER_CURATOR_WEEKDAYS:
        return False
    hour, minute = map(int, PAPER_CURATOR_POST_TIME.split(":"))
    post_time = datetime.combine(now.date(), datetime.min.time()) + timedelta(
        hours=hour, minutes=minute)
    if now < post_time:
        return False  # today's slot hasn't arrived; normal scheduling handles it
    try:
        from paper_curator.curator import digest_posted_today
        return not digest_posted_today()
    except Exception as e:
        logging.warning(f"paper_curator catch-up check failed: {e}")
        return False


# --- Stuck GPU (nvidia-smi ERR!) detection ---
# What nvidia-smi prints for a wedged GPU: "ERR!" in the table view,
# "[Unknown Error]" / "[GPU requires reset]" in --query-gpu fields, or
# "Unable to determine the device handle ... GPU is lost" on stderr.
_GPU_ERR_MARKERS = ("err!", "unknown error", "requires reset", "gpu is lost", "fallen off the bus")
_PCI_BUS_ID_RE = re.compile(r"[0-9A-Fa-f]{4,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f]\b")
GPU_ERR_DRAIN_REASON = "slackbot: GPU ERR"
SCONTROL = "/usr/local/slurm/bin/scontrol"


def _has_gpu_err_marker(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in _GPU_ERR_MARKERS)


def _query_gpu_errors(server: str) -> Optional[Dict[str, str]]:
    """
    Return {gpu_label: detail} for the GPUs nvidia-smi reports as errored on
    `server`, or {} if all are healthy. Returns None when the probe itself
    could not run (ssh down, timeout): callers must keep their previous state
    rather than read None as "all clear".

    Unlike run_remote_command, this keeps the output of a non-zero exit,
    because a lost GPU makes nvidia-smi fail and the reason is on stderr.
    """
    cmd = ("nvidia-smi --query-gpu=index,pci.bus_id,temperature.gpu,power.draw,utilization.gpu,memory.used "
           "--format=csv,noheader,nounits")
    argv = ["bash", "-c", cmd] if server == "localhost" else ["ssh", *_ssh_base_opts(), server, cmd]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        logging.error(f"GPU ERR probe on {server} timed out")
        return None
    except Exception as e:
        logging.error(f"GPU ERR probe on {server} failed: {e}")
        return None
    errors: Dict[str, str] = {}
    for line in proc.stdout.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 2 or not _has_gpu_err_marker(line):
            continue
        label = f"GPU {fields[0]}" if fields[0].isdigit() else f"GPU {fields[1]}"
        errors[label] = line.strip()
    for line in proc.stderr.splitlines() + proc.stdout.splitlines():
        if "," in line or not _has_gpu_err_marker(line):
            continue
        bus = _PCI_BUS_ID_RE.search(line)
        errors[f"GPU {bus.group(0)}" if bus else "nvidia-smi"] = line.strip()
    if errors:
        return errors
    # ssh exits 255 when it can't connect, but nvidia-smi ALSO exits 255 when a
    # GPU is lost, so only read 255 as "unreachable" once no GPU error was found
    # above (bagel's lost GPU went unreported for two weeks this way).
    if (proc.returncode == 255 and server != "localhost") or proc.returncode == 127:
        logging.error(f"GPU ERR probe could not run on {server} (exit {proc.returncode}): {proc.stderr.strip()}")
        return None
    if proc.returncode != 0:
        # e.g. "Failed to initialize NVML: Driver/library version mismatch".
        detail = (proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}").splitlines()[0]
        errors["nvidia-smi"] = detail
    return errors


def _slurm_node_line(node: str) -> Optional[str]:
    out = run_remote_command(f"{SCONTROL} show node -o {shlex.quote(node)}", SLURM_SERVER, timeout=15)
    return out or None


def _slurm_drain_cmd(node: str, reason: str) -> str:
    return f"{SCONTROL} update NodeName={shlex.quote(node)} State=DRAIN Reason={shlex.quote(reason)}"


def _drain_slurm_node(node: str, labels: List[str]) -> Tuple[bool, str]:
    """DRAIN `node` so Slurm stops scheduling onto it. Returns (drained_by_us, note for the alert)."""
    detail = ", ".join(sorted(labels))
    reason = f"{GPU_ERR_DRAIN_REASON} ({detail})"
    line = _slurm_node_line(node)
    if line and re.search(r"\bState=\S*(DRAIN|DOWN)", line):
        return False, f"Slurm node `{node}` was already drained/down, so it was left as is."
    # The wrapper rebuilds the reason itself from GPU_ERR_DRAIN_REASON + detail.
    if run_remote_command(f"{GPU_ERR_DRAIN_CMD} drain {shlex.quote(node)} {shlex.quote(detail)}", SLURM_SERVER, timeout=15) is None:
        return False, (f":no_entry: Could not drain `{node}` automatically (is `gpu-node-drain` installed with its "
                       f"sudoers rule on `{SLURM_SERVER}`?). To stop new jobs landing there, run:\n"
                       f"```sudo {_slurm_drain_cmd(node, reason)}```")
    logging.info(f"Drained Slurm node {node}: {reason}")
    return True, f":construction: Drained Slurm node `{node}`: running jobs continue, no new jobs will be scheduled there."


def _resume_slurm_node(node: str) -> str:
    """RESUME `node` if it is still drained with the bot's reason; leave an admin's drain alone."""
    line = _slurm_node_line(node)
    if line is None:
        return f"Couldn't read Slurm state for `{node}`; check whether it needs `scontrol update NodeName={node} State=RESUME`."
    if GPU_ERR_DRAIN_REASON not in line:
        return f"`{node}` no longer carries the bot's drain reason, so its Slurm state was left alone."
    if run_remote_command(f"{GPU_ERR_DRAIN_CMD} resume {shlex.quote(node)}", SLURM_SERVER, timeout=15) is None:
        cmd = f"{SCONTROL} update NodeName={shlex.quote(node)} State=RESUME"
        return f":no_entry: Could not resume `{node}` automatically. Run:\n```sudo {cmd}```"
    logging.info(f"Resumed Slurm node {node}")
    return f":white_check_mark: Resumed Slurm node `{node}`."


def _gpu_err_alert(message: str) -> None:
    for user in GPU_ERR_ALERT_USERS:
        send_slack_alert(message, recipient=f"@{user}", notify_admin=False)


def check_gpu_errors_and_alert() -> bool:
    """
    Find GPUs stuck in the ERR state and DM GPU_ERR_ALERT_USERS. Alerts when a
    GPU first goes bad (optionally draining the Slurm node), reminds every
    GPU_ERR_REMINDER_HOURS while it stays bad, and reports recovery. A server
    whose probe fails keeps its previous state. Returns True if anything was sent.
    """
    if not ENABLE_GPU_ERR_MONITORING:
        return False
    logging.info("=== GPU ERR check started ===")
    read_bot_state_from_file()
    state: Dict[str, Any] = BOT_STATE["gpu_errors"]
    now = datetime.now()
    alerted = False

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(GPU_ERR_SERVERS))) as executor:
        results = dict(zip(GPU_ERR_SERVERS, executor.map(_query_gpu_errors, GPU_ERR_SERVERS)))

    for server, errors in results.items():
        if errors is None:
            continue
        prev = state.get(server)

        if errors:
            new_labels = sorted(set(errors) - set(prev["gpus"] if prev else {}))
            details = "\n".join(f"    •  {label}: `{errors[label]}`" for label in sorted(errors))
            if new_labels:
                entry = prev or {"first_seen": now.isoformat(), "drained": False}
                notes = []
                if GPU_ERR_AUTO_DRAIN and server in SLURM_SUPPORTED_SERVERS and not entry["drained"]:
                    drained, note = _drain_slurm_node(server, list(errors))
                    entry["drained"] = drained
                    notes.append(note)
                _gpu_err_alert(
                    f":rotating_light: GPU error on `{server}`: nvidia-smi reports "
                    f"{', '.join(new_labels)} in an error state (probably needs a GPU reset or reboot).\n"
                    + details + ("\n" + "\n".join(notes) if notes else "")
                )
                entry["last_alert"] = now.isoformat()
                alerted = True
            else:
                entry = prev
                if now - datetime.fromisoformat(entry["last_alert"]) >= timedelta(hours=GPU_ERR_REMINDER_HOURS):
                    since = datetime.fromisoformat(entry["first_seen"]).strftime("%Y-%m-%d %H:%M")
                    drained = " (Slurm node drained by the bot)" if entry["drained"] else ""
                    _gpu_err_alert(f":rotating_light: Reminder: GPUs on `{server}` still in an error state since {since}{drained}:\n" + details)
                    entry["last_alert"] = now.isoformat()
                    alerted = True
            entry["gpus"] = errors
            state[server] = entry

        elif prev:
            notes = []
            if prev.get("drained"):
                notes.append(_resume_slurm_node(server))
            _gpu_err_alert(
                f":white_check_mark: GPUs on `{server}` are healthy again "
                f"(errored: {', '.join(sorted(prev['gpus']))})."
                + ("\n" + "\n".join(notes) if notes else "")
            )
            del state[server]
            alerted = True

    persist_bot_state(["gpu_errors"])
    logging.info("=== GPU ERR check completed ===\n")
    return alerted


scheduled_tasks = {
    "disk_scan": {
        "desc": "Scan `/home` disk usage of every user",
        "type": "fixed",  # Runs at fixed times of day
        "times": ["04:00"],  # Multiple daily times
        "next_time": None,  # Only the soonest upcoming run
        "enabled": ENABLE_HOME_MONITORING,
        "function": check_home_usage_and_alert,
        "cool_down_interval": None,
        "last_run_time": None,
        # Scanning every /home sequentially legitimately runs 1-3h, so it needs
        # far more headroom than the default watchdog or it gets killed mid-scan.
        "max_runtime": timedelta(hours=6),
    },
    "gpu_check": {
        "desc": "Check for underutilized GPUs",
        "type": "interval",  # Runs every X time
        "interval": timedelta(minutes=30),
        "next_time": None,
        "enabled": ENABLE_GPU_MONITORING,
        "function": check_gpu_usage_and_alert,
        "cool_down_interval": None,
        "last_run_time": None,
    },
    "gpu_err_check": {
        "desc": "Check for GPUs stuck in the nvidia-smi ERR state (DMs GPU_ERR_ALERT_USERS, drains the Slurm node)",
        "type": "interval",
        "interval": timedelta(minutes=10),
        "next_time": None,
        "enabled": ENABLE_GPU_ERR_MONITORING,
        "function": check_gpu_errors_and_alert,
        "cool_down_interval": None,  # reminders are paced by GPU_ERR_REMINDER_HOURS
        "last_run_time": None,
    },
    "partition_check": {
        "desc": "Check `/home` partition usage",
        "type": "interval",
        "interval": timedelta(hours=1),
        "next_time": None,
        "enabled": True,
        "function": check_partition_usage_and_alert,
        "cool_down_interval": timedelta(hours=6),
        "last_run_time": None,
    },
    "slurm_poll": {
        "desc": "Poll Slurm squeue for new jobs and changes",
        "type": "interval",
        "interval": timedelta(seconds=45),
        "next_time": None,
        "enabled": ENABLE_SLURM_MONITORING,
        "function": poll_slurm_and_alert,
        "cool_down_interval": None,
        "last_run_time": None,
    },
    "giphy_refresh": {
        "desc": "Pull new GIFs from Giphy and append to the gif-reply index (no-op without GIPHY_API_KEY)",
        "type": "interval",
        "interval": timedelta(hours=GIF_REPLY_GIPHY_REFRESH_HOURS),
        "next_time": None,
        # Disabled in-bot: run as a separate process via
        #   python -m gif_reply.giphy_refresh --backend siglip ...
        "enabled": False,
        "function": run_giphy_refresh_task,
        "cool_down_interval": None,
        "last_run_time": None,
    },
    "monthly_slurm_report": {
        "desc": "Send monthly Slurm usage report to channel",
        "type": "fixed",
        "times": ["09:00"],
        "next_time": None,
        "enabled": ENABLE_SLURM_MONITORING,
        "function": send_monthly_slurm_report,
        "cool_down_interval": None,
        "last_run_time": None,
    },
    "paper_curator": {
        "desc": "Daily curated paper digest (Mon–Fri at PAPER_CURATOR_POST_TIME)",
        "type": "fixed",
        "times": [PAPER_CURATOR_POST_TIME],
        "next_time": None,
        "enabled": ENABLE_PAPER_CURATOR,
        "function": run_paper_curator_task,
        "cool_down_interval": None,
        "last_run_time": None,
        # Larger than the default watchdog: a run may legitimately wait up to
        # PAPER_CURATOR_REMOTE_GPU_WAIT_TIMEOUT (3h) for a free remote GPU, then
        # judge + post. Beyond this we assume it is wedged and free the loop.
        "max_runtime": timedelta(hours=5),
        # Optional: callable returning True if a missed run should fire now
        # (evaluated once at scheduler startup, after state is restored).
        "catch_up": paper_curator_catch_up_due,
    },
}

def write_scheduler_state_to_file() -> None:
    state = {
        name: {
            "next_time": task["next_time"].isoformat() if task["next_time"] else None,
            "last_run_time": task["last_run_time"].isoformat() if task["last_run_time"] else None,
        }
        for name, task in scheduled_tasks.items()
    }
    try:
        with FileLock(SCHEDULER_STATE_FILE + ".lock"):
            with open(SCHEDULER_STATE_FILE, "w") as f:
                json.dump(state, f, indent=4)
    except Exception as e:
        logging.error(f"Failed to write scheduler state: {e}")


def read_scheduler_state_from_file() -> None:
    try:
        with FileLock(SCHEDULER_STATE_FILE + ".lock"):
            with open(SCHEDULER_STATE_FILE, "r") as f:
                state = json.load(f)
    except Exception as e:
        logging.warning(f"Could not read scheduler state: {e}")
        return

    for name, times in state.items():
        task = scheduled_tasks.get(name)
        if not task:
            continue
        for key in ["next_time", "last_run_time"]:
            if key in times and times[key]:
                try:
                    task[key] = datetime.fromisoformat(times[key])
                except ValueError:
                    logging.warning(f"Invalid {key} format for task `{name}`")


def get_soonest_time_from_list(times: List[str]) -> datetime:
    """Get the next datetime for any of the time strings today or tomorrow."""
    now = datetime.now()
    candidates = []
    for t_str in times:
        hour, minute = map(int, t_str.split(":"))
        run_time = datetime.combine(now.date(), datetime.min.time()) + timedelta(hours=hour, minutes=minute)
        if run_time < now:
            run_time += timedelta(days=1)
        candidates.append(run_time)
    return min(candidates)

# Tasks run inline in the scheduler loop, so a single hung task freezes every
# other task (a wedged paper_curator Ollama fallback once took the whole bot
# down for a day). Each task runs under this watchdog: if it outlives its
# max_runtime the loop moves on, and the orphaned thread finishes in the
# background without blocking scheduling.
SCHEDULER_TASK_DEFAULT_TIMEOUT = timedelta(minutes=30)


def _run_task_with_timeout(name: str, task: dict):
    """Run task["function"] under a timeout. Returns (finished, alerted).

    finished=False means it exceeded its max_runtime and is still running in a
    background daemon thread; the caller should reschedule normally rather than
    wait. A task already running from a prior overrun is not launched again.
    """
    if task.get("_thread") and task["_thread"].is_alive():
        logging.warning(
            f"Task `{name}` still running from a previous overrun; skipping this tick")
        return False, False

    timeout = task.get("max_runtime") or SCHEDULER_TASK_DEFAULT_TIMEOUT
    result = {"alerted": False}

    def _run():
        try:
            result["alerted"] = bool(task["function"]())
        except Exception as e:
            logging.error(f"Error running {name}: {e}")

    t = threading.Thread(target=_run, name=f"task-{name}", daemon=True)
    task["_thread"] = t
    t.start()
    t.join(timeout.total_seconds())
    if t.is_alive():
        logging.error(
            f"Task `{name}` exceeded max_runtime ({timeout}); continuing without it. "
            "It will finish in the background.")
        try:
            send_slack_alert(
                f":warning: scheduled task `{name}` exceeded its {timeout} watchdog "
                "and was left running in the background so the scheduler could continue.",
                "@jurgens", notify_admin=False)
        except Exception:
            pass
        return False, False
    return True, result["alerted"]


def start_monitor_scheduler() -> None:
    logging.info("Starting monitoring scheduler...")
    now = datetime.now()
    read_scheduler_state_from_file()

    # Startup catch-up: a task may define a `catch_up` predicate that returns
    # True when today's run is owed but didn't happen (crash, or a run that
    # executed but produced nothing). Restored state would otherwise point at
    # tomorrow; override next_time to now so the first tick makes it up.
    for name, task in scheduled_tasks.items():
        if not task["enabled"]:
            continue
        catch_up = task.get("catch_up")
        if catch_up and catch_up():
            task["next_time"] = now
            logging.info(
                f"Catch-up: `{name}` missed today's run; scheduling now")
            write_scheduler_state_to_file()

    while True:
        now = datetime.now()
        read_scheduler_state_from_file()

        for name, task in scheduled_tasks.items():
            if not task["enabled"]:
                continue
            
            # Initialize if not initialized
            if not task["next_time"]:
                if task["type"] == "fixed":
                    task["next_time"] = get_soonest_time_from_list(task["times"])
                    logging.info(f"Next `{name}` scheduled at: {task['next_time']}")
                elif task["type"] == "interval":
                    task["next_time"] = now
                    logging.info(f"Next `{name}` scheduled at now!")
                write_scheduler_state_to_file()

            if now >= task["next_time"]:
                if "interval" in task and task["interval"] > timedelta(minutes=10): # Don't log too frequently
                    logging.info(f"Running task: {name}")
                task["last_run_time"] = now
                _, alerted = _run_task_with_timeout(name, task)
                write_scheduler_state_to_file()

                if alerted and task.get("cool_down_interval"):
                    task["next_time"] = now + task["cool_down_interval"]
                    logging.info(f"Task `{name}` is on cooldown until: {task['next_time']}")
                    write_scheduler_state_to_file()
                elif task["type"] == "fixed":
                    task["next_time"] = get_soonest_time_from_list(task["times"])
                    logging.info(f"Next `{name}` scheduled at: {task['next_time']}")
                    write_scheduler_state_to_file()
                elif task["type"] == "interval":
                    task["next_time"] = now + task["interval"]
                    if "interval" in task and task["interval"] > timedelta(minutes=10): # Don't log too frequently
                        logging.info(f"Next `{name}` scheduled at: {task['next_time']}")
                    write_scheduler_state_to_file()

        time.sleep(60)

# @app.command("/nvidia-smi")
# def handle_gpu_command(ack, respond, command):
#     ack()
#     text = command.get("text", "").strip()
#     requested_server = text.split()[0] if text else ""
#     current_hostname = os.uname().nodename
#     logging.info(f"Received /nvidia-smi command: '{text}' from Slack.")

#     valid_hosts = ["sushi", "taco", "lackerli", "burger", "bagel", "curry"]
#     if requested_server not in valid_hosts:
#         respond(response_type="ephemeral", text="❗ Please specify a valid server, e.g., `/nvidia-smi sushi`")
#         return

#     if requested_server == current_hostname:
#         try:
#             output = subprocess.check_output(["nvidia-smi"], text=True)
#         except Exception as e:
#             output = f"Error: {str(e)}"
#         respond(response_type="ephemeral", text=f"✅ GPU status on `{current_hostname}`:\n```{output}```")

@app.command("/food-bot")
def handle_food_bot_command(ack, respond, command):
    ack()
    current_hostname = os.uname().nodename
    slack_user = command.get("user_name", "unknown")

    base_elements = [
        {
            "type": "button",
            "text": {"type": "plain_text", "text": "GPU Usage"},
            "action_id": "gpu_usage"
        },
        {
            "type": "button",
            "text": {"type": "plain_text", "text": "Slurm Status"},
            "action_id": "slurm_status"
        },
        {
            "type": "button",
            "text": {"type": "plain_text", "text": "Slurm Job History"},
            "action_id": "slurm_history"
        },
        {
            "type": "button",
            "text": {"type": "plain_text", "text": "My Home Usage"},
            "action_id": "home_usage"
        },
        {
            "type": "button",
            "text": {"type": "plain_text", "text": "Find Free GPU"},
            "action_id": "find_free_gpu"
        },
        {
            "type": "button",
            "text": {"type": "plain_text", "text": "Mute GIF Reply (24h)"},
            "action_id": "gif_reply_mute_self"
        },
    ]

    # If admin, add button for all users
    if slack_user in ADMIN_USERS:
        base_elements.extend([
            {
                "type": "button",
                "text": {"type": "plain_text", "text": "All Home Usages (Admin Only)"},
                "action_id": "all_home_usage"
            },
            {
                "type": "static_select",
                "placeholder": {"type": "plain_text", "text": "Slurm Usage Report (Admin Only)"},
                "action_id": "slurm_usage_report",
                "options": [
                    {"text": {"type": "plain_text", "text": "Last 7 Days"}, "value": "last_7_days"},
                    {"text": {"type": "plain_text", "text": "This Month"}, "value": "this_month"},
                    {"text": {"type": "plain_text", "text": "Last Month"}, "value": "last_month"},
                    {"text": {"type": "plain_text", "text": "This Year"}, "value": "this_year"},
                    {"text": {"type": "plain_text", "text": "All Time"}, "value": "all_time"},
                ]
            },
            {
                "type": "button",
                "text": {"type": "plain_text", "text": "Bot Running Logs (Admin Only)"},
                "action_id": "recent_monitor_log"
            },
            {
                "type": "button",
                "text": {"type": "plain_text", "text": "Scanning Schedules (Admin Only)"},
                "action_id": "check_schedules"
            },
            {
                "type": "button",
                "text": {"type": "plain_text", "text": "Toggle GIF Reply Here (Admin Only)"},
                "action_id": "gif_reply_toggle_channel"
            },
            {
                "type": "button",
                "text": {"type": "plain_text", "text": "Run Paper Curator (Admin Only)"},
                "action_id": "paper_curator_run"
            },
            # {
            #     "type": "button",
            #     "text": {"type": "plain_text", "text": "Bot State (Debug Only)"},
            #     "action_id": "bot_state"
            # }
        ])

    respond(
        response_type="ephemeral", 
        blocks=[
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"*👋 Greetings! How can I help you today?*"}
            },
            {
                "type": "actions",
                "elements": base_elements
            }
        ]
    )


@app.action("gpu_usage")
def handle_gpu_usage(ack, body, respond):
    ack()
    slack_user = body.get("user", {}).get("username", "unknown")
    logging.info(f"{slack_user} requested GPU Usage")

    respond(
        response_type="ephemeral",
        blocks=[
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": "*Select a server to check its GPU usage:*"
                }
            },
            {
                "type": "actions",
                "block_id": "gpu_server_selection",
                "elements": [
                    *[
                        {
                            "type": "button",
                            "text": {"type": "plain_text", "text": server},
                            "action_id": f"gpu_server_{server}",
                            "value": server
                        }
                        for server in AVAILABLE_SERVERS + ["all_servers"]
                    ]
                ]
            }
        ]
    )


def generate_all_servers_gpu_summary(servers: List[str]) -> str:
    user_summary = defaultdict(lambda: {"gpus": set(), "mem": 0})
    per_server_gpu_status = {}

    def process_server(server: str):
        try:
            gpu_map = get_gpu_snapshot(server)
            per_server_gpu_status[server] = gpu_map
            for uuid, info in gpu_map.items():
                for username, pid, used_mem in info["processes"]:
                    user_summary[username]["gpus"].add((server, info["gpu_index"]))
                    user_summary[username]["mem"] += used_mem
        except Exception as e:
            logging.warning(f"Error retrieving GPU info from {server}: {e}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(servers)) as executor:
        executor.map(process_server, servers)

    lines = ["📊 *Summary of All Servers:*", ""]

    if not user_summary:
        lines.append("⚠️ No active GPU usage detected.")
    else:
        lines.append("*👤 Per-User Summary:*")
        for user, d in sorted(user_summary.items(), key=lambda x: -len(x[1]["gpus"])):
            gpu_count = len(d["gpus"])
            total_mem = d["mem"]
            servers_used = sorted(set(s for s, _ in d["gpus"]))
            lines.append(f"• `{user}`: {gpu_count} GPU(s) across {len(servers_used)} server(s) {servers_used}, using {total_mem} MiB")
        lines.append("")

    lines.append("*💻 Per-Server GPU Usage:*")
    lines.append("```")
    lines.append("=" * 40)
    for server in sorted(per_server_gpu_status.keys()):
        lines.append(f"\n🔹 `{server}`:")
        gpu_map = per_server_gpu_status[server]
        for uuid, info in sorted(gpu_map.items(), key=lambda x: x[1]["gpu_index"]):
            status_line = f"  • GPU {info['gpu_index']}: {info['mem_used']:>5}/{info['mem_total']} MiB | Util: {info['util']:>2}%"
            lines.append(status_line)
            if not info["processes"]:
                lines.append("      (idle)")
            else:
                for username, pid, used_mem in info["processes"]:
                    lines.append(f"      PID {pid:<6} {username:<10} {used_mem:>5} MiB")
    lines.append("=" * 40)
    lines.append("```")
    return "\n".join(lines)


@app.action(re.compile(r"gpu_server_(.+)"))
def handle_gpu_server_selection(ack, body, respond, context, action):
    ack()
    selected_server = action["value"]
    slack_user = body.get("user", {}).get("username", "unknown")
    logging.info(f"{slack_user} selected GPU server `{selected_server}`")
    respond(
        response_type="ephemeral",
        text=":loading: Loading your request. This may take a few seconds..."
    )

    if selected_server == "all_servers":
        summary = generate_all_servers_gpu_summary(AVAILABLE_SERVERS)
    else:
        try:
            output = generate_usage_report(get_gpu_snapshot(selected_server))
            header = f"📊 GPU status on `{selected_server}`:\n```{output}```"

            extra_message = check_gpu_usage_and_alert(local_only=True, skip_alert=True)
            diag = f"\n\n🔍 *GPU diagnostic info:*\n{extra_message or 'No issues detected.'}"

            summary = header + diag
        except Exception as e:
            summary = f"❗ Error retrieving GPU info from `{selected_server}`: {str(e)}"
            logging.error(summary)

    respond(response_type="ephemeral", text=summary)

@app.action("find_free_gpu")
def handle_find_freest_gpu(ack, body, respond):
    ack()
    slack_user = body.get("user", {}).get("username", "unknown")
    logging.info(f"{slack_user} requested freest GPU (top 10)")
    respond(
        response_type="ephemeral",
        text=":loading: Loading your request. This may take a few seconds..."
    )

    def get_all_gpu_frees_on_server(server: str) -> List[Tuple[str, int, int, int]]:
        """
        Returns a list of (server, gpu_index, free_mem_MiB, util_percent)
        """
        try:
            gpu_map = get_gpu_snapshot(server)
            result = []
            for info in gpu_map.values():
                free_mem = info["mem_total"] - info["mem_used"]
                result.append((server, info["gpu_index"], free_mem, info["util"]))
            return result
        except Exception as e:
            logging.warning(f"Error checking {server}: {e}")
            return []

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(AVAILABLE_SERVERS)) as executor:
            all_results = list(executor.map(get_all_gpu_frees_on_server, AVAILABLE_SERVERS))

        flattened_results = [gpu for server_result in all_results for gpu in server_result]
        if not flattened_results:
            respond(response_type="ephemeral", text="❗ Could not retrieve GPU info from any server.")
            return

        top_10 = sorted(flattened_results, key=lambda x: x[2], reverse=True)[:10]

        message_lines = ["🎯 *Top 10 Freest GPUs (by absolute free VRAM)*:"]
        for i, (server, gpu_index, free_mem, util) in enumerate(top_10, start=1):
            message_lines.append(
                f"{i:2d}. `{server}` GPU {gpu_index} → {free_mem:>5} MiB free | Util: {util:>2}%"
            )

        respond(response_type="ephemeral", text="\n".join(message_lines))

    except Exception as e:
        logging.error(f"Error while ranking freest GPUs: {e}")
        respond(response_type="ephemeral", text=f"❗ Error occurred while ranking freest GPUs: {str(e)}")

@app.action("home_usage")
def handle_home_usage(ack, body, respond):
    ack()
    slack_user = body.get("user", {}).get("username", "unknown")
    logging.info(f"{slack_user} requested their home usage")
    try:
        # 1. Get the overall usage of the /home partition
        df_output = subprocess.check_output(["df", "-h", HOME_DIR], text=True)
        home_disk_usage = "📊 *Overall `/home` Disk Usage:*\n```" + df_output.strip() + "```"

        # 2. Try to read the most recent record from the log file
        usage_log = get_all_user_usages(scan_method="LOG")
        timestamp = usage_log.get("timestamp", "N/A")
        usage_dict = usage_log.get("usages", {})

        # 3. Map the Slack username to the system username (assuming they are the same)
        user_usage_gb = usage_dict.get(slack_user)
        if user_usage_gb is not None:
            personal_usage = f"👤 *Your `/home` Usage (`{slack_user}`):* {user_usage_gb:.2f} GB according to disk scan at `{timestamp}`."
        else:
            personal_usage = f"❗ Could not find usage record for user `{slack_user}` in the latest scan at {timestamp}."
    except Exception as e:
        logging.error(f"Error while generating home usage report for `{slack_user}`: {e}")
        respond(response_type="ephemeral", text=f"Error retrieving home usage: {str(e)}")
    respond(response_type="ephemeral", text=f"{home_disk_usage}\n\n{personal_usage}")


@app.action("all_home_usage")
def handle_all_home_usage(ack, body, respond):
    ack()
    slack_user = body.get("user", {}).get("username", "unknown")
    logging.info(f"{slack_user} requested all home usages (admin only)")
    try:
        # 1. Overall /home usage (like `df -h /home`)
        df_output = subprocess.check_output(["df", "-h", HOME_DIR], text=True)
        home_disk_usage = "📊 *Overall `/home` Disk Usage:*\n```" + df_output.strip() + "```"

        # 2. Load latest usage log
        usage_log = get_all_user_usages(scan_method="LOG")
        timestamp = usage_log.get("timestamp", "unknown")
        usage_dict = usage_log.get("usages", {})

        # 3. Format all user usages
        if not usage_dict:
            respond(response_type="ephemeral", text=f"{home_disk_usage}\n\n" + "⚠️ No usage records found.")
            return

        sorted_users = sorted(usage_dict.items(), key=lambda x: x[1], reverse=True)
        usage_lines = [f"📋 *All `/home` Usages (as of `{timestamp}`):*"]
        for user, usage in sorted_users:
            usage_lines.append(f"• `{user}`: {usage:.2f} GB")

        # 4. Combine both parts
        full_message = f"{home_disk_usage}\n\n" + "\n".join(usage_lines)
        respond(response_type="ephemeral", text=full_message)

    except Exception as e:
        logging.error(f"Error while generating full home usage report: {e}")
        respond(response_type="ephemeral", text=f"Error generating report: {str(e)}")


@app.action("recent_monitor_log")
def handle_recent_monitor_log(ack, body, respond):
    ack()
    slack_user = body.get("user", {}).get("username", "unknown")
    if slack_user not in ADMIN_USERS:
        logging.warning(f"Unauthorized log access attempt by `{slack_user}`")
        respond(response_type="ephemeral", text="❗ You are not authorized to view monitor logs.")
        return

    logging.info(f"{slack_user} requested recent monitor log entries")
    try:
        log_snippet = read_recent_log_lines(MONITOR_LOG_FILE)
        if not log_snippet:
            respond(response_type="ephemeral", text="ℹ️ Monitor log is empty or unavailable.")
            return

        respond(
            response_type="ephemeral",
            text=f"🗒️ *Most recent monitor log entries:*\n```{log_snippet}```"
        )
    except Exception as e:
        logging.error(f"Error retrieving recent monitor logs: {e}")
        respond(response_type="ephemeral", text=f"❗ Error retrieving monitor logs: {str(e)}")


@app.action("slurm_usage_report")
def handle_slurm_usage_report(ack, body, action, respond):
    ack()
    slack_user = body.get("user", {}).get("username", "unknown")
    if slack_user not in ADMIN_USERS:
        respond(response_type="ephemeral", text="❗ You are not authorized to view this report.")
        return
    period = action.get("selected_option", {}).get("value", "this_month")
    logging.info(f"{slack_user} requested Slurm usage report ({period})")
    start, end, title = _get_report_date_range(period)
    report, _ = generate_slurm_usage_report(start, end, title)
    respond(response_type="ephemeral", text=report)


@app.action("bot_state")
def handle_bot_state(ack, body, respond):
    ack()
    slack_user = body.get("user", {}).get("username", "unknown")
    if slack_user not in ADMIN_USERS:
        respond(response_type="ephemeral", text="❗ You are not authorized to view bot state.")
        return
    logging.info(f"{slack_user} requested BOT_STATE")
    read_bot_state_from_file()
    state_str = json.dumps(BOT_STATE, indent=2, default=str)
    # Truncate if too long for Slack
    if len(state_str) > 3500:
        state_str = state_str[:3500] + "\n... (truncated)"
    respond(response_type="ephemeral", text=f"🤖 *BOT_STATE:*\n```{state_str}```")


@app.action("check_schedules")
def handle_check_schedules(ack, body, respond):
    ack()
    slack_user = body.get("user", {}).get("username", "unknown")
    logging.info(f"{slack_user} requested check schedules")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [f"*⏰ Scheduled Monitor Tasks (current time: `{now_str}`):*"]
    read_scheduler_state_from_file()

    for name, task in scheduled_tasks.items():
        if not task["enabled"]:
            lines.append(f"• *{task['desc']}* → ❌ *Disabled*")
            continue

        cooldown = task.get("cool_down_interval")
        cooldown_str = f"(cool-down {cooldown})" if cooldown else ""
        schedule_desc = (
            f"(daily at {', '.join(task['times'])}) {cooldown_str}" if task["type"] == "fixed"
            else f"(every {task['interval']}) {cooldown_str}"
        )

        next_time = task.get("next_time")
        last_run = task.get("last_run_time")
        if next_time is None:
            next_time_str = "N/A"
        elif next_time <= datetime.now():
            next_time_str = "Running"
        else:
            next_time_str = next_time.strftime("%Y-%m-%d %H:%M:%S")
        last_run_str = last_run.strftime("%Y-%m-%d %H:%M:%S") if last_run else "Never"

        lines.append(
            f"• *{task['desc']}*\n"
            f"  ├─ Schedule: {schedule_desc}\n"
            f"  ├─ Next Run: `{next_time_str}`\n"
            f"  └─ Last Run: `{last_run_str}`"
        )

    respond(response_type="ephemeral", text="\n".join(lines))


@app.action("slurm_dont_track")
def handle_slurm_dont_track(ack, body, action, respond):
    ack()
    parts = action.get("value", "").split("|", 1)
    jid = parts[0]
    username = parts[1] if len(parts) > 1 else body.get("user", {}).get("username", "unknown")
    read_bot_state_from_file()
    rec = BOT_STATE["slurm_jobs"].get(jid)
    if rec:
        rec["opt_out"] = True
        persist_bot_state(["slurm_jobs"])
    logging.info(f"Slurm job `{jid}` opted out from tracking by user {username}")
    respond(
        replace_original=True,
        text=f"👌 Got it. I will not track job `{jid}`. Want to also mute trackers of new jobs for 24h?",
        blocks=[
            {"type": "section", "text": {"type": "mrkdwn", "text": f"👌 Got it. I will not track job `{jid}`. Want to also mute trackers of new jobs for 24h?"}},
            {
                "type": "actions",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "Mute for 24h"},
                        "style": "danger",
                        "action_id": "slurm_mute_24h",
                        "value": username
                    }
                ]
            }
        ]
    )


@app.action("slurm_mute_24h")
def handle_slurm_mute_24h(ack, body, action, respond):
    ack()
    username = action.get("value")
    read_bot_state_from_file()
    expiry = set_user_mute(username, "slurm_notification", timedelta(hours=24))
    persist_bot_state(["user_mutes"])
    logging.info(f"User `{username}` muted slurm notifications for 24h (until {expiry})")
    respond(replace_original=True, text=f"👌 Got it. You will not receive slurm notifications until {expiry[:16].replace('T', ' ')}.")


@app.action("slurm_status")
def handle_slurm_status(ack, body, respond):
    ack()
    respond(response_type="ephemeral", text=":loading: Fetching Slurm status...")
    slack_user = body.get("user", {}).get("username", "unknown")
    logging.info(f"{slack_user} requested Slurm status")
    try:
        jobs = parse_squeue(server=SLURM_SERVER)
        if jobs is None:
            respond(response_type="ephemeral", text="⚠️ Failed to reach the SLURM server. Please try again later.")
            return
        if not jobs:
            respond(response_type="ephemeral", text="✅ Slurm is empty. No queued or running jobs.")
            return

        scontrol_map = {}
        try:
            scontrol_map = {j["job_id"]: j for j in parse_scontrol_jobs()}
        except Exception:
            pass
        read_bot_state_from_file()
        now = datetime.now()

        by_user = defaultdict(list)
        for j in jobs:
            by_user[j["user"]].append(j)

        lines = []
        lines.append("🧮 *Per-user job counts*")
        for u in sorted(by_user.keys()):
            states = defaultdict(int)
            for j in by_user[u]:
                states[j["state"]] += 1
            summary = ", ".join(f"{k}:{v}" for k, v in sorted(states.items()))
            lines.append(f"• `{u}` — {len(by_user[u])} job(s) [{summary}]")
        lines.append("")
        lines.append("📋 *Current squeue*")
        lines.append("```")
        lines.append(f"{'JOBID':<8} {'USER':<10} {'STATE':<10} {'NODE':<10} {'GPU':>3} {'CPU':>4} {'MEM':>8} {'TIME':>10}  NAME")
        lines.append("-" * 85)
        for j in jobs[:200]:
            sc = scontrol_map.get(j["id"], {})
            num_cpus = sc.get("num_cpus", 0)
            mem_mb = sc.get("mem_mb", 0)
            mem_str = f"{mem_mb}M" if mem_mb else "-"
            node = j.get("node_list", "") or "-"
            tracked = BOT_STATE["slurm_jobs"].get(j["id"], {})
            if j["state"] == "RUNNING" and tracked.get("running_time"):
                time_str = _fmt_duration(tracked["running_time"], now)
            elif tracked.get("queued_time"):
                time_str = f"w {_fmt_duration(tracked['queued_time'], now)}"
            else:
                time_str = "-"
            lines.append(
                f"{j['id']:<8} {j['user']:<10} {j['state']:<10} {node:<10} {j.get('num_gpus', 0):>3} {num_cpus:>4} {mem_str:>8} {time_str:>10}  {j['name']}"
            )
        if len(jobs) > 200:
            lines.append(f"... ({len(jobs) - 200} more)")
        lines.append("```")
        respond(response_type="ephemeral", text="\n".join(lines))
    except Exception as e:
        logging.error(f"Slurm status error: {e}")
        respond(response_type="ephemeral", text=f"❗ Error retrieving Slurm status: {str(e)}")


@app.action("slurm_history")
def handle_slurm_history(ack, body, respond):
    ack()
    slack_user = body.get("user", {}).get("username", "unknown")
    logging.info(f"{slack_user} requested Slurm job history")
    respond(
        response_type="ephemeral",
        blocks=[
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": "*Which job history would you like to see?*"}
            },
            {
                "type": "actions",
                "block_id": "slurm_history_selection",
                "elements": [
                    {"type": "button", "text": {"type": "plain_text", "text": "My Slurm History"}, "action_id": "slurm_history_mine", "value": "mine"},
                    {"type": "button", "text": {"type": "plain_text", "text": "All Slurm History"}, "action_id": "slurm_history_all", "value": "all"},
                ]
            }
        ]
    )


@app.action(re.compile(r"slurm_history_(mine|all)"))
def handle_slurm_history_view(ack, body, action, respond):
    ack()
    mine_only = action.get("value") == "mine"
    slack_user = body.get("user", {}).get("username", "unknown")
    respond(replace_original=True, text=":loading: Fetching job history...")
    logging.info(f"{slack_user} requested Slurm job history ({'mine' if mine_only else 'all'})")
    try:
        entries = []
        with open(SLURM_USAGE_LOG_FILE, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entries.append(json.loads(line))
    except FileNotFoundError:
        respond(response_type="ephemeral", text="No job history found yet.")
        return

    if mine_only:
        entries = [e for e in entries if e.get("user") == slack_user]

    entries.sort(key=lambda e: e.get("end_time", ""), reverse=True)
    entries = entries[:25]

    label = "Mine" if mine_only else "All"
    lines = [f"📜 *Slurm Job History — {label} (last 25 finished jobs)*", ""]
    lines.append("```")
    lines.append(f"{'JOBID':<8} {'USER':<10} {'NAME':<16} {'NODE':<10} {'GPU':>3} {'CPU':>4} {'MEM':>8} {'WAIT':>7} {'RUN':>7}  ENDED")
    lines.append("-" * 100)
    for e in entries:
        mem_mb = e.get("mem_mb", 0)
        mem_str = f"{mem_mb}M" if mem_mb else "-"
        wait_h = e.get("wait_duration_hours", 0)
        run_h = e.get("run_duration_hours", 0)
        wait_str = f"{wait_h:.1f}h" if wait_h >= 1 else f"{wait_h * 60:.0f}m"
        run_str = f"{run_h:.1f}h" if run_h >= 1 else f"{run_h * 60:.0f}m"
        end_str = e.get("end_time", "")[:16].replace("T", " ")
        name = e.get("job_name", "")[:15]
        node = e.get("node_list", "") or "-"
        lines.append(
            f"{e.get('job_id', '?'):<8} {e.get('user', '?'):<10} {name:<16} {node:<10} {e.get('num_gpus', 0):>3} {e.get('num_cpus', 0):>4} {mem_str:>8} {wait_str:>7} {run_str:>7}  {end_str}"
        )
    lines.append("```")
    respond(response_type="ephemeral", text="\n".join(lines))


@app.action("gif_reply_mute_self")
def handle_gif_reply_mute_self(ack, body, respond):
    ack()
    user = body.get("user", {}).get("username", "unknown")
    expiry = set_user_mute(user, "gif_reply", timedelta(hours=24))
    persist_bot_state(["user_mutes"])
    respond(response_type="ephemeral", text=f"GIF replies muted for you until {expiry[:16].replace('T', ' ')}.")


@app.action("gif_reply_toggle_channel")
def handle_gif_reply_toggle_channel(ack, body, respond):
    ack()
    user = body.get("user", {}).get("username", "unknown")
    if user not in ADMIN_USERS:
        respond(response_type="ephemeral", text="Admins only.")
        return
    channel_id = body.get("channel", {}).get("id", "")
    if not channel_id:
        respond(response_type="ephemeral", text="Could not determine channel id.")
        return
    overrides = BOT_STATE["gif_reply"]["channel_overrides"]
    currently_on = _gif_reply_channel_enabled(channel_id)
    overrides[channel_id] = not currently_on
    persist_bot_state(["gif_reply"])
    state = "enabled" if overrides[channel_id] else "disabled"
    respond(response_type="ephemeral", text=f"GIF reply {state} for this channel.")


@app.action("paper_curator_run")
def handle_paper_curator_run(ack, body, respond):
    ack()
    user = body.get("user", {}).get("username", "unknown")
    if user not in ADMIN_USERS:
        respond(response_type="ephemeral", text="Admins only.")
        return
    respond(response_type="ephemeral",
            text="Running paper curator — preview will be DM'd to you.")
    import threading

    def _bg():
        try:
            from paper_curator.curator import run_curation
            run_curation(dry_run=False, preview_dm=f"@{user}")
        except Exception as e:
            logging.exception(f"manual paper_curator failed: {e}")
            try:
                app.client.chat_postMessage(channel=f"@{user}",
                                            text=f"paper_curator failed: {e}")
            except Exception:
                pass

    threading.Thread(target=_bg, daemon=True).start()


@app.action("link_inbox_switch")
def handle_link_inbox_switch(ack, body, action, client):
    link_inbox.on_switch(ack, body, action, client)


@app.action("link_inbox_post_now")
def handle_link_inbox_post_now(ack, body, action, client):
    link_inbox.on_post_now(ack, body, action, client)


@app.action("link_inbox_cancel")
def handle_link_inbox_cancel(ack, body, action, client):
    link_inbox.on_cancel(ack, body, action, client)


# Socket Mode watchdog. The builtin slack_sdk client wedged twice in Dec 2026
# (every reconnect died with BrokenPipeError within a millisecond, for days)
# and never recovered on its own; only a process restart fixed it. We now use
# the websocket-client backend, and as a backstop the slack_bot worker exits
# if it has been disconnected this long, so supervise_workers restarts it and
# DMs about the death.
SLACK_SOCKET_CHECK_INTERVAL = 15  # seconds
SLACK_SOCKET_WARN_AFTER = timedelta(minutes=2)
SLACK_SOCKET_RESTART_AFTER = timedelta(minutes=10)


def start_slack_bot() -> None:
    handler = SocketModeHandler(app, SLACK_APP_TOKEN)
    handler.connect()
    logging.info("⚡️ Bolt app is running (websocket-client Socket Mode)")

    down_since: Optional[datetime] = None
    warned = False
    while True:
        time.sleep(SLACK_SOCKET_CHECK_INTERVAL)
        now = datetime.now()
        if handler.client.is_connected():
            if down_since is not None and warned:
                logging.info(f"Slack Socket Mode reconnected after "
                             f"{str(now - down_since).split('.')[0]} down")
            down_since, warned = None, False
            continue
        if down_since is None:
            down_since = now
            continue
        down = now - down_since
        if down >= SLACK_SOCKET_RESTART_AFTER:
            logging.error(f"Slack Socket Mode disconnected for "
                          f"{str(down).split('.')[0]}; exiting so the supervisor "
                          f"restarts the slack_bot worker")
            logging.shutdown()
            os._exit(1)
        if down >= SLACK_SOCKET_WARN_AFTER and not warned:
            logging.warning(f"Slack Socket Mode disconnected for "
                            f"{str(down).split('.')[0]}; Slack events "
                            f"(messages, buttons, /food-bot) are not arriving")
            warned = True

# A worker can die without taking the other down (e.g. SIGBUS when an NFS
# server backing mmap'd model weights goes away — sushi rebooting killed the
# scheduler on 2026-09-23 while the Slack process kept logging, so the bot
# looked alive but posted nothing for hours). The parent supervises both and
# restarts any that exit, backing off if one keeps crashing on startup.
WORKER_CHECK_INTERVAL = 30  # seconds
WORKER_STABLE_RUNTIME = timedelta(hours=1)  # lived this long -> reset backoff
WORKER_MAX_BACKOFF = timedelta(minutes=30)


def supervise_workers(workers: Dict[str, Callable[[], None]]) -> None:
    procs: Dict[str, Process] = {}
    started: Dict[str, datetime] = {}
    failures: Dict[str, int] = defaultdict(int)
    restart_at: Dict[str, datetime] = {}

    def _start(name: str) -> None:
        p = Process(target=workers[name], name=name)
        p.start()
        procs[name] = p
        started[name] = datetime.now()
        logging.info(f"Started worker `{name}` (pid {p.pid})")

    for name in workers:
        _start(name)

    while True:
        time.sleep(WORKER_CHECK_INTERVAL)
        now = datetime.now()
        for name, p in procs.items():
            if p.is_alive():
                continue
            if name not in restart_at:
                code = p.exitcode
                how = f"signal {-code}" if code is not None and code < 0 else f"exit code {code}"
                if now - started[name] >= WORKER_STABLE_RUNTIME:
                    failures[name] = 0
                failures[name] += 1
                delay = min(timedelta(seconds=WORKER_CHECK_INTERVAL) * 2 ** (failures[name] - 1),
                            WORKER_MAX_BACKOFF)
                restart_at[name] = now + delay
                logging.error(f"Worker `{name}` (pid {p.pid}) died with {how}; "
                              f"restarting in {delay}")
                try:
                    send_slack_alert(
                        f":rotating_light: bot worker `{name}` died with {how} "
                        f"(uptime {str(now - started[name]).split('.')[0]}); restarting in {delay}.",
                        "@jurgens", notify_admin=False)
                except Exception as e:
                    logging.error(f"Could not alert about dead worker `{name}`: {e}")
            if now >= restart_at[name]:
                del restart_at[name]
                _start(name)


if __name__ == "__main__":
    warm_up_ssh_connections([*AVAILABLE_SERVERS, SLURM_SERVER])
    supervise_workers({
        "slack_bot": start_slack_bot,
        "scheduler": start_monitor_scheduler,
    })
