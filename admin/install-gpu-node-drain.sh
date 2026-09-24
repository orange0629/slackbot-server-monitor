#!/bin/bash
# Install admin/gpu-node-drain and its sudoers rule so the slackbot can drain
# and resume Slurm GPU nodes whose GPUs are stuck in the nvidia-smi ERR state.
#
# Run as the user the bot runs as (NOT as root) on the Slurm controller host:
#   admin/install-gpu-node-drain.sh
# It asks for your sudo password for the install steps, then checks that the
# passwordless rule works. It never drains or resumes a node. Safe to re-run.
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/gpu-node-drain"
DEST=/usr/local/sbin/gpu-node-drain
SUDOERS=/etc/sudoers.d/slackbot-gpu-drain
RUN_AS=slurm
BOT_USER=$(id -un)

step() { printf '\n== %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" -ne 0 ] || die "run this as the bot user ($(logname 2>/dev/null || echo 'e.g. jurgens')), not as root; it uses sudo where needed"
[ -f "$SRC" ] || die "can't find $SRC"
bash -n "$SRC" || die "$SRC has a syntax error"

step "1/3 Installing $DEST (root-owned, 0755)"
if [ -f "$DEST" ] && cmp -s "$SRC" "$DEST"; then
    echo "already up to date"
else
    sudo install -o root -g root -m 0755 "$SRC" "$DEST"
    echo "installed"
fi

step "2/3 Installing sudoers rule $SUDOERS"
rule="$BOT_USER ALL=($RUN_AS) NOPASSWD: $DEST"
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
printf '# Lets the slackbot drain/resume Slurm GPU nodes; see %s\n%s\n' "$SRC" "$rule" > "$tmp"
if sudo test -f "$SUDOERS" && sudo cmp -s "$tmp" "$SUDOERS"; then
    echo "already up to date"
else
    sudo visudo -cf "$tmp" >/dev/null || die "generated sudoers rule failed visudo check: $rule"
    sudo install -o root -g root -m 0440 "$tmp" "$SUDOERS"
    sudo visudo -c >/dev/null || { sudo rm -f "$SUDOERS"; die "sudoers failed validation after install; removed $SUDOERS"; }
    echo "installed: $rule"
fi
if sudo test -e /etc/sudoers.d/ansible; then
    echo "NOTE: /etc/sudoers.d/ansible exists, so Ansible touches sudo on this host. Ansible normally leaves other"
    echo "      files alone, but if its playbook purges /etc/sudoers.d, add this rule there too."
fi

step "3/3 Checking the passwordless rule (allowlist must reject curry; Slurm is not touched)"
sudo -k  # drop the cached password so this proves NOPASSWD, not a recent login
set +e
out=$(sudo -n -u "$RUN_AS" "$DEST" drain curry 2>&1); rc=$?
set -e
echo "$out"
[ $rc -eq 2 ] && [[ $out == *"not in the allowlist"* ]] || die "expected an allowlist rejection (exit 2), got exit $rc; is the sudoers rule passwordless?"

printf '\nAll done. Restart the bot so it picks up the GPU ERR check:\n  pkill -f "^python main.py$"   (then relaunch as usual)\n'
