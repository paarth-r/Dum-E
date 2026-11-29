#!/usr/bin/env bash
# Drive the arm on a Bluetooth-less host (the Jetson) with the Xbox pad paired to this Mac.
#
#   scripts/jetson-teleop.sh                         # sauron@sauron-desktop.local, dume run
#   scripts/jetson-teleop.sh --dry-run               # extra args go to `dume run` on the Jetson
#   DUME_HOST=me@other.local scripts/jetson-teleop.sh
#
# Starts `dume pad-send` here in the background (log: ~/.dume/pad-send.log), then opens an
# interactive SSH session running `dume run --remote-pad` there, so q / digits / space still
# work from this terminal. The sender stops when the SSH session ends.
set -euo pipefail

TARGET="${DUME_HOST:-sauron@sauron-desktop.local}"
HOST="${TARGET#*@}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$HOME/.dume/pad-send.log"
mkdir -p "$HOME/.dume"

"$REPO/.venv/bin/dume" pad-send "$HOST" >"$LOG" 2>&1 &
SENDER=$!
trap 'kill "$SENDER" 2>/dev/null || true' EXIT
sleep 1
if ! kill -0 "$SENDER" 2>/dev/null; then
    echo "pad-send exited early:" >&2
    cat "$LOG" >&2
    exit 1
fi
echo "Pad sender running (pid $SENDER, log $LOG)."

ssh -t "$TARGET" "~/.local/bin/dume run --remote-pad $*"
