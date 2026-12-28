#!/bin/sh
# From the Mac: copy the relay's transfer day files (RELAY_TRANSFERS_DIR on the relay server) into data/corpus/transfers/.
# Read-only on the server; run it at least every RELAY_TRANSFERS_KEEP_DAYS days (the relay deletes older files).
#
#   RELAY_SSH=<login>@<relay host> sh stream_relay/pull_transfers.sh
set -eu
umask 077
: "${RELAY_SSH:?set RELAY_SSH=<login>@<relay host>}"
case "$RELAY_SSH" in
  -*) echo "RELAY_SSH must not start with '-'" >&2; exit 2 ;;
esac
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$HERE/data/corpus/transfers"
rsync -a -e "ssh -o StrictHostKeyChecking=yes" --include 'transfers-*.jsonl.gz' --exclude '*' -- "$RELAY_SSH:/var/lib/fly-stream-relay/transfers/" "$HERE/data/corpus/transfers/"
ls -la "$HERE/data/corpus/transfers" | tail -5
