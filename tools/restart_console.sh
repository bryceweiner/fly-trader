#!/usr/bin/env bash
# Safely restart the local fly-trader console from a host terminal.
# Finds the running `fly-trader ui` process on the target port, sends SIGTERM for a
# graceful shutdown (draining any in-flight orders and releasing the runner lock),
# waits until it exits, then starts a fresh console detached under logs/console.log.
#
# Usage:
#   ./tools/restart_console.sh [--port 8501] [--wait 60]
set -euo pipefail

PORT=8501
WAIT_S=60
ALLOW_PROXY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --wait) WAIT_S="$2"; shift 2 ;;
    --allow-proxy) ALLOW_PROXY=1; shift ;;
    -h|--help)
      sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ "$ALLOW_PROXY" -eq 0 && -n "${HTTP_PROXY:-}${HTTPS_PROXY:-}${ALL_PROXY:-}${http_proxy:-}${https_proxy:-}${all_proxy:-}" ]]; then
  echo "Refusing to start live console with proxy env vars set (run from your host terminal, or pass --allow-proxy)." >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG_FILE="$REPO_ROOT/logs/console.log"
mkdir -p "$REPO_ROOT/logs"

# Collect running console PIDs matching `fly-trader ui` / `fly_trader ui` on this port,
# plus any process listening on $PORT whose command contains fly[-_]trader.
find_pids() {
  local pids=()
  local p cmd
  while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    p="${line%% *}"
    cmd="${line#* }"
    [[ -z "$p" || "$p" == "$$" ]] && continue
    if [[ "$cmd" == *"fly-trader ui"* || "$cmd" == *"fly_trader ui"* ]]; then
      if [[ "$cmd" == *"--port $PORT"* || "$cmd" == *"--port=$PORT"* || ( "$PORT" == "8501" && "$cmd" != *"--port"* ) ]]; then
        pids+=("$p")
      fi
    fi
  done < <(ps -eo pid=,command= | sed 's/^[[:space:]]*//')

  if command -v lsof >/dev/null 2>&1; then
    while IFS= read -r p; do
      [[ -z "$p" || "$p" == "$$" ]] && continue
      cmd="$(ps -p "$p" -o command= 2>/dev/null || true)"
      if [[ "$cmd" == *"fly-trader"* || "$cmd" == *"fly_trader"* ]]; then
        pids+=("$p")
      fi
    done < <(lsof -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true)
  fi

  if [[ ${#pids[@]} -gt 0 ]]; then
    printf '%s\n' "${pids[@]}" | sort -u
  fi
}

PIDS=()
while IFS= read -r p; do
  [[ -n "$p" ]] && PIDS+=("$p")
done < <(find_pids)

if [[ ${#PIDS[@]} -gt 0 ]]; then
  echo "Stopping fly-trader console (port $PORT): PID(s) ${PIDS[*]}"
  kill -TERM "${PIDS[@]}" 2>/dev/null || true
  deadline=$((SECONDS + WAIT_S))
  while true; do
    alive=()
    for p in "${PIDS[@]}"; do
      if kill -0 "$p" 2>/dev/null; then
        alive+=("$p")
      fi
    done
    if [[ ${#alive[@]} -eq 0 ]]; then
      echo "Old console exited cleanly."
      break
    fi
    if (( SECONDS >= deadline )); then
      echo "Timed out after ${WAIT_S}s waiting for PID(s) ${alive[*]} to exit; refusing SIGKILL to protect in-flight orders." >&2
      exit 1
    fi
    sleep 1
  done
else
  echo "No running fly-trader console found on port $PORT; starting fresh."
fi

cd "$REPO_ROOT"
COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
# Force native arm64 on Apple Silicon so running from a Rosetta (x86_64) terminal tab
# never launches universal2 Python in x86_64 mode against arm64 .venv/libpq binaries.
LAUNCH=("$REPO_ROOT/.venv/bin/fly-trader" ui --port "$PORT")
if [[ "$(uname -s)" == "Darwin" && "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" == "1" ]]; then
  LAUNCH=(arch -arm64 "${LAUNCH[@]}")
fi
nohup "${LAUNCH[@]}" > "$LOG_FILE" 2>&1 < /dev/null &
NEW_PID=$!

sleep 2
if ! kill -0 "$NEW_PID" 2>/dev/null; then
  echo "Console failed to stay running (PID $NEW_PID exited). Tail of $LOG_FILE:" >&2
  tail -n 25 "$LOG_FILE" >&2 || true
  exit 1
fi

echo "Console started: PID $NEW_PID on port $PORT (commit $COMMIT)"
echo "Log: $LOG_FILE"
