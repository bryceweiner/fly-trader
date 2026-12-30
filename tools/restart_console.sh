#!/usr/bin/env bash
# Safely restart the local fly-trader console from a host terminal.
# Finds the running `fly-trader ui` process on the target port, sends SIGTERM for a
# graceful shutdown (draining any in-flight orders and releasing the runner lock),
# waits until it exits, then starts a fresh console detached under logs/console.log.
#
# Usage:
#   ./tools/restart_console.sh [--port 8501] [--wait 60] [--restart-feeds | --restart-all | --no-feeds] [--allow-proxy] [--force-unsafe-restart]
set -euo pipefail

PORT=8501
WAIT_S=60
ALLOW_PROXY=0
ENSURE_FEEDS=1
RESTART_MODE="default"
FORCE_UNSAFE=0

validate_int() {
  local name="$1" val="$2" lo="$3" hi="$4"
  if ! [[ "$val" =~ ^[0-9]+$ ]] || (( val < lo || val > hi )); then
    echo "Invalid $name value: '$val' (expected integer in $lo..$hi)" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)
      [[ $# -ge 2 ]] || { echo "Missing value for --port" >&2; exit 2; }
      validate_int --port "$2" 1 65535
      PORT="$2"; shift 2 ;;
    --wait)
      [[ $# -ge 2 ]] || { echo "Missing value for --wait" >&2; exit 2; }
      validate_int --wait "$2" 1 3600
      WAIT_S="$2"; shift 2 ;;
    --no-feeds) ENSURE_FEEDS=0; shift ;;
    --restart-feeds) ENSURE_FEEDS=1; RESTART_MODE="feeds"; shift ;;
    --restart-all) ENSURE_FEEDS=1; RESTART_MODE="all"; shift ;;
    --allow-proxy) ALLOW_PROXY=1; shift ;;
    --force-unsafe-restart) FORCE_UNSAFE=1; shift ;;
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

cd "$REPO_ROOT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
# Force native arm64 on Apple Silicon so running from a Rosetta (x86_64) terminal tab
# never launches universal2 Python in x86_64 mode against arm64 .venv/libpq binaries.
LAUNCH=("$REPO_ROOT/.venv/bin/fly-trader" ui --port "$PORT")
PY=("$REPO_ROOT/.venv/bin/python")
if [[ "$(uname -s)" == "Darwin" && "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" == "1" ]]; then
  LAUNCH=(arch -arm64 "${LAUNCH[@]}")
  PY=(arch -arm64 "${PY[@]}")
fi

# AGENTS.md: check all workers for open live positions within 60 minutes of exit (or unknown/in-flight state)
# BEFORE stopping the old console or any external workers.
if [[ "$FORCE_UNSAFE" -eq 0 ]]; then
  if ! "${PY[@]}" - <<'PY'
import json
import sys
from fly_trader.ops.safety_check import positions_near_exit

chk = positions_near_exit(workers=None)
if not chk.get("safe") or chk.get("unknown_state"):
    print("Refusing console restart: open positions within 60m of exit, in-flight orders, or unknown state:", file=sys.stderr)
    print(json.dumps(chk, indent=2, default=str), file=sys.stderr)
    print("Pass --force-unsafe-restart only with explicit operator approval.", file=sys.stderr)
    raise SystemExit(1)
PY
  then
    exit 1
  fi
else
  echo "WARNING: --force-unsafe-restart specified; bypassing pre-flight 60-minute open-position safety check." >&2
fi

# Collect running console PIDs owned by the current user matching exact `fly-trader ui` / `fly_trader ui`
# argv tokens on this port.
find_pids() {
  local my_uid pids=()
  my_uid="$(id -u)"
  local p cmd
  while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    p="${line%% *}"
    cmd="${line#* }"
    [[ -z "$p" || "$p" == "$$" ]] && continue
    if [[ "$cmd" =~ (^|[[:space:]/])(fly-trader|fly_trader)[[:space:]]+ui([[:space:]]|$) ]]; then
      if [[ "$cmd" =~ --port[[:space:]=]${PORT}([[:space:]]|$) || ( "$PORT" == "8501" && "$cmd" != *"--port"* ) ]]; then
        pids+=("$p")
      fi
    fi
  done < <(ps -u "$my_uid" -o pid=,command= | sed 's/^[[:space:]]*//')

  if command -v lsof >/dev/null 2>&1; then
    while IFS= read -r p; do
      [[ -z "$p" || "$p" == "$$" ]] && continue
      cmd="$(ps -u "$my_uid" -p "$p" -o command= 2>/dev/null || true)"
      if [[ "$cmd" =~ (^|[[:space:]/])(fly-trader|fly_trader)[[:space:]]+ui([[:space:]]|$) ]]; then
        pids+=("$p")
      fi
    done < <(lsof -a -u "$my_uid" -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true)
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

COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

# Migrate any external CLI workers into the console BEFORE starting it, so the
# console autostarts every enabled worker cleanly inside as a supervised thread
# with zero race conditions or duplicate-worker errors.
if [[ "$ENSURE_FEEDS" -eq 1 ]]; then
  FEED_NAMES=()
  if grep -qiE '^HL_ENABLED=(1|true|yes|on)[[:space:]]*$' "$REPO_ROOT/.env" 2>/dev/null; then
    FEED_NAMES+=(hl_engine)
  fi
  if grep -qiE '^PERPS_ENABLED=(1|true|yes|on)[[:space:]]*$' "$REPO_ROOT/.env" 2>/dev/null; then
    FEED_NAMES+=(hl_engine)
  fi
  WAIT_S="$WAIT_S" \
  "${PY[@]}" - "$RESTART_MODE" ${FEED_NAMES[@]+"${FEED_NAMES[@]}"} <<'PY'
import inspect
import json
import os
import sys
from fly_trader.db.connection import transaction
from fly_trader.ops import procs

mode = sys.argv[1]
wait_s = float(os.environ.get("WAIT_S", "60"))
feeds = list(dict.fromkeys(sys.argv[2:]))
restart_all_ext = mode == "all"
feed_workers = ["pumpstream", "rh_stream", "ely_stream", "hl_engine", "hl_spot_stream"]
if restart_all_ext:
    check_names = list(procs.WORKERS)
elif mode == "feeds":
    check_names = list(dict.fromkeys([*feeds, *feed_workers]))
else:
    check_names = list(feeds)

trading_workers = getattr(procs, "TRADING_WORKERS", frozenset())
stop_params = inspect.signature(procs.stop).parameters
stopped = []
systemd_workers = set()
for w in check_names:
    a = procs.alive(w)
    if a is None:
        continue
    if a.get("started_by") == "systemd":
        systemd_workers.add(w)
        print(f"Skipping systemd-managed {w} (pid {a.get('pid')}); managed outside console.")
        continue
    is_trading = w in trading_workers
    worker_grace = max(wait_s, 120.0) if is_trading else wait_s
    if "allow_sigkill" in stop_params and "grace_s" in stop_params:
        ok_stop = procs.stop(w, grace_s=worker_grace, allow_sigkill=not is_trading)
    else:
        ok_stop = procs.stop(w)
    if ok_stop:
        stopped.append(w)
        print(f"Stopped external {w} (pid {a.get('pid')}) so the console hosts it inside.")
    elif procs.alive(w) is not None:
        print(
            f"Timed out after {worker_grace:.0f}s waiting for external {w} (pid {a.get('pid')}) to exit; "
            "refusing SIGKILL to protect in-flight orders.",
            file=sys.stderr,
        )
        raise SystemExit(1)

enable = [w for w in dict.fromkeys([*feeds, *stopped]) if w not in systemd_workers]
with transaction() as conn:
    r = conn.execute("SELECT value FROM ui_settings WHERE key = 'autostart'").fetchone()
    val = r["value"] if r and isinstance(r["value"], dict) else json.loads((r["value"] if r else "{}") or "{}")
    changed = False
    for k in [k for k in val if k.startswith("kalshi_")]:
        del val[k]
        changed = True
        print(f"Removed deprecated {k} from autostart.")
    for w in enable:
        if not val.get(w):
            val[w] = True
            changed = True
    if changed or (r is None and enable):
        conn.execute(
            "INSERT INTO ui_settings (key, value) VALUES ('autostart', %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
            (json.dumps(val),),
        )
PY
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
