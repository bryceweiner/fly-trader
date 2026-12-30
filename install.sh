#!/usr/bin/env bash
# fly-trader in one command (Linux, macOS, and Windows under WSL 2; docs/SETUP_GUIDE.md covers every signup and option):
# the API keys into .env, optional Robinhood Chain / Elysium opt-in, an NVIDIA GPU when Docker can reach one, the build
# and first start, the bot wallet(s), and the dashboard. Run it again any time: it keeps existing keys, wallets, and data.
set -euo pipefail
umask 077
cd "$(dirname "$0")"

URL="http://localhost:8501"
CUDA_FILES="docker-compose.yml:docker-compose.cuda.yml"
CLONE="cd ~ && git clone -b distribution https://github.com/bryceweiner/fly-trader.git && cd fly-trader && ./install.sh"

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31mfly-trader install: %s\033[0m\n' "$*" >&2; exit 1; }

_INSTALL_TMPS=()
_cleanup_tmps() {
  local f
  for f in "${_INSTALL_TMPS[@]+"${_INSTALL_TMPS[@]}"}"; do
    [ -n "$f" ] && rm -f "$f"
  done
}
trap _cleanup_tmps EXIT

# When a container is running with .env bind-mounted as a single file, rewrite in place (preserving inode) WITHOUT
# pre-truncating on open (dd conv=notrunc + exact-size truncate) so an interruption never leaves .env at 0 bytes;
# otherwise use atomic same-filesystem rename (mv). Supports optional leading 'export ' prefixes.
_env_is_bind_mounted() {
  [ -f .env ] || return 1
  if [ "${_ENV_INPLACE:-0}" = "1" ]; then
    return 0
  fi
  command -v docker >/dev/null 2>&1 && [ -n "$(docker compose ps -q --status running fly 2>/dev/null || true)" ]
}
_env_truncate_to() {
  local target=$1 sz=$2
  if command -v truncate >/dev/null 2>&1; then
    truncate -s "$sz" "$target"
  elif command -v python3 >/dev/null 2>&1; then
    python3 -c 'import os,sys; os.truncate(sys.argv[1], int(sys.argv[2]))' "$target" "$sz"
  elif command -v perl >/dev/null 2>&1; then
    perl -e 'truncate($ARGV[0], $ARGV[1]) or die $!' "$target" "$sz"
  else
    dd if="$target" of="${target}.trunc.tmp" bs=1 count="$sz" 2>/dev/null && mv -f "${target}.trunc.tmp" "$target"
  fi
}
_env_write_file() {
  local tmp=$1 sz
  chmod 600 "$tmp" 2>/dev/null || true
  if _env_is_bind_mounted; then
    sz=$(wc -c < "$tmp" | tr -d '[:space:]')
    dd if="$tmp" of=.env conv=notrunc bs=65536 2>/dev/null
    _env_truncate_to .env "$sz"
    rm -f "$tmp"
  else
    mv -f "$tmp" .env
  fi
  chmod 600 .env 2>/dev/null || true
}
env_get() {
  K="$1" awk '
    BEGIN { k = ENVIRON["K"] "=" }
    {
      line = $0
      sub(/^[[:space:]]*export[[:space:]]+/, "", line)
      if (index(line, k) == 1) { val = substr(line, length(k) + 1); found = 1 }
    }
    END { if (found) print val }
  ' .env
}
env_set() {
  local tmp; tmp=$(mktemp ./.env.tmp.XXXXXX)
  _INSTALL_TMPS+=("$tmp")
  K="$1" V="$2" awk '
    BEGIN { k = ENVIRON["K"]; v = ENVIRON["V"] }
    {
      line = $0
      prefix = ""
      if (match(line, /^[[:space:]]*export[[:space:]]+/)) {
        prefix = substr(line, 1, RLENGTH)
        line = substr(line, RLENGTH + 1)
      }
      if (index(line, k "=") == 1) {
        if (!done) print prefix k "=" v
        done = 1
        next
      }
      print $0
    }
    END { if (!done) print k "=" v }
  ' .env >"$tmp"
  _env_write_file "$tmp"
}
env_remove_empty() {
  local tmp; tmp=$(mktemp ./.env.tmp.XXXXXX)
  _INSTALL_TMPS+=("$tmp")
  K="$1" awk '
    BEGIN { k = ENVIRON["K"] }
    {
      line = $0
      sub(/^[[:space:]]*export[[:space:]]+/, "", line)
      if (index(line, k "=") == 1 && substr(line, length(k) + 2) ~ /^[[:space:]]*$/) { next }
      print $0
    }
  ' .env >"$tmp"
  _env_write_file "$tmp"
}

# --------------------------------------------------------------------------------------------- where, and Docker
WSL=0
if grep -qi microsoft /proc/sys/kernel/osrelease 2>/dev/null; then
  WSL=1
  case "$PWD" in
    /mnt/[a-zA-Z]/*) die "this folder is on a Windows drive ($PWD), which Docker reads slowly. Clone it inside Ubuntu instead:
  $CLONE" ;;
  esac
fi

UNAME_S=$(uname -s 2>/dev/null || echo "")
if [ "$UNAME_S" = "Darwin" ]; then
  DOCKER_URL="https://www.docker.com/products/docker-desktop/"
  DOCKER_EXTRA="Alternative on macOS: https://orbstack.dev"
  GIT_CMD="xcode-select --install"
elif [ "$WSL" = 1 ]; then
  DOCKER_URL="https://www.docker.com/products/docker-desktop/"
  DOCKER_EXTRA="After installing, open Docker Desktop > Settings > Resources > WSL integration > turn on Ubuntu > Apply & restart"
  GIT_CMD="sudo apt-get update && sudo apt-get install -y git"
else
  DOCKER_URL="https://docs.docker.com/engine/install/"
  DOCKER_EXTRA="After installing, add your user to the docker group or start the docker service"
  GIT_CMD="sudo apt-get update && sudo apt-get install -y git"
fi

MISSING_LINES=""
FIRST_URL=""
add_missing() {
  local label=$1 url=$2 hint=$3
  MISSING_LINES="${MISSING_LINES}\n  [MISSING] ${label}\n            Download: ${url}\n            ${hint}\n"
  [ -n "$FIRST_URL" ] || FIRST_URL="$url"
}

command -v curl >/dev/null 2>&1 || add_missing "curl" "https://curl.se/download.html" "Install via your package manager (e.g. sudo apt-get install -y curl)"
command -v git >/dev/null 2>&1 || add_missing "Git" "https://git-scm.com/downloads" "Install with: ${GIT_CMD}"
if ! command -v docker >/dev/null 2>&1; then
  add_missing "Docker" "$DOCKER_URL" "$DOCKER_EXTRA"
else
  docker compose version >/dev/null 2>&1 || add_missing "Docker Compose v2" "https://docs.docker.com/compose/install/" "Update Docker Desktop or install the docker-compose-plugin package"
  docker info >/dev/null 2>&1 || add_missing "Docker daemon (not running)" "$DOCKER_URL" "$DOCKER_EXTRA"
fi

if [ -n "$MISSING_LINES" ]; then
  printf '\n\033[1;31m========================================================================\033[0m\n' >&2
  printf '\033[1;31m  REQUIRED SOFTWARE IS MISSING — INSTALL IT BEFORE CONTINUING\033[0m\n' >&2
  printf '\033[1;31m========================================================================\033[0m\n' >&2
  printf '%b\n' "$MISSING_LINES" >&2
  if [ -t 0 ] && [ -n "$FIRST_URL" ]; then
    printf 'Open %s in your browser now? [Y/n] ' "$FIRST_URL" >&2
    read -r _open_ans || _open_ans=""
    case "$_open_ans" in
      [nN]*) ;;
      *)
        if [ "$WSL" = 1 ]; then explorer.exe "$FIRST_URL" >/dev/null 2>&1 || true
        elif command -v open >/dev/null 2>&1; then open "$FIRST_URL" >/dev/null 2>&1 || true
        elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$FIRST_URL" >/dev/null 2>&1 || true
        fi ;;
    esac
  fi
  die "install the required software above, then run ./install.sh again"
fi

grep -q $'\r' docker/entrypoint.sh docker/bootstrap.sh && die "docker/*.sh have Windows line endings and the container would not start. Clone again inside Ubuntu (or with Linux's git):
  $CLONE"

# ----------------------------------------------------------------------------------------------- the API keys
[ -f .env ] || { cp .env.example .env; chmod 600 .env; echo "created .env from .env.example"; }

# 200: accepted; 401/403: refused; anything else (offline, rate-limited, an outage): not judged.
# Pass credentials via curl -K - on stdin so API keys never appear in process argv / ps output.
_curl_escape() {
  local s=$1
  s=${s//\\/\\\\}
  s=${s//\"/\\\"}
  printf '%s' "$s"
}
helius_status() {
  local k; k=$(_curl_escape "$1")
  printf 'url = "https://mainnet.helius-rpc.com/?api-key=%s"\nheader = "Content-Type: application/json"\n' "$k" \
    | curl -s -o /dev/null -m 15 -w '%{http_code}' -K - -d '{"jsonrpc":"2.0","id":1,"method":"getHealth"}' || true
}
jupiter_status() {
  local k; k=$(_curl_escape "$1")
  printf 'header = "x-api-key: %s"\nurl = "https://api.jup.ag/tokens/v2/search?query=So11111111111111111111111111111111111111112"\n' "$k" \
    | curl -s -o /dev/null -m 15 -w '%{http_code}' -K - || true
}
envio_status() {
  local k; k=$(_curl_escape "$1")
  printf 'header = "Authorization: Bearer %s"\nurl = "https://robinhood.hypersync.xyz/height"\n' "$k" \
    | curl -s -o /dev/null -m 15 -w '%{http_code}' -K - || true
}

ask_key() {  # NAME label signup-url check
  local name=$1 label=$2 where=$3 check=$4 v code tries=0
  v=$(env_get "$name")
  while :; do
    if [ -z "$v" ]; then
      printf '%s (from %s): ' "$label" "$where"
      read -r v
      v=$(printf '%s' "$v" | tr -d '[:space:]')
      [ -n "$v" ] || die "$name is needed; run ./install.sh again when you have it"
    fi
    code=$("$check" "$v")
    case "$code" in
      200) echo "$label: accepted"; break ;;
      401|403) echo "$label: refused ($code). Paste it again."; v=""; tries=$((tries + 1))
               [ "$tries" -lt 3 ] || die "$label refused three times" ;;
      *) echo "$label: could not be checked (HTTP ${code:-none}); keeping it"; break ;;
    esac
  done
  [ "$(env_get "$name")" = "$v" ] || env_set "$name" "$v"
}
say "API keys"
ask_key HELIUS_API_KEY "Helius API key" "https://dashboard.helius.dev" helius_status
ask_key JUPITER_API_KEY "Jupiter API key" "https://portal.jup.ag" jupiter_status

# ---------------------------------------------------------------------------- optional extra memecoin chains (RH / ELY)
ask_yes_no() {
  local prompt=$1 default=${2:-n} ans
  if [ "$default" = "y" ]; then
    printf '%s [Y/n] ' "$prompt"
  else
    printf '%s [y/N] ' "$prompt"
  fi
  read -r ans || ans=""
  case "$ans" in
    [yY]*) return 0 ;;
    [nN]*) return 1 ;;
    *) [ "$default" = "y" ] ;;
  esac
}

RH_CUR=$(env_get RH_ENABLED); RH_CUR=${RH_CUR:-0}
ELY_CUR=$(env_get ELY_ENABLED); ELY_CUR=${ELY_CUR:-0}
if [ "$RH_CUR" = "0" ] && [ "$ELY_CUR" = "0" ]; then
  say "Optional chains (Solana is always enabled)"
  if ask_yes_no "Enable Robinhood Chain (Pons, ETH; needs free Envio token & ~30 GB disk)?" n; then
    env_set RH_ENABLED 1
    RH_CUR=1
  fi
  if ask_yes_no "Enable Elysium L2 (Montra, HYPE; needs free Envio token)?" n; then
    env_set ELY_ENABLED 1
    ELY_CUR=1
  fi
fi
if [ "$RH_CUR" = "1" ] || [ "$ELY_CUR" = "1" ]; then
  ask_key ENVIO_API_TOKEN "Envio HyperSync API token" "https://envio.dev/app/api-tokens" envio_status
fi

# ------------------------------------------------------------------------------------------ an NVIDIA GPU, if any
if [ -z "$(env_get COMPOSE_FILE)" ] && { command -v nvidia-smi >/dev/null 2>&1 || [ -x /usr/lib/wsl/lib/nvidia-smi ]; }; then
  say "NVIDIA GPU"
  if docker run --rm --gpus all --entrypoint true postgres:17 >/dev/null 2>&1; then
    if ask_yes_no "Docker can reach an NVIDIA GPU. Run the fly on it? (The CUDA image is several GB larger.)" y; then
      env_set COMPOSE_FILE "$CUDA_FILES"; echo "added COMPOSE_FILE=$CUDA_FILES to .env"
    else
      echo "staying on the CPU"
    fi
  else
    echo "There is an NVIDIA GPU, but Docker cannot reach it; staying on the CPU."
    echo "(Windows: update the NVIDIA driver, run 'wsl --update', restart Docker Desktop. Linux: install the NVIDIA Container Toolkit.)"
  fi
fi

# ------------------------------------------------------------------------------------------- build and start
wait_healthy() {
  local id st health status restarts base n=0 last=""
  say "Waiting for the trader to report healthy (the first start downloads ~300 MB and installs the models)"
  id=$(docker compose ps -q fly)
  [ -n "$id" ] || die "the fly container was not created; see 'docker compose logs fly'"
  base=$(docker inspect -f '{{.RestartCount}}' "$id")
  while :; do
    st=$(docker inspect -f '{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}} {{.RestartCount}}' "$id" 2>/dev/null) \
      || die "the fly container is gone; see 'docker compose logs fly'"
    read -r status health restarts <<<"$st"
    [ "$health" = healthy ] && { printf '\n'; return 0; }
    case "$status" in
      exited|dead) printf '\n'; docker compose logs --tail 40 fly; die "the trader stopped (its last log lines are above)" ;;
    esac
    [ $((restarts - base)) -lt 3 ] || { printf '\n'; docker compose logs --tail 40 fly; die "the trader keeps restarting (its last log lines are above)"; }
    # unhealthy can pass: a first start that installs a newer release outlasts the health check's grace period
    [ "$health" = "$last" ] || { [ -z "$last" ] || printf '\n'; printf '%s ' "$health"; last=$health; }
    n=$((n + 1)); [ "$n" -lt 360 ] || { printf '\n'; die "not healthy after 30 minutes; 'docker compose logs -f fly' says why"; }
    printf '.'; sleep 5
  done
}

say "Building and starting (the first build takes several minutes)"
docker compose up -d --build
wait_healthy

# ----------------------------------------------------------------------------------------------- bot wallets
need_recreate=0
pub=""
if grep -qE '^[[:space:]]*(export[[:space:]]+)?BOT_PRIVATE_KEY=' .env; then
  [ -n "$(env_get BOT_PRIVATE_KEY)" ] || die ".env has an empty BOT_PRIVATE_KEY= line: delete that line and run ./install.sh again"
  say "Solana bot wallet (already in .env)"
  docker compose exec -T fly fly-trader wallet show || true
else
  say "Creating the Solana bot wallet"
  pub=$(docker compose exec -T fly fly-trader wallet new | tail -n 1) || die "wallet new failed (its message is above)"
  [ -n "$(env_get BOT_PRIVATE_KEY)" ] || die "wallet new did not write the key into .env (it said: $pub)"
  echo "address: $pub"
  need_recreate=1
fi

rh_pub=""
if [ "$RH_CUR" = "1" ] && ! grep -qE '^[[:space:]]*(export[[:space:]]+)?RH_BOT_PRIVATE_KEY=.' .env; then
  if ask_yes_no "Create a Robinhood Chain bot wallet now (writes RH_BOT_PRIVATE_KEY to .env)?" y; then
    env_remove_empty RH_BOT_PRIVATE_KEY
    env_remove_empty RH_BOT_ADDRESS
    rh_out=$(docker compose exec -T fly fly-trader rh-wallet new | tail -n 1) || die "rh-wallet new failed"
    rh_pub=$(env_get RH_BOT_ADDRESS)
    echo "$rh_out"
    need_recreate=1
  fi
fi

ely_pub=""
if [ "$ELY_CUR" = "1" ] && ! grep -qE '^[[:space:]]*(export[[:space:]]+)?ELY_BOT_PRIVATE_KEY=.' .env; then
  if ask_yes_no "Create an Elysium bot wallet now (writes ELY_BOT_PRIVATE_KEY to .env)?" y; then
    env_remove_empty ELY_BOT_PRIVATE_KEY
    env_remove_empty ELY_BOT_ADDRESS
    ely_out=$(docker compose exec -T fly fly-trader ely-wallet new | tail -n 1) || die "ely-wallet new failed"
    ely_pub=$(env_get ELY_BOT_ADDRESS)
    echo "$ely_out"
    need_recreate=1
  fi
fi

if [ "$need_recreate" = "1" ]; then
  say "Recreating the trader container so it loads the new .env values"
  docker compose up -d --force-recreate fly
  wait_healthy
fi

# ----------------------------------------------------------------------------------------------- diagnostics
say "Running offline self-check"
docker compose exec -T fly fly-trader doctor --offline --skip-table-hash || true

# ---------------------------------------------------------------------------------------------------- done
say "fly-trader is running"
echo "Dashboard: $URL"
[ -z "$pub" ] || echo "Solana bot wallet: $pub"
[ -z "$rh_pub" ] || echo "Robinhood Chain bot wallet: $rh_pub"
[ -z "$ely_pub" ] || echo "Elysium bot wallet: $ely_pub"
echo
echo "Trading mode: live is enabled by default, so while a bot wallet is EMPTY it trades PAPER."
echo "Once you fund a bot wallet, it automatically begins trading that wallet live (subject to risk rails)."
echo "For permanent paper-only trading, set LIVE_ENABLED=0 (or RH_LIVE_ENABLED=0 / ELY_LIVE_ENABLED=0) in .env"
echo "and run: docker compose up -d --force-recreate fly"
echo
echo "Two things only you can do:"
echo "  1. Back up .env now: it holds the only copy of your bot wallet key(s)."
[ "$WSL" = 0 ] || echo "     'explorer.exe .' opens this folder in File Explorer: copy .env to a USB drive or password manager, not OneDrive/iCloud/Dropbox."
echo "  2. When ready for live trading, send 0.5 SOL to the Solana bot wallet ('docker compose exec fly fly-trader wallet show')."
echo
echo "Full setup & account guide: docs/SETUP_GUIDE.md"

if [ "$WSL" = 1 ]; then explorer.exe "$URL" >/dev/null 2>&1 || true
elif command -v open >/dev/null 2>&1; then open "$URL" >/dev/null 2>&1 || true
elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL" >/dev/null 2>&1 || true
fi
