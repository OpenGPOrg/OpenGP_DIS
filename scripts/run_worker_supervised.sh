#!/usr/bin/env bash
# Auto-restarting worker supervisor with macOS caffeinate keep-awake.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CFG="${1:-config/worker_config.json}"
BIN="$REPO_DIR/build/opengp_executor"

cd "$REPO_DIR" || exit 1

if [[ ! -x "$BIN" ]]; then
  echo "[-] Binary not found or not executable: $BIN"
  exit 1
fi

CHILD_PID=""
STOPPING=0

cleanup() {
  STOPPING=1
  if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
    kill -TERM "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  exit 0
}
trap cleanup INT TERM

while [[ "$STOPPING" -eq 0 ]]; do
  echo "[Supervisor $(date '+%F %T')] Starting opengp_executor worker (config=$CFG)..."
  DYLD_LIBRARY_PATH="$REPO_DIR/build:${DYLD_LIBRARY_PATH:-}" \
  LD_LIBRARY_PATH="$REPO_DIR/build:${LD_LIBRARY_PATH:-}" \
    "$BIN" --config "$CFG" --role worker &
  CHILD_PID=$!
  if [[ "$(uname -s)" == "Darwin" ]] && command -v caffeinate >/dev/null 2>&1; then
    caffeinate -dimsu -w "$CHILD_PID" &
  fi
  wait "$CHILD_PID"
  RC=$?
  CHILD_PID=""

  if [[ "$STOPPING" -ne 0 ]]; then
    break
  fi
  echo "[Supervisor $(date '+%F %T')] Worker exited (rc=$RC). Restarting in 3s..."
  sleep 3
done
