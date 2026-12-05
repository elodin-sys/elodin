#!/usr/bin/env bash
# SIGKILL `elodin run` while its render server is up; the render server must exit on its own.
set -euo pipefail

log="$(mktemp -t render-server-exit.XXXXXX.log)"
elodin_pid=""
render_pid=""
cleanup() {
  local status=$?
  for pid in "${elodin_pid}" "${render_pid}"; do
    [[ -n "${pid}" ]] && kill -KILL "${pid}" 2>/dev/null || true
  done
  (( status == 0 )) || tail -n 60 "${log}" >&2 || true
  rm -f "${log}"
  exit "${status}"
}
trap cleanup EXIT

source scripts/ci/free_ports.sh
pick_ports

# A supervisor that died before the render server started must still end it.
true &
dead_pid=$!
wait "${dead_pid}"
ELODIN_RENDER_SERVER_SUPERVISOR="${dead_pid}" elodin render-server --addr "127.0.0.1:${db_port}" >"${log}" 2>&1 &
render_pid=$!
for _ in $(seq 1 50); do
  kill -0 "${render_pid}" 2>/dev/null || break
  sleep 0.1
done
status=0
kill -0 "${render_pid}" 2>/dev/null && { echo "FAIL: render server outlived a supervisor that was already gone" >&2; exit 1; }
wait "${render_pid}" || status=$?
render_pid=""
(( status == 0 )) || { echo "FAIL: render server exited with ${status}, not because its supervisor was gone" >&2; exit 1; }
echo "PASS: render server exited when its supervisor was already gone"

ELODIN_ASSETS="${PWD}/assets" elodin run examples/sensor-camera/main.py --addr "127.0.0.1:${db_port}" >"${log}" 2>&1 &
elodin_pid=$!

for _ in $(seq 1 1200); do
  render_pid="$(pgrep -P "${elodin_pid}" -f render-server || true)"
  [[ -n "${render_pid}" ]] && break
  kill -0 "${elodin_pid}" 2>/dev/null || { echo "FAIL: elodin run exited before starting the render server" >&2; exit 1; }
  sleep 0.1
done
[[ -n "${render_pid}" ]] || { echo "FAIL: no render server within 120s" >&2; exit 1; }
sleep 2

kill -KILL "${elodin_pid}"
wait "${elodin_pid}" 2>/dev/null || true
elodin_pid=""
for _ in $(seq 1 50); do
  kill -0 "${render_pid}" 2>/dev/null || { echo "PASS: render server ${render_pid} exited after elodin was killed"; exit 0; }
  sleep 0.1
done
echo "FAIL: render server ${render_pid} still running 5s after elodin was killed" >&2
exit 1
