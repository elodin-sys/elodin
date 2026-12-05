# shellcheck shell=bash
# Sourced by CI scripts: CI agents share a host, so fixed ports collide across jobs.

port_listening() {
  python3 - "$1" <<'PY'
import socket
import sys

with socket.socket() as sock:
    sock.settimeout(0.1)
    sys.exit(sock.connect_ex(("127.0.0.1", int(sys.argv[1]))) != 0)
PY
}

# Sets db_port and grpc_port to a free elodin-db triple (db, assets, gRPC).
pick_ports() {
  local base
  base=$((20000 + $$ % 10000))
  (( base > 29997 )) && base=20000
  for _ in $(seq 1 64); do
    if ! port_listening "${base}" && ! port_listening "$((base + 1))" && ! port_listening "$((base + 2))"; then
      db_port="${base}"
      grpc_port="$((base + 2))"
      return 0
    fi
    base=$((base + 3))
    if (( base > 29997 )); then
      base=20000
    fi
  done
  printf 'no free elodin-db port triple in 20000-29999\n' >&2
  exit 1
}

# Waits until elodin-db could bind its triple again, so a restart on the same ports does not race the old one.
wait_ports_released() {
  local deadline=$((SECONDS + 10))
  until python3 - "${db_port}" <<'PY'
import socket
import sys

base = int(sys.argv[1])
for port in (base, base + 1, base + 2):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            sys.exit(1)
PY
  do
    if (( SECONDS >= deadline )); then
      printf 'elodin-db ports %s-%s still in use after 10s:\n' "${db_port}" "${grpc_port}" >&2
      ss -ltnp "( sport = :${db_port} or sport = :$((db_port + 1)) or sport = :${grpc_port} )" >&2 || true
      exit 1
    fi
    sleep 0.1
  done
}
