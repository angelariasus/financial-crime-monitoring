#!/bin/bash
# Bulk import of one dataset's investigation graph into its own Neo4j database, from the files
# that `fincrime graph-export` writes to <data dir>/neo4j/import/<dataset> (mounted at /import).
#
#   import.sh import <dataset> <database>   import, unless the database was imported already
#                                           (FINCRIME_GRAPH_REIMPORT=1 imports again)
#   import.sh size <dataset> <database>     record the store size only (after graph-index)
#
# The server must be stopped: neo4j-admin writes the store files directly. The timing and the
# store size go to /import/<dataset>/import.json (or store.json), which the write-up reads.
set -euo pipefail

# Run as the image's neo4j user, as the server does, so that it owns the store files.
if [ "$(id -u)" = "0" ]; then
  mkdir -p /data/fincrime
  chown neo4j:neo4j /data /data/fincrime
  exec su-exec neo4j:neo4j bash "$0" "$@"
fi

mode=${1:?mode}
dataset=${2:?dataset}
database=${3:?database}
dir="/import/${dataset}"
marker="/data/fincrime/${database}.json"

store_bytes() {
  du -sb "/data/databases/${database}" "/data/transactions/${database}" 2>/dev/null \
    | awk '{ total += $1 } END { print total + 0 }'
}

if [ "${mode}" = "size" ]; then
  printf '{"database": "%s", "store_bytes": %s, "measured_at": "%s"}\n' \
    "${database}" "$(store_bytes)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${dir}/store.json"
  cat "${dir}/store.json"
  exit 0
fi

if [ -f "${marker}" ] && [ "${FINCRIME_GRAPH_REIMPORT:-0}" != "1" ]; then
  echo "database ${database} already imported ($(cat "${marker}")); FINCRIME_GRAPH_REIMPORT=1 imports again"
  exit 0
fi
if [ ! -f "${dir}/import.args" ]; then
  echo "${dir}/import.args not found; run: fincrime graph-export --dataset ${dataset}" >&2
  exit 1
fi

# An import cut short leaves an unusable store: forget the earlier one first.
rm -f "${marker}"
started=$(date +%s.%N)
neo4j-admin database import full "@${dir}/import.args" "${database}" 2>&1 | tee "${dir}/import.log"
finished=$(date +%s.%N)
seconds=$(awk -v a="${started}" -v b="${finished}" 'BEGIN { printf "%.1f", b - a }')
mkdir -p /data/fincrime
printf '{"database": "%s", "seconds": %s, "store_bytes": %s, "imported_at": "%s", "cpus": %s}\n' \
  "${database}" "${seconds}" "$(store_bytes)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(nproc)" \
  | tee "${dir}/import.json" > "${marker}"
cat "${dir}/import.json"
