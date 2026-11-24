#!/bin/bash
# Give a uid without a passwd entry (see FINCRIME_UID in docker-compose.yml) a user name before
# running the command: Hadoop's login, which Spark goes through at start-up, fails without one.
# The base image does the same with nss_wrapper, but only for its Kubernetes driver/executor modes.
set -euo pipefail

if ! getent passwd "$(id -u)" > /dev/null 2>&1; then
  wrapper=/usr/lib/x86_64-linux-gnu/libnss_wrapper.so
  for candidate in /usr/lib/*/libnss_wrapper.so; do
    [ -s "$candidate" ] && wrapper=$candidate
  done
  if [ -s "$wrapper" ]; then
    NSS_WRAPPER_PASSWD=$(mktemp)
    NSS_WRAPPER_GROUP=$(mktemp)
    printf 'spark:x:%s:%s:spark:%s:/bin/bash\n' "$(id -u)" "$(id -g)" "$HOME" > "$NSS_WRAPPER_PASSWD"
    printf 'spark:x:%s:\n' "$(id -g)" > "$NSS_WRAPPER_GROUP"
    export LD_PRELOAD=$wrapper NSS_WRAPPER_PASSWD NSS_WRAPPER_GROUP
  fi
fi

exec "$@"
