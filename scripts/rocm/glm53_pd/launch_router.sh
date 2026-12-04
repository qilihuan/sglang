#!/bin/bash
# PD router (sglang-router in the image). Runs in a container without GPUs. Start with nohup.
source $(dirname $0)/env_pd.sh
NAME=${NAME:-glm53-pd-bringup-router}; docker rm -f $NAME >/dev/null 2>&1
# Default docker nofile limit (1024) is hit at ~340 concurrent requests (3 sockets each): "error sending request" to prefill.
exec docker run --rm --name $NAME --network host --ulimit nofile=1048576:1048576 $IMG \
  python3 -m sglang_router.launch_router --pd-disaggregation \
  --prefill http://127.0.0.1:$P_PORT $BOOT_PORT --decode http://127.0.0.1:$D_PORT \
  --policy round_robin --host 0.0.0.0 --port $R_PORT \
  --request-timeout-secs 7200 --worker-startup-timeout-secs 7200 --max-concurrent-requests ${MAXCONC:-1024} "$@"
