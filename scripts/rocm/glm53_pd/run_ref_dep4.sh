#!/bin/bash
# Non-PD reference: standalone DEP4 server (GPUs 4-7, lease gpu_4-7) + long-prompt greedy probe for the PD correctness comparison.
# Usage: [MOE=stock|megamoe] [IMG_D=...] run_ref_dep4.sh OUT.json
HERE=$(cd $(dirname $0); pwd); source $HERE/env_pd.sh
LOGDIR=${LOGDIR:-$W/tmp/pd_ref}; mkdir -p $LOGDIR
exec 8>$W/tmp/gpu_4-7.lock; /usr/bin/flock -w 7200 8 || exit 1
trap 'docker rm -f glm53-pd-bringup-ref >/dev/null 2>&1' EXIT
NAME=glm53-pd-bringup-ref DISAGG=null PORT_OVERRIDE=1 nohup bash $HERE/serve_decode_dep4.sh > $LOGDIR/ref.log 2>&1 &
until curl -sf http://127.0.0.1:$D_PORT/health >/dev/null; do sleep 10; docker ps --format '{{.Names}}' | grep -q glm53-pd-bringup-ref || { echo died; tail -20 $LOGDIR/ref.log; exit 3; }; done
PORT=$D_PORT python3 $HERE/corr_prompts.py ${1:-$W/logs/target_4/pd/corr/ref_dep4.json} 6
PORT=$D_PORT python3 $HERE/corr_prompts.py ${1:-$W/logs/target_4/pd/corr/ref_dep4}_run2.json 6 > /dev/null
