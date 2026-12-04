#!/bin/bash
# One PD session: take both GPU leases (0-3 then 4-7), start prefill + decode + router, wait by log polling,
# run $SESSION_CMD (shell string), then stop everything and release the leases.
# Usage: [PREFILL_SCRIPT=serve_prefill_tp4.sh] [SESSION_CMD='bash bench_pd.sh cases.txt'] [LOGDIR=...] run_pd_session.sh
# Hold the session open for manual work: SESSION_CMD='while [ ! -f $W/tmp/pd_stop ]; do sleep 5; done'
HERE=$(cd $(dirname $0); pwd)
source $HERE/env_pd.sh
LOGDIR=${LOGDIR:-$W/tmp/pd_session}; mkdir -p $LOGDIR $W/tmp
PREFILL_SCRIPT=${PREFILL_SCRIPT:-serve_prefill_pcp4.sh}
DECODE_SCRIPT=${DECODE_SCRIPT:-serve_decode_dep4.sh}
READY_TIMEOUT=${READY_TIMEOUT:-3600}
exec 9>$W/tmp/gpu_0-3.lock; exec 8>$W/tmp/gpu_4-7.lock
echo "$(date) waiting for leases"
/usr/bin/flock -w 7200 9 || { echo "lease 0-3 timeout"; exit 1; }
/usr/bin/flock -w 7200 8 || { echo "lease 4-7 timeout"; exit 1; }
echo "$(date) leases taken"
cleanup() { docker rm -f ${NAME_P:-glm53-pd-bringup-prefill} ${NAME_D:-glm53-pd-bringup-decode} ${NAME_R:-glm53-pd-bringup-router} >/dev/null 2>&1; echo "$(date) session down"; }
trap cleanup EXIT
rocm-smi --showpids | tee $LOGDIR/pids_before.txt | tail -5
NAME=${NAME_P:-glm53-pd-bringup-prefill} nohup bash $HERE/$PREFILL_SCRIPT $PREFILL_ARGS > $LOGDIR/prefill.log 2>&1 &
NAME=${NAME_D:-glm53-pd-bringup-decode} nohup bash $HERE/$DECODE_SCRIPT $DECODE_ARGS > $LOGDIR/decode.log 2>&1 &
t0=$(date +%s)
until curl -sf http://127.0.0.1:$P_PORT/health >/dev/null && curl -sf http://127.0.0.1:$D_PORT/health >/dev/null; do
  sleep 10
  if [ $(( $(date +%s) - t0 )) -gt $READY_TIMEOUT ]; then echo "ready timeout"; tail -5 $LOGDIR/prefill.log $LOGDIR/decode.log; exit 2; fi
  if ! docker ps --format '{{.Names}}' | grep -q ${NAME_P:-glm53-pd-bringup-prefill}; then echo "prefill container died"; tail -20 $LOGDIR/prefill.log; exit 3; fi
  if ! docker ps --format '{{.Names}}' | grep -q ${NAME_D:-glm53-pd-bringup-decode}; then echo "decode container died"; tail -20 $LOGDIR/decode.log; exit 3; fi
done
echo "$(date) servers ready ($(( $(date +%s) - t0 )) s)"
NAME=${NAME_R:-glm53-pd-bringup-router} nohup bash $HERE/launch_router.sh > $LOGDIR/router.log 2>&1 &
until curl -sf http://127.0.0.1:$R_PORT/health >/dev/null; do sleep 3; done
rocm-smi --showpids > $LOGDIR/pids_running.txt
grep -E "max_total_num_tokens|attn_cp_size" $LOGDIR/prefill.log $LOGDIR/decode.log | head -8
echo "$(date) running: $SESSION_CMD"
bash -c "$SESSION_CMD"
echo "$(date) session cmd done"
