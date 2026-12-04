#!/bin/bash
# Payload for run_pd_session.sh (SESSION_CMD='bash pd_session_cmd.sh'). TAG names the result dirs under logs/target_4/pd/.
# Steps (env): CHECKS=1 correctness probes (idle-rank probe, long-prompt greedy, GSM8K-200); CASES=<file> bench points (RES=...)
HERE=$(cd $(dirname $0); pwd); source $HERE/env_pd.sh
TAG=${TAG:?set TAG}; OUT=$W/logs/target_4/pd
export PORT=$R_PORT
if [ "${CHECKS:-0}" = 1 ]; then
  mkdir -p $OUT/corr
  python3 $HERE/probe_pd_ranks.py > $OUT/probe_$TAG.txt 2>&1; cat $OUT/probe_$TAG.txt | grep -c BAD
  python3 $HERE/corr_prompts.py $OUT/corr/pd_$TAG.json 6 > /dev/null
  python3 $HERE/corr_prompts.py $OUT/corr/pd_${TAG}_run2.json 6 > /dev/null
  python3 $HERE/needle.py 12 1000 > $OUT/needle_$TAG.txt 2>&1; tail -1 $OUT/needle_$TAG.txt
  python3 $HERE/needle.py 8 4000 >> $OUT/needle_$TAG.txt 2>&1; tail -1 $OUT/needle_$TAG.txt
  TAG=$TAG bash $HERE/eval_gsm8k_pd.sh > $W/tmp/gsm8k_$TAG.log 2>&1; grep -E "strict-match|flexible" $W/tmp/gsm8k_$TAG.log | tail -2
fi
if [ -n "$CASES" ]; then
  BCNAME=glm53-pd-bringup-client RES=$OUT/bench_$TAG SKIP_WARMUP=${SKIP_WARMUP:-0} bash $HERE/bench_pd.sh $CASES
fi
