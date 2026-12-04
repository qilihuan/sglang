#!/bin/bash
# GSM8K-200 via any port (PORT is passed into the container). Usage: PORT=8000 TAG=name [LIMIT=200] eval_gsm8k_pd.sh
# Servers need --reasoning-parser glm45 --tool-call-parser glm47. Uses scripts/eval (patch dir) under W.
W=${W:-$HOME/workspace/dockerx/glm53_fp8}
TAG=${TAG:-run}; LIMIT=${LIMIT:-200}
RES=${RES:-$W/logs/target_4/pd/gsm8k_$TAG}; mkdir -p $RES $W/tmp/hf_home $W/tmp/pipcache
IMG=${CLIENT_IMG:-docker.io/vllm/vllm-openai-rocm:nightly-rocm72-df6603f0583375f244d1ac6d36265462b7490392}
docker run --rm --name ${CNAME:-glm53-ep8-eval-$TAG} --network host -e PORT=${PORT:-8000} \
  -v $W/scripts/eval:/eval -v $RES:/results -v $W/tmp/hf_home:/hf_home -e HF_HOME=/hf_home \
  -v $W/tmp/pipcache:/root/.cache/pip -w /eval --entrypoint bash $IMG -c '
pip install -q "lm_eval[api] @ git+https://github.com/EleutherAI/lm-evaluation-harness@b315ef3b05176acc9732bb7fdec116abe1ecc476" 2>&1 | tail -2
OPENAI_API_KEY=EMPTY PYTHONPATH=patch python3 -m lm_eval \
  --model local-chat-completions --apply_chat_template --tasks gsm8k.yaml --limit '$LIMIT' \
  --output_path /results --log_samples \
  --model_args "model=amd/GLM-5.3-Quark-MXFP4-AttnFP8,base_url=http://127.0.0.1:${PORT:-8000}/v1/chat/completions,api_key=EMPTY,eos_string=</s>,max_retries=5,num_concurrent='${CONC:-16}',timeout=1800,tokenized_requests=False,max_length=1048576" \
  --gen_kwargs "max_tokens=16384,temperature=0,top_p=1"
echo GSM8K_DONE'
