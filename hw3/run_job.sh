#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH -o logs/job-%j.out
# usage: sbatch -p <partition> run_job.sh MODE
#   MODE=main : problems 1-4 on the server configured as in the handout
#   MODE=p5   : problem 5, baseline and each technique benchmarked one after the
#               other in the same job, on the same GPU, with the same requests
MODE=${1:-main}
cd /scratch/guo.jiayin/hw3
module load python/3.13.5
source vllm/bin/activate
export HF_HOME=/scratch/guo.jiayin/hw3/hf_cache
export HF_HUB_OFFLINE=1
export PYTHONPATH=$PWD/human-eval:$PWD
# a port of our own, so that we never collide with another vllm server on the same shared node
export PORT=$((20000 + SLURM_JOB_ID % 20000))
ROOT=results/$MODE
mkdir -p "$ROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$ROOT/gpu.txt"
echo "node=$(hostname) port=$PORT job=$SLURM_JOB_ID" | tee -a "$ROOT/gpu.txt"
python make_requests.py

start_server() {  # $1 = output dir, rest = extra vllm args
  local out=$1; shift
  mkdir -p "$out"
  local t_launch=$(date +%s)
  # patch/ holds sitecustomize.py, which raises torch.compile's recompile limit (see that file)
  PYTHONPATH=$PWD/patch:$PYTHONPATH nohup vllm serve Qwen/Qwen1.5-MoE-A2.7B-Chat \
    --dtype float16 \
    --gpu-memory-utilization 0.92 \
    --max-model-len 4096 \
    --max-num-seqs 16 \
    --port "$PORT" \
    "$@" \
    > "$out/serve.log" 2>&1 &
  SERVER=$!
  for i in $(seq 1 240); do  # wait up to 40 minutes
    if grep -q "Application startup complete" "$out/serve.log"; then break; fi
    if ! kill -0 $SERVER 2>/dev/null; then echo "server died"; tail -60 "$out/serve.log"; return 1; fi
    sleep 10
  done
  echo "startup took $(( $(date +%s) - t_launch ))s" | tee "$out/startup.txt"
  grep -E "Available KV cache memory|GPU KV cache size|Maximum concurrency|Model loading took|Using .* backend|cudagraph|CUDA graph|\[patch\]" "$out/serve.log" | tee -a "$out/startup.txt"
}

stop_server() {
  kill $SERVER; wait $SERVER 2>/dev/null; sleep 20
}

if [ "$MODE" = "main" ]; then
  OUT=$ROOT/baseline
  start_server "$OUT" || exit 1
  # section 2 sanity check
  curl --noproxy '*' -s http://localhost:$PORT/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "Qwen/Qwen1.5-MoE-A2.7B-Chat", "messages": [{"role": "user", "content": "Write a python function to check for palindromes."}], "temperature": 0.0}' \
    > "$OUT/curl_check.json"
  bash bench.sh "$OUT/bench"
  python p1_humaneval.py "$OUT"
  python p2_temperature.py "$OUT"
  stop_server
  python score.py "$OUT"
fi

if [ "$MODE" = "p5" ]; then
  # all configs use the reqs_rp1 requests (repetition_penalty=1.0, see make_requests.py)
  # and concurrency 1, 4, 16 with the same 48 prompts and max_tokens=512
  export REQ=reqs_rp1 CONCS="1 4 16" REPS="1"
  NGRAM='{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4, "prompt_lookup_min": 2}'
  run_cfg() {  # $1 = name, $2 = attention backend ("" = vllm default), rest = extra vllm args
    local name=$1 backend=$2; shift 2
    if [ -n "$backend" ]; then export VLLM_ATTENTION_BACKEND=$backend; else unset VLLM_ATTENTION_BACKEND; fi
    if start_server "$ROOT/$name" "$@"; then
      bash bench.sh "$ROOT/$name/bench"
      stop_server
    else
      echo "config $name failed to start, skipped"
    fi
    unset VLLM_ATTENTION_BACKEND
  }
  run_cfg baseline ""
  run_cfg ngram "" --speculative-config "$NGRAM"
  run_cfg triton TRITON_ATTN
  run_cfg triton_ngram TRITON_ATTN --speculative-config "$NGRAM"
  run_cfg baseline_again ""   # the baseline once more at the end, to see drift within the job
fi
echo JOB_DONE
