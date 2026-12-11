#!/bin/bash
# Efficiency benchmark against a running server (problems 3, 4 and 5).
# usage: bash bench.sh OUT_DIR
# optional env: REQ (request dir, default reqs), CONCS (default "1 2 4 8 16"), REPS (default "1 2")
OUT=$1
REQ=${REQ:-reqs}
CONCS=${CONCS:-1 2 4 8 16}
REPS=${REPS:-1 2}
METRICS=${URL_METRICS:-http://localhost:${PORT:-8000}/metrics}
mkdir -p "$OUT"
export URL=http://localhost:${PORT:-8000}/v1/chat/completions

one() {  # $1 = request body file, $2 = output prefix
  curl --noproxy '*' -s -o "$2.json" -w "Total Time:%{time_total}s\n" "$URL" \
    -H "Content-Type: application/json" -d @"$1" > "$2.time"
}
export -f one

# Problem 3: one warm-up request (discarded), then 7 measured repeats, one at a time.
one $REQ/p3.json "$OUT/p3_warmup"
for i in 1 2 3 4 5 6 7; do
  one $REQ/p3.json "$OUT/p3_$i"
done
curl --noproxy '*' -s "$METRICS" | grep -E "^vllm:spec_decode|^vllm:generation_tokens_total" > "$OUT/p3_metrics.txt"

# Problem 4: the same 48 requests with 1, 2, 4, 8, 16 requests in flight, twice.
for rep in $REPS; do
  for c in $CONCS; do
    d="$OUT/c${c}_r${rep}"
    mkdir -p "$d"
    t0=$(date +%s.%N)
    ls $REQ/p4_*.json | xargs -P "$c" -I{} bash -c 'one "$1" "$2/$(basename "$1" .json)"' _ {} "$d"
    t1=$(date +%s.%N)
    echo "$t0 $t1" > "$d/wall"
    echo "c=$c rep=$rep wall=$(echo "$t1 - $t0" | bc)s"
    # speculative decoding counters (cumulative), to read the acceptance rate per run
    curl --noproxy '*' -s "$METRICS" | grep -E "^vllm:spec_decode|^vllm:generation_tokens_total" > "$d/metrics.txt"
  done
done
