"""Score problems 1 and 2 with the human-eval harness (run inside a compute job)."""
import json
import math
import sys
from collections import defaultdict

from human_eval.evaluation import evaluate_functional_correctness

out = sys.argv[1] if len(sys.argv) > 1 else "results/baseline"
summary = {}

# Problem 1: all 164, temperature 0
summary["p1_t0"] = evaluate_functional_correctness(f"{out}/p1_t0_samples.jsonl", k=[1])

# Problem 2: the first 50 problems, the same subset file for every temperature
for T in ["0.0", "0.2", "0.5", "0.8"]:
    ks = [1] if T == "0.0" else [1, 5]
    res = evaluate_functional_correctness(f"{out}/p2_t{T}_samples.jsonl", k=ks,
                                          problem_file=f"{out}/subset50.jsonl")
    # number of textually distinct responses / extracted completions per problem
    resp, comp = defaultdict(set), defaultdict(set)
    for line in open(f"{out}/p2_t{T}_raw.jsonl"):
        r = json.loads(line)
        resp[r["task_id"]].add(r["response"])
    for line in open(f"{out}/p2_t{T}_samples.jsonl"):
        r = json.loads(line)
        comp[r["task_id"]].add(r["completion"])
    entry = {k: float(v) for k, v in res.items()}
    entry["distinct_responses_mean"] = sum(len(v) for v in resp.values()) / len(resp)
    entry["distinct_completions_mean"] = sum(len(v) for v in comp.values()) / len(comp)
    for k, v in list(entry.items()):
        if k.startswith("pass@"):
            entry[k + "_se"] = math.sqrt(v * (1 - v) / 50)
    summary[f"p2_t{T}"] = entry

summary["p1_t0"] = {k: float(v) for k, v in summary["p1_t0"].items()}
json.dump(summary, open(f"{out}/scores.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
