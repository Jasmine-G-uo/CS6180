"""Problem 5 accuracy check: score the c=1 answers of every P5 config on HumanEval.
The P5 benchmark sends the first 48 HumanEval prompts (same chat format as problem 1, T=0,
max_tokens=512), so its answers can be scored with the same extraction as problem 1.
usage (inside a compute job): python score_p5.py results/p5"""
import glob
import json
import os
import sys

from human_eval.data import read_problems, write_jsonl
from human_eval.evaluation import evaluate_functional_correctness

from common import extract_code, to_completion

root = sys.argv[1] if len(sys.argv) > 1 else "results/p5"
problems = list(read_problems().values())[:48]
os.makedirs(f"{root}/accuracy", exist_ok=True)
write_jsonl(f"{root}/accuracy/subset48.jsonl", problems)
summary = {}
for cfg in sorted(os.listdir(root)):
    d = f"{root}/{cfg}/bench/c1_r1"
    if not os.path.isdir(d):
        continue
    samples, lengths = [], 0
    for i, p in enumerate(problems):
        r = json.load(open(f"{d}/p4_{i:02d}.json"))
        text = r["choices"][0]["message"]["content"]
        lengths += r["choices"][0]["finish_reason"] == "length"
        code, _ = extract_code(text, p["entry_point"])
        samples.append({"task_id": p["task_id"], "completion": to_completion(code)})
    f = f"{root}/accuracy/{cfg}_c1_samples.jsonl"
    write_jsonl(f, samples)
    res = evaluate_functional_correctness(f, k=[1], problem_file=f"{root}/accuracy/subset48.jsonl")
    passed = sum(json.loads(l)["passed"] for l in open(f + "_results.jsonl"))
    summary[cfg] = {"pass@1": float(res["pass@1"]), "passed": passed, "n": 48, "hit_max_tokens": lengths}
    print(cfg, summary[cfg], flush=True)
json.dump(summary, open(f"{root}/accuracy/summary.json", "w"), indent=1)
