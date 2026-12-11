"""Compute OTPS for problems 3-5 from the curl outputs written by bench.sh.
usage: python analyze_bench.py results/baseline/bench [results/ngram/bench ...]"""
import glob
import json
import os
import re
import statistics
import sys


def read(prefix):
    j = json.load(open(prefix + ".json"))
    t = float(re.search(r"Total Time:([0-9.]+)s", open(prefix + ".time").read()).group(1))
    return j["usage"]["completion_tokens"], t, j["choices"][0]["message"]["content"]


report = {}
for bench in sys.argv[1:]:
    # e.g. results/p5/ngram/bench -> p5/ngram, so runs from different jobs never collide
    name = "/".join(bench.rstrip("/").split("/")[-3:-1])
    r = {}
    tok, t, _ = read(f"{bench}/p3_warmup")
    r["p3_warmup"] = {"tokens": tok, "time_s": t, "otps": tok / t}
    reps = [read(f"{bench}/p3_{i}") for i in range(1, 8)]
    otps = [tok / t for tok, t, _ in reps]
    r["p3"] = {"tokens": [x[0] for x in reps], "time_s": [x[1] for x in reps], "otps": otps,
               "median_otps": statistics.median(otps),
               "median_time_s": statistics.median(x[1] for x in reps),
               "distinct_outputs": len({x[2] for x in reps})}
    r["p4"] = {}
    for d in sorted(glob.glob(f"{bench}/c*_r*")):
        c, rep = re.search(r"c(\d+)_r(\d+)", d).groups()
        t0, t1 = map(float, open(f"{d}/wall").read().split())
        items = [read(f[:-5]) for f in sorted(glob.glob(f"{d}/p4_*.json"))]
        total_tok = sum(x[0] for x in items)
        r["p4"].setdefault(c, []).append({
            "rep": int(rep), "wall_s": t1 - t0, "total_tokens": total_tok,
            "n_requests": len(items),
            "agg_otps": total_tok / (t1 - t0),
            "median_per_request_otps": statistics.median(x[0] / x[1] for x in items),
            "median_latency_s": statistics.median(x[1] for x in items),
            "outputs": {os.path.basename(f)[:-5]: x[2] for f, x in
                        zip(sorted(glob.glob(f"{d}/p4_*.json")), items)}})
    report[name] = r

slim = {n: {"p3_warmup": r["p3_warmup"], "p3": r["p3"],
            "p4": {c: [{k: v for k, v in e.items() if k != "outputs"} for e in es]
                   for c, es in r["p4"].items()}} for n, r in report.items()}
print(json.dumps(slim, indent=1))
json.dump(slim, open("bench_summary.json", "w"), indent=1)

# greedy outputs should not change with speculative decoding: compare with the baseline
base_name = next((n for n in report if n.endswith("/baseline")), None)
if base_name:
    base = report[base_name]["p4"]["1"][0]["outputs"]
    for n, r in report.items():
        for c, es in r["p4"].items():
            for e in es:
                same = sum(e["outputs"][k] == base[k] for k in base)
                print(f"{n} c={c} rep={e['rep']}: {same}/{len(base)} outputs identical to {base_name} c=1 rep=1")
