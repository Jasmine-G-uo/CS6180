"""Tables and plots for the write-up, from the files the jobs wrote.
usage: python make_figures.py RESULTS_DIR FIG_DIR
RESULTS_DIR holds main/baseline (problems 1-4) and p5/<config> (problem 5)."""
import glob
import json
import math
import os
import re
import statistics
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res, figdir = sys.argv[1], sys.argv[2]
os.makedirs(figdir, exist_ok=True)
main = f"{res}/main/baseline"
out = {}


def comb(n, k):
    return math.comb(n, k) if 0 <= k <= n else 0


def pass_at_k(n, c, k):  # the unbiased estimator from the HumanEval paper
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)


# ---------------- problem 1 ----------------
rows = [json.loads(l) for l in open(f"{main}/p1_t0_samples.jsonl_results.jsonl")]
raw = [json.loads(l) for l in open(f"{main}/p1_t0_raw.jsonl")]
out["p1"] = {"n": len(rows), "passed": sum(r["passed"] for r in rows),
             "pass@1": sum(r["passed"] for r in rows) / len(rows),
             "extraction": dict(sorted(
                 {m: sum(x["extraction"] == m for x in raw) for m in {x["extraction"] for x in raw}}.items())),
             "finish_reason": {f: sum(x["finish_reason"] == f for x in raw) for f in {x["finish_reason"] for x in raw}},
             "result_kinds": defaultdict(int)}
for r in rows:
    kind = "passed" if r["passed"] else r["result"].split(":")[0][:40]
    out["p1"]["result_kinds"][kind] += 1
out["p1"]["mean_completion_tokens"] = statistics.mean(x["completion_tokens"] for x in raw)
t = json.load(open(f"{main}/p1_timing.json"))
out["p1"]["timing"] = t

# ---------------- problem 2 ----------------
temps = ["0.0", "0.2", "0.5", "0.8"]
p2 = {}
for T in temps:
    rs = [json.loads(l) for l in open(f"{main}/p2_t{T}_samples.jsonl_results.jsonl")]
    rawT = [json.loads(l) for l in open(f"{main}/p2_t{T}_raw.jsonl")]
    by = defaultdict(list)
    for r in rs:
        by[r["task_id"]].append(r["passed"])
    resp, comp = defaultdict(set), defaultdict(set)
    for r in rawT:
        resp[r["task_id"]].add(r["response"])
    for r in rs:
        comp[r["task_id"]].add(r["completion"])
    n = len(next(iter(by.values())))
    cs = [sum(v) for v in by.values()]
    e = {"n": n, "problems": len(by)}
    e["pass@1"] = statistics.mean(c / n for c in cs)
    e["pass@1_se"] = math.sqrt(e["pass@1"] * (1 - e["pass@1"]) / 50)
    if n >= 5:
        e["pass@5"] = statistics.mean(pass_at_k(n, c, 5) for c in cs)
        e["pass@5_se"] = math.sqrt(e["pass@5"] * (1 - e["pass@5"]) / 50)
        # the plug-in estimator 1-(1-c/n)^k, for comparison (biased low)
        e["pass@5_plugin"] = statistics.mean(1 - (1 - c / n) ** 5 for c in cs)
        e["c_histogram"] = [cs.count(i) for i in range(n + 1)]
    e["distinct_responses_mean"] = statistics.mean(len(v) for v in resp.values())
    e["distinct_completions_mean"] = statistics.mean(len(v) for v in comp.values())
    e["distinct_completions_hist"] = [sum(len(v) == i for v in comp.values()) for i in range(1, n + 1)]
    e["mean_completion_tokens"] = statistics.mean(x["completion_tokens"] for x in rawT)
    e["finish_length"] = sum(x["finish_reason"] == "length" for x in rawT)
    p2[T] = e
out["p2"] = p2
out["p2_timing"] = json.load(open(f"{main}/p2_timing.json"))

x = [float(T) for T in temps]
fig, ax = plt.subplots(figsize=(5.2, 3.6))
y1 = [p2[T]["pass@1"] for T in temps]
s1 = [p2[T]["pass@1_se"] for T in temps]
ax.errorbar(x, y1, yerr=s1, marker="o", capsize=4, label="pass@1")
x5 = [float(T) for T in temps[1:]]
y5 = [p2[T]["pass@5"] for T in temps[1:]]
s5 = [p2[T]["pass@5_se"] for T in temps[1:]]
ax.errorbar(x5, y5, yerr=s5, marker="s", capsize=4, label="pass@5 (n=5)")
ax.set_xlabel("temperature")
ax.set_ylabel("score on the first 50 HumanEval problems")
ax.set_xticks(x)
ax.set_ylim(0, 1)
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(f"{figdir}/p2_temperature.png", dpi=200)


# ---------------- problems 3, 4, 5 ----------------
def read(prefix):
    j = json.load(open(prefix + ".json"))
    t = float(re.search(r"Total Time:([0-9.]+)s", open(prefix + ".time").read()).group(1))
    return j["usage"]["completion_tokens"], t, j["choices"][0]["message"]["content"]


def spec_counts(path):
    d = {}
    if os.path.exists(path):
        for line in open(path):
            k, v = line.rsplit(" ", 1)
            name = k.split("{")[0]
            if name.endswith("_total"):
                d[name] = d.get(name, 0) + float(v)
    return d


def bench(b):
    r = {}
    tok, t, _ = read(f"{b}/p3_warmup")
    r["p3_warmup"] = {"tokens": tok, "time_s": t, "otps": tok / t}
    reps = [read(f"{b}/p3_{i}") for i in range(1, 8)]
    r["p3"] = {"tokens": [x[0] for x in reps], "time_s": [round(x[1], 3) for x in reps],
               "otps": [round(x[0] / x[1], 2) for x in reps],
               "median_otps": statistics.median(x[0] / x[1] for x in reps),
               "distinct_outputs": len({x[2] for x in reps})}
    r["p4"] = {}
    prev = spec_counts(f"{b}/p3_metrics.txt")
    for d in sorted(glob.glob(f"{b}/c*_r*"), key=lambda d: (int(re.search(r"_r(\d+)", d).group(1)),
                                                             int(re.search(r"/c(\d+)_", d).group(1)))):
        c, rep = map(int, re.search(r"c(\d+)_r(\d+)", d).groups())
        t0, t1 = map(float, open(f"{d}/wall").read().split())
        files = sorted(glob.glob(f"{d}/p4_*.json"))
        items = [read(f[:-5]) for f in files]
        tot = sum(x[0] for x in items)
        e = {"rep": rep, "wall_s": t1 - t0, "total_tokens": tot, "n": len(items),
             "agg_otps": tot / (t1 - t0),
             "median_req_otps": statistics.median(x[0] / x[1] for x in items),
             "outputs": {os.path.basename(f): x[2] for f, x in zip(files, items)}}
        cur = spec_counts(f"{d}/metrics.txt")
        if cur:
            dd = {k: cur.get(k, 0) - prev.get(k, 0) for k in cur}
            drafts = dd.get("vllm:spec_decode_num_drafts_total", 0)
            draft_tok = dd.get("vllm:spec_decode_num_draft_tokens_total", 0)
            acc = dd.get("vllm:spec_decode_num_accepted_tokens_total", 0)
            e["spec"] = {"drafts": drafts, "draft_tokens": draft_tok, "accepted": acc,
                         "acceptance_rate": acc / draft_tok if draft_tok else None,
                         "mean_accept_len": 1 + acc / drafts if drafts else None}
            prev = cur
        r["p4"].setdefault(c, []).append(e)
    return r


benches = {}
for b in sorted(glob.glob(f"{res}/*/*/bench")):
    benches["/".join(b.split("/")[-3:-1])] = bench(b)


def slim(r):
    return {"p3_warmup": r["p3_warmup"], "p3": r["p3"],
            "p4": {c: [{k: v for k, v in e.items() if k != "outputs"} for e in es] for c, es in r["p4"].items()}}


out["bench"] = {n: slim(r) for n, r in benches.items()}

# greedy outputs: how many of the 48 match the first c=1 run of the same server
for n, r in benches.items():
    base = r["p4"][1][0]["outputs"]
    for c, es in r["p4"].items():
        for e in es:
            out["bench"][n]["p4"][c][[x["rep"] for x in es].index(e["rep"])]["same_as_c1_r1"] = \
                sum(e["outputs"][k] == base[k] for k in base)
# technique vs baseline, same prompts: identical greedy outputs at c=1
if "p5/baseline" in benches:
    base = benches["p5/baseline"]["p4"][1][0]["outputs"]
    out["p5_same_as_baseline_c1"] = {n: sum(r["p4"][1][0]["outputs"][k] == base[k] for k in base)
                                     for n, r in benches.items() if n.startswith("p5/")}

# problem 4 figure: main job (and the earlier run if present)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.5))
for n, r in benches.items():
    if not n.startswith("main"):
        continue
    for rep in (1, 2):
        cs = sorted(c for c in r["p4"] if any(e["rep"] == rep for e in r["p4"][c]))
        if not cs:
            continue
        ag = [next(e for e in r["p4"][c] if e["rep"] == rep)["agg_otps"] for c in cs]
        pr = [next(e for e in r["p4"][c] if e["rep"] == rep)["median_req_otps"] for c in cs]
        axs[0].plot(cs, ag, marker="o", label=f"round {rep}")
        axs[1].plot(cs, pr, marker="o", label=f"round {rep}")
c1 = statistics.mean(e["agg_otps"] for e in benches["main/baseline"]["p4"][1])
cs = [1, 2, 4, 8, 16]
axs[0].plot(cs, [c1 * c for c in cs], "k:", label="ideal (c x OTPS at c=1)")
axs[0].set_ylim(0, max(60, 1.3 * max(e["agg_otps"] for es in benches["main/baseline"]["p4"].values() for e in es)))
for a in axs:
    a.set_xscale("log", base=2)
    a.set_xticks(cs)
    a.set_xticklabels(cs)
    a.set_xlabel("concurrent requests")
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
axs[0].set_ylabel("aggregate OTPS (tokens/s)")
axs[1].set_ylabel("median per-request OTPS (tokens/s)")
fig.tight_layout()
fig.savefig(f"{figdir}/p4_concurrency.png", dpi=200)

# problem 5 figure
p5 = [n for n in ["p5/baseline", "p5/ngram", "p5/triton", "p5/triton_ngram", "p5/baseline_again"] if n in benches]
if p5:
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for n in p5:
        cs = sorted(benches[n]["p4"])
        ax.plot(cs, [benches[n]["p4"][c][0]["agg_otps"] for c in cs], marker="o", label=n.split("/")[1])
    ax.set_xscale("log", base=2)
    ax.set_xticks(cs)
    ax.set_xticklabels(cs)
    ax.set_xlabel("concurrent requests")
    ax.set_ylabel("aggregate OTPS (tokens/s)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{figdir}/p5_configs.png", dpi=200)

json.dump(out, open(f"{figdir}/numbers.json", "w"), indent=1, default=dict)
print(json.dumps(out, indent=1, default=dict))
