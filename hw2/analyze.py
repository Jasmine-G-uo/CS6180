import glob
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUNS = ["dense", "e4k1", "e4k1_b1", "e4k1_b3", "e4k1_b10", "e4k1_b30", "e4k1_b100",
        "e4k1_b0_seed1", "e4k1_b1_seed1", "e4k1_b10_seed1", "e8k2", "e16k4", "e32k8"]
E = {"dense": 1, "e8k2": 8, "e16k4": 16, "e32k8": 32}
data = {}
for d in RUNS:
    t = sorted(glob.glob(f"logs/{d}/*.txt"))[-1][:-4]
    a = EventAccumulator(t, size_guidance={"scalars": 0})
    a.Reload()
    s = {tag: (np.array([e.step for e in a.Scalars(tag)]), np.array([e.value for e in a.Scalars(tag)]))
         for tag in a.Tags()["scalars"]}
    data[d] = s

def val_at_time(d, T):
    st, v = data[d]["val/loss"]
    ts, tv = data[d]["train/time_ms"]
    tmap = dict(zip(ts, tv))
    times = np.array([tmap.get(x, np.nan) for x in st]) / 1000
    ok = ~np.isnan(times)
    return float(np.interp(T, times[ok], v[ok])), times[ok][-1]

print("== val loss at selected steps")
for d in RUNS:
    st, v = data[d]["val/loss"]
    m = dict(zip(st, v))
    print(d, [round(float(m[k]), 4) for k in (1000, 2000, 3000, 5000, 7000, 8000, 9000, 10000)])

print("== router stats (mean of last 20 evals); aux grad is unscaled (x0.01 in training)")
for d in RUNS:
    if d == "dense":
        continue
    s = data[d]
    nl = len([k for k in s if k.startswith("router/grad_norm_ce/")])
    ce = [s[f"router/grad_norm_ce/layer_{l}"][1][-20:].mean() for l in range(nl)]
    ax = [s[f"router/grad_norm_aux/layer_{l}"][1][-20:].mean() for l in range(nl)]
    ce_all = np.mean([s[f"router/grad_norm_ce/layer_{l}"][1][1:].mean() for l in range(nl)])
    ax_all = np.mean([s[f"router/grad_norm_aux/layer_{l}"][1][1:].mean() for l in range(nl)])
    ent = s["val/router_entropy"][1]
    ne = E.get(d, 4)
    bal = np.array([s[f"train/expert_balance/{e}"][1][-500:].mean() * ne for e in range(ne)])
    # per-layer final utilization (val)
    lay = []
    for l in range(nl):
        u = np.array([s[f"val/expert_balance/layer_{l}/{e}"][1][-1] * ne for e in range(ne)])
        lay.append((round(u.min(), 2), round(u.max(), 2)))
    print(f"{d}: ce_last={np.round(ce,4).tolist()} aux_last={np.round(ax,4).tolist()} "
          f"ce_mean_all={ce_all:.4f} 0.01*aux_mean_all={0.01*ax_all:.5f} "
          f"entropy[1k,5k,end]={ent[8]:.3f},{ent[40]:.3f},{ent[-1]:.3f} "
          f"util_avg_layers[min,max]={bal.min():.3f},{bal.max():.3f} util_per_layer_minmax={lay}")

print("== equal wall-clock")
for T_run in ["dense", "e4k1_b10"]:
    _, T = val_at_time(T_run, 0)
    print(f"time budget = final time of {T_run} = {T/3600:.3f} h")
    for d in ["dense", "e4k1", "e4k1_b10", "e8k2", "e16k4", "e32k8"]:
        v, tend = val_at_time(d, T)
        print(f"   {d}: val@T={v:.4f} (run ends at {tend/3600:.3f} h)")
