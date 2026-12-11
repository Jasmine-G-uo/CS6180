# Homework 3: serving Qwen1.5-MoE-A2.7B-Chat with vllm on a V100

Run on Explorer, one Tesla V100-SXM2-32GB per job, vllm 0.11.0.

| file | what it does |
|---|---|
| `run_job.sh` | Slurm job. `MODE=main`: server as in the handout, then `bench.sh` (problems 3-4), `p1_humaneval.py`, `p2_temperature.py`, `score.py`. `MODE=p5`: baseline and each technique benchmarked one after the other in the same job. |
| `common.py` | prompt, request helper, code extraction |
| `p1_humaneval.py` | problem 1: all 164 problems, one at a time, T=0 |
| `p2_temperature.py` | problem 2: first 50 problems, T=0 (n=1) and T=0.2/0.5/0.8 (n=5) |
| `score.py` | runs the human-eval harness (inside the compute job) |
| `make_requests.py` | fixed request bodies for problems 3-5 (`reqs/`, and `reqs_rp1/` with `repetition_penalty=1.0` for problem 5) |
| `bench.sh` | curl timing: warm-up + 7 repeats (problem 3), 48 requests at each concurrency with `xargs -P` (problems 4-5) |
| `patch/sitecustomize.py` | raises torch.compile's recompile limit for the server (FlexAttention crashed after 8 recompiles) |
| `score_p5.py`, `score_p5_job.sh` | problem 5 accuracy check: scores the c=1 answers of every P5 config with human-eval (CPU job) |
| `make_figures.py` | tables and plots in `figures/` from `results/` |
| `analyze_bench.py` | quick OTPS summary of one or more bench directories |

Usage:
```
sbatch -p courses-gpu run_job.sh main
sbatch -p courses-gpu run_job.sh p5
python make_figures.py results figures
```

`results/` and `logs/` are the final run. `results_run1/` is the first run, whose server crashed
during problem 1 (its benchmark data is cited in the write-up).
