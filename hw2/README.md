# HW2 MoE Training

All runs use the course starter code (`moe_homework`: `train_gpt_moe.py`, `run.sh`,
`plot_runs.py`) without any change. The starter code is not copied here. This folder has
my run commands, analysis script, logs and figures.

Setup: 4-layer GPT, d=768, 10000 steps x 32,768 tokens (about 328M tokens of fineweb),
Muon + AdamW, load-balancing loss coefficient 0.01, one V100-SXM2 GPU per run on the
Northeastern Explorer cluster.

## Files

| file | content |
|---|---|
| `submit_all.sh` | the `sbatch` commands of all 13 runs |
| `plots.sh` | the `plot_runs.py` commands for every figure, then `analyze.py` |
| `analyze.py` | router statistics, expert utilization per layer, validation loss at equal wall-clock time |
| `analysis_output.txt` | output of `plots.sh` (summary tables of `plot_runs.py` and `analyze.py`) |
| `logs/<run>.txt` | training log of each run (config, parameter counts, train/val loss every step). The copy of the source code that the script writes at the top of the log is removed. |
| `figures/q2a ... q4/` | figures for each question, `figures/all/` has all runs together |

```
bash submit_all.sh                  # on the login node, from inside moe_homework
srun -p short --pty bash            # plotting must run on a compute node
bash plots.sh
```

## Results

Final validation loss after 10000 steps. Parameter counts exclude the embedding and `lm_head`.

| run | E | k | expert hidden | b | seed | total / active params | final val loss | ms/step |
|---|---|---|---|---|---|---|---|---|
| dense | 1 | 1 | 3072 | - | 0 | 28.31M / 28.31M | 3.8656 | 1358 |
| e4k1 | 4 | 1 | 3072 | 0 | 0 | 84.95M / 28.32M | 3.8539 | 1528 |
| e4k1_b0_seed1 | 4 | 1 | 3072 | 0 | 1 | 84.95M / 28.32M | 3.8658 | 1513 |
| e4k1_b1 | 4 | 1 | 3072 | 1 | 0 | 84.95M / 28.32M | 3.9919 | 1491 |
| e4k1_b1_seed1 | 4 | 1 | 3072 | 1 | 1 | 84.95M / 28.32M | 3.9821 | 1542 |
| e4k1_b3 | 4 | 1 | 3072 | 3 | 0 | 84.95M / 28.32M | 3.9017 | 1540 |
| e4k1_b10 | 4 | 1 | 3072 | 10 | 0 | 84.95M / 28.32M | 3.8488 | 1513 |
| e4k1_b10_seed1 | 4 | 1 | 3072 | 10 | 1 | 84.95M / 28.32M | 3.8439 | 1550 |
| e4k1_b30 | 4 | 1 | 3072 | 30 | 0 | 84.95M / 28.32M | 3.8860 | 1522 |
| e4k1_b100 | 4 | 1 | 3072 | 100 | 0 | 84.95M / 28.32M | 3.9043 | 1513 |
| e8k2 | 8 | 2 | 1536 | 0 | 0 | 84.96M / 28.34M | 3.8189 | 1533 |
| e16k4 | 16 | 4 | 768 | 0 | 0 | 84.98M / 28.36M | 3.8122 | 1658 |
| e32k8 | 32 | 8 | 384 | 0 | 0 | 85.03M / 28.41M | 3.8687 | 1794 |

- The best null expert bias for E=4, k=1 is b=10 (both seeds). Two seeds of the same
  config differ by up to about 0.01.
- Per token, E=4, k=1, b=10 beats the dense model by about 0.5%, but each step is 11% slower,
  so dense is better at equal wall-clock time.
- E=16, k=4 and E=8, k=2 are the best per token, and E=8, k=2 is the best per wall-clock time.
