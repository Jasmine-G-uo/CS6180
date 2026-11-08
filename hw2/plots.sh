source .moe_venv/bin/activate
python plot_runs.py logs/e4k1 --out plots/q2a
python plot_runs.py logs/e4k1 logs/e4k1_b1 logs/e4k1_b3 logs/e4k1_b10 logs/e4k1_b30 logs/e4k1_b100 --out plots/q2b
python plot_runs.py logs/e4k1 logs/e4k1_b10 --out plots/q2c
python plot_runs.py logs/dense logs/e4k1_b10 logs/e4k1 --labels dense "E=4, k=1, b=10" "E=4, k=1, b=0" --out plots/q3
python plot_runs.py logs/e4k1_b10 logs/e8k2 logs/e16k4 logs/e32k8 --labels "E=4, k=1, b=10" "E=8, k=2" "E=16, k=4" "E=32, k=8" --out plots/q4
python plot_runs.py logs/dense logs/e4k1 logs/e4k1_b1 logs/e4k1_b3 logs/e4k1_b10 logs/e4k1_b30 logs/e4k1_b100 logs/e4k1_b0_seed1 logs/e4k1_b1_seed1 logs/e4k1_b10_seed1 logs/e8k2 logs/e16k4 logs/e32k8 --labels dense "E4k1 b0" "E4k1 b1" "E4k1 b3" "E4k1 b10" "E4k1 b30" "E4k1 b100" "E4k1 b0 s1" "E4k1 b1 s1" "E4k1 b10 s1" E8k2 E16k4 E32k8 --out plots/all
python analyze.py
