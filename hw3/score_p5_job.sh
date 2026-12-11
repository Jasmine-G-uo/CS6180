#!/bin/bash
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH -o logs/score_p5-%j.out
cd /scratch/guo.jiayin/hw3
module load python/3.13.5
source vllm/bin/activate
export PYTHONPATH=$PWD/human-eval:$PWD
python score_p5.py results/p5
