#!/bin/bash
#SBATCH --job-name=qwen_pure
#SBATCH --output=qwen_%j.out
#SBATCH --error=qwen_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00

module load cuda/12.1
source activate vllm_env

python run_qwen_pure.py