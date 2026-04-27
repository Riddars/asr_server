#!/bin/bash
#SBATCH --cpus-per-task=10
#SBATCH -p aichem
#SBATCH --gres=gpu:1
#SBATCH --mem=27G
#SBATCH --time=01:00:00
#SBATCH --error=vibevoice.err
#SBATCH --output=vibevoice.log
export CUDA_VISIBLE_DEVICES=3
cd /mnt/tank/scratch/asarkisyan/asr_project
source /mnt/tank/scratch/asarkisyan/miniconda3/etc/profile.d/conda.sh
conda activate asr
python test_vibevoice.py