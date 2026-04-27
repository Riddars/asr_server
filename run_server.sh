#!/bin/bash
#SBATCH --cpus-per-task=10
#SBATCH -p aichem
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=72:00:00
#SBATCH --error=server.err
#SBATCH --output=server.log
export CUDA_VISIBLE_DEVICES=3
cd /mnt/tank/scratch/asarkisyan/asr_project
source /mnt/tank/scratch/asarkisyan/miniconda3/etc/profile.d/conda.sh
conda activate asr

python server.py &
sleep 15
python tunnel.py