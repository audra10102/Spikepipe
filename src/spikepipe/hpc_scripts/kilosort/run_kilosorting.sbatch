#!/bin/bash
#SBATCH --job-name=kilosort4
#SBATCH --output=kilosort_%j.out
#SBATCH --error=kilosort_%j.err
#SBATCH --partition gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1


echo "JobID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
date


# -------------------------
# Load miniconda
# -------------------------
module load miniconda/23.10.0

# Ensure conda command exists
source ~/.bashrc

# -------------------------
# Activate environment
# -------------------------
conda activate kilosort4

echo "PWD in job: $(pwd)"
ls -l my_kilosorter.py


# -------------------------
# Run spike sorting
# -------------------------
python -u my_kilosorter.py
