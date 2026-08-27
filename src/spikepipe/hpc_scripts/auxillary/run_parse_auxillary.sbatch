#!/bin/bash
#SBATCH --job-name=auxproc
#SBATCH --output=auxproc_%j.out
#SBATCH --error=auxproc_%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00

module load miniconda/23.10.0
source ~/.bashrc
conda activate auxproc

CONFIG="$1"
python -u ~/auxproc/parse_auxillary.py --config "$CONFIG"