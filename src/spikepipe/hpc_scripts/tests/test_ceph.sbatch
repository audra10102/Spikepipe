#!/bin/bash
#SBATCH --job-name=ceph_io_test
#SBATCH --output=ceph_io_%j.out
#SBATCH --error=ceph_io_%j.err
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00

set -e

echo "======================================"
echo "Ceph IO Test (1GB sample)"
echo "JobID: $SLURM_JOB_ID"
echo "Node:  $(hostname)"
date
echo "======================================"

# ---- CHANGE THIS if needed ----
DATAFILE="/ceph/akrami/Edmund/Data/Touchscreen_pSWM/ephys/pre_sort/EC19/2025-10-19_11-19-44/for_ks/data.bin"

echo
echo "File info:"
ls -lh "$DATAFILE"

echo
echo "--------------------------------------"
echo "1) Reading 1GB from Ceph → /dev/null"
echo "--------------------------------------"

# 64MB × 16 = 1024MB ≈ 1GB
time dd if="$DATAFILE" of=/dev/null bs=64M count=16 status=progress

echo
echo "--------------------------------------"
echo "2) Copying 1GB from Ceph → local scratch"
echo "--------------------------------------"

SCRATCH_DIR="${SLURM_TMPDIR:-/tmp}"
echo "Scratch dir: $SCRATCH_DIR"

time dd if="$DATAFILE" of="$SCRATCH_DIR/test_1gb.bin" bs=64M count=16 status=progress

echo
echo "======================================"
echo "Test complete"
echo "======================================"
