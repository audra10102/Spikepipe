#!/bin/bash
#SBATCH --job-name=io_local_vs_ceph
#SBATCH --output=io_local_vs_ceph_%j.out
#SBATCH --error=io_local_vs_ceph_%j.err
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00

set -e

echo "======================================"
echo "JobID: $SLURM_JOB_ID"
echo "Node:  $(hostname)"
date
echo "======================================"
echo

# ---- Adjust to your Ceph file ----
DATAFILE="/ceph/akrami/Edmund/Data/Touchscreen_pSWM/ephys/pre_sort/EC19/2025-10-19_11-19-44/for_ks/data.bin"

# 64MB × 32 = 2 GiB
BS="64M"
COUNT="32"

# Create local job-specific tmp dir
LOCAL_TMP="/tmp/$USER/$SLURM_JOB_ID"
mkdir -p "$LOCAL_TMP"

echo "Local tmp: $LOCAL_TMP"
df -h "$LOCAL_TMP"
echo

echo "=== 1) Ceph READ (2 GiB) → /dev/null ==="
time dd if="$DATAFILE" of=/dev/null bs="$BS" count="$COUNT" status=progress
echo

echo "=== 2) Ceph → LOCAL COPY (2 GiB) ==="
time dd if="$DATAFILE" of="$LOCAL_TMP/test_2g.bin" bs="$BS" count="$COUNT" status=progress
echo

echo "=== 3) LOCAL READ (2 GiB) → /dev/null ==="
time dd if="$LOCAL_TMP/test_2g.bin" of=/dev/null bs="$BS" count="$COUNT" status=progress
echo

# Clean up
rm -f "$LOCAL_TMP/test_2g.bin"
rmdir "$LOCAL_TMP" 2>/dev/null || true

echo
echo "Test complete"
echo "======================================"
