#!/bin/bash
#SBATCH --job-name=v9.3_train
#SBATCH --account=beqw-tgirails
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=40
#SBATCH --mem=256G
#SBATCH --time=3-00:00:00
#SBATCH --output=/u/ahmadmoo/evtween_v9.3/logs/%x_%j.out
# v9.3 main run: 2 H100 (DDP), config.yaml (from abl_nonote's snap_38k, 30k steps, batch 24 per GPU) -> runs/v9.3.
# Resubmitting resumes from runs/v9.3/last.pt. The training data is copied to the node's local NVMe (/tmp) first: reading it
# from /u stalls the GPUs when /u is busy (v9.23 ablations, jobs 672051-4)
unset PYTHONSAFEPATH PYTHONNOUSERSITE PYTHONDONTWRITEBYTECODE
export HOME=/u/ahmadmoo TMPDIR=/tmp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=/u/ahmadmoo/evtween_v9.3
PY=/u/ahmadmoo/.conda/envs/structgeo/bin/python
LOCAL=/tmp/evtween_v93_$SLURM_JOB_ID
trap 'rm -rf $LOCAL' EXIT
trap 'rm -rf $LOCAL; exit 143' TERM
mkdir -p $LOCAL/data $LOCAL/run
SPLITS=(hqevfi/train hqevfi/test bsergb/train bsergb/val eds/train eds/test)
tic=$(date +%s)
( cd /u/ahmadmoo/data && find "${SPLITS[@]}" -type f -print0 | xargs -0 -n 128 -P 16 cp --parents -t $LOCAL/data ) || { echo "STAGE FAIL"; exit 1; }
n_src=$(cd /u/ahmadmoo/data && find "${SPLITS[@]}" -type f | wc -l); n_dst=$(cd $LOCAL/data && find "${SPLITS[@]}" -type f | wc -l)
b_src=$(cd /u/ahmadmoo/data && find "${SPLITS[@]}" -type f -printf '%s\n' | awk '{s+=$1} END {print s}')
b_dst=$(cd $LOCAL/data && find "${SPLITS[@]}" -type f -printf '%s\n' | awk '{s+=$1} END {print s}')
echo "staged $n_dst / $n_src files, $b_dst / $b_src bytes to $LOCAL/data in $(( $(date +%s) - tic )) s"
[ "$n_src" = "$n_dst" ] && [ "$b_src" = "$b_dst" ] || { echo "STAGE MISMATCH"; exit 1; }
ln -s $LOCAL/data $LOCAL/run/data
mkdir -p $R/runs; ln -s $R/runs $LOCAL/run/runs
echo "$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd,) | $(git -C $R log --oneline -1)"
cd $LOCAL/run
$PY -m torch.distributed.run --standalone --nproc_per_node 2 $R/train.py $R/config.yaml "$@" &
wait $!
