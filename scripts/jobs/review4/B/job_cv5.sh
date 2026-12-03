#!/bin/bash
#SBATCH -J cnncv5
#SBATCH -p amd_a100nv_8
#SBATCH --comment="field=cse;appl=pytorch"
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err
#
# [B] 980508 폴드 모델 5개의 로짓 평균으로 test 채점. 학습하지 않는다(추론만).
# 출력은 cv5_<jobid>/ — 기존 폴더와 파일을 건드리지 않는다.
set -uo pipefail
OUT=${OUT:-cv5_${SLURM_JOB_ID:-local}}
W=${W:-/scratch/ACCOUNT/cnn}
TRAIN_SHA=c87cb1774a5f57c3fe10553871bade669a6dec3f151a1b2d1b48c27e99ff2297
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source /etc/profile.d/modules.sh 2>/dev/null || true
if command -v module >/dev/null 2>&1; then
    module purge 2>/dev/null
    module load "${CONDA_MODULE:-conda/pytorch_2.9.1_cuda12}" || true
    module list 2>&1
fi
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "host=$(hostname) cpus_per_task=${SLURM_CPUS_PER_TASK:-unset}"
echo "SLURM_MEM_PER_NODE=${SLURM_MEM_PER_NODE:-unset}"; free -g 2>&1 | head -3
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv 2>&1 || true

for f in train_cnn1d.py ensemble_analysis.py score_cv5_test.py; do
    [ -f "$f" ] || { echo "FATAL 없음: $f"; exit 1; }
done
H=$(sha256sum train_cnn1d.py | cut -d' ' -f1)
echo "train_cnn1d.py sha256 $H"
[ "$H" = "$TRAIN_SHA" ] || { echo "FATAL train_cnn1d.py 해시가 980508 과 다르다"; exit 1; }
echo "score_cv5_test.py sha256 $(sha256sum score_cv5_test.py | cut -d' ' -f1)"

echo "--- 입력 (읽기만) ---"
for f in "$W/sequences_dev_L2048_slim.parquet" "$W/cnn_meta_slim.parquet" \
         "$W/labels.parquet" "$W/folds_slim.parquet" "$W/vocabulary.json" \
         "$W/annex_f/sequences_L2048_test_slim.parquet" \
         "$W/cnn_foldvocab_980508/cnn1d.parquet"; do
    [ -f "$f" ] && echo "OK  $(stat -c %12s "$f")  $f" || { echo "FATAL 없음: $f"; exit 1; }
done
echo "--- 가중치 (읽기만) ---"
for k in 0 1 2 3 4; do
    f="$W/cnn_foldvocab_980508/ckpt/fold${k}_best.pt"
    [ -f "$f" ] || { echo "FATAL 없음: $f"; exit 1; }
    echo "$(sha256sum "$f")"
done
[ -e "$OUT" ] && { echo "FATAL 출력 폴더가 이미 있다: $OUT"; exit 1; }

python -u score_cv5_test.py \
    --dev-tokens "$W/sequences_dev_L2048_slim.parquet" \
    --test-tokens "$W/annex_f/sequences_L2048_test_slim.parquet" \
    --meta "$W/cnn_meta_slim.parquet" \
    --labels "$W/labels.parquet" \
    --folds "$W/folds_slim.parquet" \
    --vocab-json "$W/vocabulary.json" \
    --ckpt-dir "$W/cnn_foldvocab_980508/ckpt" \
    --ref-oof "$W/cnn_foldvocab_980508/cnn1d.parquet" \
    --out "$OUT" --seq-len 2048 --fold-vocab 5 --eval-batch 512 "$@"
rc=$?
echo "score rc=$rc"
( cd "$OUT" && sha256sum * > SUMS 2>/dev/null; cat SUMS )
echo "=== DONE (rc=$rc) ==="
exit "$rc"
