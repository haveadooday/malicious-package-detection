#!/bin/bash
#SBATCH -J cnnfv
#SBATCH -p amd_a100nv_8
#SBATCH --comment="field=cse;appl=pytorch"
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err
#
# 폴드별 어휘 1D-CNN. dev(cnn_use=True 113,251행)만 쓴다. **test 를 열지 않는다.**
# --fold-vocab 5 : 학습 폴드에서 5회 미만인 토큰 id 를 학습·평가 양쪽에서 UNK.
#   한계: 저장된 input_ids 는 이미 전역 어휘(min_freq=5, dev 전체)를 통과한
#   결과라 더 지우는 것만 가능하다. 누수를 줄이지만 제거하지는 않는다.
# 출력은 cnn_foldvocab_<jobid>/ — cnn_real_980103/ 을 건드리지 않는다.
set -uo pipefail
OUT=${OUT:-cnn_foldvocab_${SLURM_JOB_ID:-local}}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source /etc/profile.d/modules.sh 2>/dev/null || true
if command -v module >/dev/null 2>&1; then
    module purge 2>/dev/null
    module load "${CONDA_MODULE:-conda/pytorch_2.9.1_cuda12}" || true
    module list 2>&1
fi
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "host=$(hostname) cpus_per_task=${SLURM_CPUS_PER_TASK:-unset}"
echo "nproc=$(nproc)  affinity=$(taskset -cp $$ 2>/dev/null | sed 's/.*: //')"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv 2>&1 || echo "nvidia-smi 없음"
echo "train_cnn1d.py sha256 $(sha256sum train_cnn1d.py | cut -d' ' -f1)"

python -u train_cnn1d.py \
    --tokens sequences_dev_L2048_slim.parquet --token-col input_ids \
    --meta cnn_meta_slim.parquet --vocab-json vocabulary.json \
    --folds folds_slim.parquet --labels labels.parquet \
    --out "$OUT" --seq-len 2048 --contrast --fold-vocab 5 \
    --max-epochs 20 --patience 3 --inner-frac 0.15 \
    --n-boot 1000 --seed 42 "$@"
rc=$?
echo "train rc=$rc"

DEST="$HOME/cnn_runs/${SLURM_JOB_ID:-local}"
mkdir -p "$DEST"
cp -r "$OUT"/*.parquet "$OUT"/*.csv "$OUT"/*.json "$DEST"/ 2>/dev/null
cp "cnnfv.${SLURM_JOB_ID:-local}.out" "$DEST"/ 2>/dev/null
( cd "$DEST" && sha256sum * > SHA256SUMS 2>/dev/null )
echo "회수: $DEST"; ls -la "$DEST" 2>&1
echo "=== DONE (rc=$rc) ==="
exit "$rc"
