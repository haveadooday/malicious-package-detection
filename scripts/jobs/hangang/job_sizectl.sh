#!/bin/bash
#SBATCH -J sizectl
#SBATCH -p 5thEx_cpu
#SBATCH --comment="field=cse;appl=in_house"
#SBATCH --time=02:00:00
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --cpus-per-task=256
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err
#
# 크기 신호 통제: 86피처 재학습(113,251행 기준선) + 88피처(= 86 + seq_len + oov_ratio).
# **dev 전용 — test 를 읽지 않는다.** 1297103(표3·표2)과 별도 잡이다.
set -uo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source /etc/profile.d/modules.sh 2>/dev/null || true
if command -v module >/dev/null 2>&1; then module load "${CONDA_MODULE:-miniforge}" || true; fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_PREFIX:-$HOME/conda-envs/screen}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "host=$(hostname) nproc=$(nproc) cpus_per_task=${SLURM_CPUS_PER_TASK:-unset}"
echo "불변 확인 (실행 전):"
sha256sum test_eval/freeze_inputs.json test_result/SHA256SUMS seqlen_nunk.parquet
python -u size_control.py --out size_control "$@"
rc=$?
echo "size_control rc=$rc"
echo "불변 확인 (실행 후):"
sha256sum test_eval/freeze_inputs.json test_result/SHA256SUMS seqlen_nunk.parquet
echo "=== DONE (rc=$rc) ==="
exit "$rc"
