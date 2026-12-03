#!/bin/bash
#SBATCH -J tbl32
#SBATCH -p 5thEx_cpu
#SBATCH --comment="field=cse;appl=in_house"
#SBATCH --time=10:00:00
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --cpus-per-task=256
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err
#
# 표 3 (10종) + 표 2 (CatBoost 특징군 제거). **dev 전용 — test 를 읽지 않는다.**
# 게이트: catboost 재현값이 동결 (a) 0.996237 과 다르면 스크립트가 멈춘다.
set -uo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source /etc/profile.d/modules.sh 2>/dev/null || true
if command -v module >/dev/null 2>&1; then module load "${CONDA_MODULE:-miniforge}" || true; fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_PREFIX:-$HOME/conda-envs/screen}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "host=$(hostname) nproc=$(nproc) cpus_per_task=${SLURM_CPUS_PER_TASK:-unset}"
echo "불변 확인 (실행 전):"
sha256sum test_eval/freeze_inputs.json test_result/SHA256SUMS
python -u table3_table2.py --out table32 --n-boot 1000 "$@"
rc=$?
echo "table32 rc=$rc"
echo "불변 확인 (실행 후):"
sha256sum test_eval/freeze_inputs.json test_result/SHA256SUMS
echo "=== DONE (rc=$rc) ==="
exit "$rc"
