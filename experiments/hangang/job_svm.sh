#!/bin/bash
#SBATCH -J svmfull
#SBATCH -p 5thEx_cpu
#SBATCH --comment="field=cse;appl=in_house"
#SBATCH --time=24:00:00
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --cpus-per-task=256
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err
#
# SVM RBF 전량 학습 (근사 없음). **dev 전용 — test 를 읽지 않는다.**
# libsvm 은 단일 스레드다. --exclusive 의 실익은 메모리(cache_size)뿐이다.
# 폴드별 체크포인트가 있어 24시간에 걸려도 끝난 폴드는 보존된다 (재제출하면 이어서).
set -uo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source /etc/profile.d/modules.sh 2>/dev/null || true
if command -v module >/dev/null 2>&1; then module load "${CONDA_MODULE:-miniforge}" || true; fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_PREFIX:-$HOME/conda-envs/screen}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "host=$(hostname) nproc=$(nproc) cpus_per_task=${SLURM_CPUS_PER_TASK:-unset}"
echo "메모리:"; free -g | head -2
echo "불변 확인 (실행 전):"
sha256sum test_eval/freeze_inputs.json test_result/SHA256SUMS
python -u svm_full.py --out svm_full "$@"
rc=$?
echo "svm_full rc=$rc"
echo "불변 확인 (실행 후):"
sha256sum test_eval/freeze_inputs.json test_result/SHA256SUMS
ls -la svm_full/ svm_full/ckpt/ 2>&1
echo "=== DONE (rc=$rc) ==="
exit "$rc"
