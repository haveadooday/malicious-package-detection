#!/bin/bash
#SBATCH -J evaltest_e
#SBATCH -p 5thEx_cpu
#SBATCH --comment="field=cse;appl=in_house"
#SBATCH --time=00:30:00
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err
#
# 2차 열람: (e) 튜닝본 확인 평가 **1회**. 사전 등록 = ANNEX_E.md (084c8bda…).
# 학습 없음 — freeze_inputs_e.json 의 sha256 검증 후 .cbm 적재해 예측만 한다.
# 출력은 test_result_e/ — 1차 산출물 test_result/ 과 그 DONE 을 건드리지 않는다.
set -uo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source /etc/profile.d/modules.sh 2>/dev/null || true
if command -v module >/dev/null 2>&1; then module load "${CONDA_MODULE:-miniforge}" || true; fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_PREFIX:-$HOME/conda-envs/screen}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "host=$(hostname) nproc=$(nproc) cpus_per_task=${SLURM_CPUS_PER_TASK:-unset}"
echo "1차 산출물 불변 확인 (실행 전):"
B=$(sha256sum test_result/SHA256SUMS test_eval/freeze_inputs.json); echo "$B"
python -u eval_test.py --mode test \
    --freeze test_eval/freeze_inputs_e.json \
    --models-dir test_eval/models \
    --out test_result_e --n-boot 1000 --seed 42 "$@"
rc=$?
echo "eval_e rc=$rc"
echo "=== 재실행 거부 확인 ==="
python -u eval_test.py --mode test \
    --freeze test_eval/freeze_inputs_e.json --out test_result_e 2>&1 | tail -3
echo "두번째 실행 종료코드=$? (3이면 거부 정상)"
echo "1차 산출물 불변 확인 (실행 후):"
A=$(sha256sum test_result/SHA256SUMS test_eval/freeze_inputs.json); echo "$A"
[ "$B" = "$A" ] && echo "=> 1차 산출물 불변 확인" || { echo "경고: 1차 산출물이 변했다"; rc=9; }
ls -la test_result/DONE test_result_e/DONE 2>&1
echo "=== DONE (rc=$rc) ==="
exit "$rc"
