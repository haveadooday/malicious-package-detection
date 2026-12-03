#!/bin/bash
#SBATCH -J evaltest
#SBATCH -p 5thEx_cpu
#SBATCH --comment="field=cse;appl=in_house"
#SBATCH --time=00:30:00
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --cpus-per-task=256
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err
#
# 2단계 본 평가: test 28,994행의 **첫 열람**. FREEZE.md 동결(e422aee6…) 이후에만 돈다.
# 학습은 없다 — freeze_inputs.json 의 sha256 을 검증한 뒤 .cbm 4개를 적재해 예측만 한다.
# 출력은 test_result/ — rehearsal_예행연습/·tuning_v2/·test_eval/ 와 겹치지 않는다.
set -uo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source /etc/profile.d/modules.sh 2>/dev/null || true
if command -v module >/dev/null 2>&1; then module load "${CONDA_MODULE:-miniforge}" || true; fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_PREFIX:-$HOME/conda-envs/screen}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "host=$(hostname) nproc=$(nproc) cpus_per_task=${SLURM_CPUS_PER_TASK:-unset}"
python -u eval_test.py --mode test \
    --freeze test_eval/freeze_inputs.json \
    --models-dir test_eval/models \
    --out test_result --n-boot 1000 --seed 42 "$@"
rc=$?
echo "eval rc=$rc"
echo "=== 재실행 거부 확인 ==="
python -u eval_test.py --mode test \
    --freeze test_eval/freeze_inputs.json --out test_result 2>&1 | tail -3
echo "두번째 실행 종료코드=$? (3이면 거부 정상)"
echo "=== DONE (rc=$rc) ==="
exit "$rc"
