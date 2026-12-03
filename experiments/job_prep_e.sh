#!/bin/bash
#SBATCH -J prepe
#SBATCH -p 5thEx_cpu
#SBATCH --comment="field=cse;appl=in_house"
#SBATCH --time=02:00:00
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --cpus-per-task=256
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err
#
# (e) dev 산출물 + dev OOF 생태계별 FPR/Recall. **dev 전용 — test 를 읽지 않는다.**
# FREEZE.md 와 test_eval/freeze_inputs.json 은 읽기만 한다.
# 자원은 tunev2 잡과 동일하게 맞춘다 (폴드당 ~95초 실측 조건).
set -uo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source /etc/profile.d/modules.sh 2>/dev/null || true
if command -v module >/dev/null 2>&1; then module load "${CONDA_MODULE:-miniforge}" || true; fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_PREFIX:-$HOME/conda-envs/screen}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "host=$(hostname) nproc=$(nproc) cpus_per_task=${SLURM_CPUS_PER_TASK:-unset}"
BEFORE=$(sha256sum FREEZE.md 2>/dev/null; sha256sum test_eval/freeze_inputs.json)
echo "실행 전:"; echo "$BEFORE"
python -u prep_e.py --out test_eval --seed 42 "$@"
rc=$?
echo "prep_e rc=$rc"
echo "실행 후 (원본 불변 확인):"
AFTER=$(sha256sum FREEZE.md 2>/dev/null; sha256sum test_eval/freeze_inputs.json)
echo "$AFTER"
[ "$BEFORE" = "$AFTER" ] && echo "=> 원본 고정 파일 불변 확인" || { echo "경고: 원본이 변했다"; rc=9; }
echo "=== DONE (rc=$rc) ==="
exit "$rc"
