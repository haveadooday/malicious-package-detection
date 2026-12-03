#!/bin/bash
#SBATCH -J rehearse2
#SBATCH -p 5thEx_cpu
#SBATCH --comment="field=cse;appl=in_house"
#SBATCH --time=00:30:00
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --cpus-per-task=256
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err
#
# 변경된 eval_test.py 로 5모델 예행연습. **test 를 열지 않는다 (dev fold 0만).**
# 출력은 rehearsal_예행연습2/ — 1차 예행연습(rehearsal_예행연습/)과 test_result/ 를
# 건드리지 않는다.
set -uo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source /etc/profile.d/modules.sh 2>/dev/null || true
if command -v module >/dev/null 2>&1; then module load "${CONDA_MODULE:-miniforge}" || true; fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_PREFIX:-$HOME/conda-envs/screen}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "host=$(hostname) nproc=$(nproc) cpus_per_task=${SLURM_CPUS_PER_TASK:-unset}"
echo "1차 산출물 불변 확인 (실행 전):"
sha256sum test_result/SHA256SUMS test_eval/freeze_inputs.json
python -u eval_test.py --mode rehearse --fold 0 \
    --freeze test_eval/freeze_inputs_all5.json \
    --models-dir test_eval/models \
    --out rehearsal_예행연습2 --n-boot 1000 --seed 42 "$@"
rc=$?
echo "rehearse2 rc=$rc"
echo "1차 산출물 불변 확인 (실행 후):"
sha256sum test_result/SHA256SUMS test_eval/freeze_inputs.json
ls -la test_result/DONE rehearsal_예행연습/예행연습_DONE 2>&1
echo "=== DONE (rc=$rc) ==="
exit "$rc"
