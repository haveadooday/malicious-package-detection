#!/bin/bash
#SBATCH -J cnnfinal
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
# 최종 CNN: 개발 데이터 cnn_use=True 113,251행 전체로 1회 학습하고
# test 토큰열(28,994행)을 채점한다. 폴드를 쓰지 않고 전역 어휘 50,000 을 쓴다.
#
# test 쪽 입력은 [sha256, input_ids] 뿐이다. 라벨·이름·경로·출처는 올리지 않았다.
# 라벨 결합과 결합 점수 계산은 PC 에서만 한다. 이 잡은 점수만 만든다.
#
# 출력은 cnn_final_<jobid>/ — 기존 cnn_real_980103/, cnn_foldvocab_980508/ 을 건드리지 않는다.
set -uo pipefail
OUT=${OUT:-cnn_final_${SLURM_JOB_ID:-local}}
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
# 메모리: X (142,245 x 2048 int32) 약 1.17GB + 드문 id 처리용 x_src 사본 약 1.17GB
# + 학습 구간 int64 텐서 약 1.6GB. 980508 잡과 같은 구조이고 test 행만큼(+0.47GB) 늘어난다.
echo "mem_total=$(free -g | awk '/^Mem:/{print $2}')G  mem_avail=$(free -g | awk '/^Mem:/{print $7}')G"
echo "SLURM_MEM_PER_NODE=${SLURM_MEM_PER_NODE:-unset} SLURM_MEM_PER_CPU=${SLURM_MEM_PER_CPU:-unset}"
for f in train_cnn1d.py train_cnn_final.py ensemble_analysis.py \
         sequences_L2048_test_slim.parquet vocabulary.json; do
    echo "$(sha256sum "$f" 2>/dev/null | cut -d' ' -f1)  $f"
done

python -u train_cnn_final.py \
    --dev-tokens sequences_dev_L2048_slim.parquet \
    --test-tokens sequences_L2048_test_slim.parquet \
    --meta cnn_meta_slim.parquet \
    --labels labels.parquet \
    --folds folds_slim.parquet \
    --vocab-json vocabulary.json \
    --token-col input_ids \
    --out "$OUT" \
    --seq-len 2048 --fold-vocab 5 --max-epochs 20 --patience 3 --inner-frac 0.15 \
    --seed 42 "$@"
rc=$?
echo "rc=$rc"
echo "회수할 것: $OUT/test_scores.parquet, $OUT/test_score_stats.json, $OUT/ckpt/fold0_best.pt"
exit $rc
