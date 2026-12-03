#!/bin/bash
#SBATCH -J cnnrg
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
# [A] 토큰열 기준 분할(R2)에서 폴드별 어휘 1D-CNN 재학습.
# job_cnn_foldvocab.sh (980508) 과 학습 인자가 같다. 바뀐 것은 --folds 파일뿐이다.
# dev(cnn_use=True 113,251행)만 쓴다. test 를 열지 않는다.
# 출력은 cnn_regroup_<jobid>/ — 기존 폴더와 파일을 건드리지 않는다.
set -uo pipefail
OUT=${OUT:-cnn_regroup_${SLURM_JOB_ID:-local}}
FOLDS=${FOLDS:-folds_regroupR2_slim.parquet}
TK_SRC=${TK_SRC:-../sequences_dev_L2048_slim.parquet}
META=${META:-../cnn_meta_slim.parquet}
LABELS=${LABELS:-../labels.parquet}
VOCAB=${VOCAB:-../vocabulary.json}
TRAIN=${TRAIN:-train_cnn1d.py}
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
echo "nproc=$(nproc)  affinity=$(taskset -cp $$ 2>/dev/null | sed 's/.*: //')"
echo "SLURM_MEM_PER_NODE=${SLURM_MEM_PER_NODE:-unset}"; free -g 2>&1 | head -3
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv 2>&1 || echo "nvidia-smi 없음"

for f in "$TRAIN" "$FOLDS" "$TK_SRC" "$META" "$LABELS" "$VOCAB"; do
    [ -f "$f" ] || { echo "FATAL 입력 없음: $f"; exit 1; }
done
H=$(sha256sum "$TRAIN" | cut -d' ' -f1)
echo "train_cnn1d.py sha256 $H"
[ "$H" = "$TRAIN_SHA" ] || { echo "FATAL train_cnn1d.py 해시가 980508 과 다르다 (기대 $TRAIN_SHA)"; exit 1; }
echo "folds sha256 $(sha256sum "$FOLDS" | cut -d' ' -f1)"
[ -e "$OUT" ] && { echo "FATAL 출력 폴더가 이미 있다: $OUT"; exit 1; }

# --- 토큰 파일의 fold 컬럼 제거 (유일한 추가 단계) ---------------------------
# train_cnn1d.py 의 load_data 는 토큰 파일과 폴드 파일에 같은 이름의 컬럼이 있으면
# 값이 다를 때 멈춘다. 저장된 토큰 파일에는 기존 분할의 fold 가 들어 있어 새 분할과
# 다르므로, fold 컬럼만 뺀 사본을 만들어 쓴다. 원본은 읽기만 하고 사본은 끝나면 지운다.
TK_USE="$PWD/tokens_nofold_${SLURM_JOB_ID:-local}.parquet"
cleanup() { rm -f "$TK_USE"; }
trap cleanup EXIT
python -u - "$TK_SRC" "$TK_USE" <<'EOF'
import sys
import pyarrow.parquet as pq
src, dst = sys.argv[1], sys.argv[2]
t = pq.read_table(src)
print("토큰 원본 컬럼", t.schema.names, t.num_rows, "행")
assert "sha256" in t.schema.names and "input_ids" in t.schema.names
if "fold" in t.schema.names:
    t = t.drop_columns(["fold"]) if hasattr(t, "drop_columns") else t.drop(["fold"])
pq.write_table(t, dst, compression="zstd")
print("fold 뺀 사본", dst, t.num_rows, "행", t.schema.names)
EOF
rc=$?
[ "$rc" -eq 0 ] && [ -s "$TK_USE" ] || { echo "FATAL 토큰 사본 실패 rc=$rc"; exit 1; }
ls -la "$TK_USE"

python -u "$TRAIN" \
    --tokens "$TK_USE" --token-col input_ids \
    --meta "$META" --vocab-json "$VOCAB" \
    --folds "$FOLDS" --labels "$LABELS" \
    --out "$OUT" --seq-len 2048 --contrast --fold-vocab 5 \
    --max-epochs 20 --patience 3 --inner-frac 0.15 \
    --n-boot 1000 --seed 42 "$@"
rc=$?
echo "train rc=$rc"

DEST="$HOME/cnn_runs/regroup_${SLURM_JOB_ID:-local}"
mkdir -p "$DEST"
cp -r "$OUT"/*.parquet "$OUT"/*.csv "$OUT"/*.json "$DEST"/ 2>/dev/null
cp "cnnrg.${SLURM_JOB_ID:-local}.out" "$DEST"/ 2>/dev/null
( cd "$DEST" && sha256sum * > SHA256SUMS 2>/dev/null )
echo "회수: $DEST"; ls -la "$DEST" 2>&1
echo "=== DONE (rc=$rc) ==="
exit "$rc"
