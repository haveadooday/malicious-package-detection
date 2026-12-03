#!/usr/bin/env python3
"""OOF 앙상블 분석 - 상관 / 성능 / 증분 기여도.

  python ensemble_analysis.py                    # oof_predictions/ + fold_assignment.parquet
  python ensemble_analysis.py --n-boot 200
  python ensemble_analysis.py --selftest         # 외부 데이터 없이 자체 검증

규칙:
  * 결합은 fold별 백분위 순위의 평균만 쓴다. IsolationForest 이상점수를
    다른 모델의 확률과 직접 평균하지 않기 위한 것이다.
  * 모델 방향은 자체 OOF AUC로 정한다. AUC<0.5면 부호를 뒤집고 기록한다.
  * 신뢰구간은 component_id 단위 부트스트랩이다 (group_id 아님).
  * 의존성: numpy, pandas, pyarrow. matplotlib은 히트맵에만 쓰고 없으면 건너뛴다.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

FPR_MAX = 0.05
HIGH_CORR = 0.95


# ---------------------------------------------------------------- metrics

def rankdata_avg(x):
    """동점은 평균 순위. scipy.stats.rankdata(method='average')와 동일."""
    x = np.asarray(x, float)
    n = x.size
    if n == 0:
        return np.empty(0)
    o = np.argsort(x, kind="mergesort")
    xs = x[o]
    is_new = np.empty(n, bool)
    is_new[0] = True
    np.not_equal(xs[1:], xs[:-1], out=is_new[1:])
    grp = np.cumsum(is_new) - 1
    starts = np.flatnonzero(is_new)
    counts = np.diff(np.append(starts, n))
    avg = starts + (counts - 1) / 2.0 + 1.0
    r = np.empty(n)
    r[o] = avg[grp]
    return r


def roc_points(y, s):
    """내림차순 점수의 동점 묶음 지점별 (tp, fp, threshold). fp/tp는 비감소."""
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    if y.size == 0:
        return np.empty(0), np.empty(0), np.empty(0)
    o = np.argsort(-s, kind="mergesort")
    ys, ss = y[o], s[o]
    tp = np.cumsum(ys)
    fp = np.cumsum(1.0 - ys)
    keep = np.empty(ys.size, bool)
    keep[-1] = True
    np.not_equal(ss[:-1], ss[1:], out=keep[:-1])
    return tp[keep], fp[keep], ss[keep]


def all_metrics(y, s, fpr_max=FPR_MAX):
    """(ROC-AUC, AP, Recall@FPR<=fpr_max) - 정렬 한 번으로 셋 다."""
    tp, fp, _ = roc_points(y, s)
    if tp.size == 0:
        return np.nan, np.nan, np.nan
    P, N = tp[-1], fp[-1]
    if P == 0 or N == 0:
        return np.nan, np.nan, np.nan
    tpr, fpr = tp / P, fp / N
    xf = np.concatenate(([0.0], fpr))
    yf = np.concatenate(([0.0], tpr))
    auc = float(np.sum(np.diff(xf) * (yf[1:] + yf[:-1]) / 2.0))
    prec = tp / (tp + fp)
    ap = float(np.sum(np.diff(yf) * prec))
    ok = np.flatnonzero(fpr <= fpr_max)
    r_at = float(tpr[ok[-1]]) if ok.size else 0.0
    return auc, ap, r_at


def auc_rank(y, s):
    """Mann-Whitney 방식 AUC. all_metrics의 사다리꼴 AUC 교차검증용."""
    y = np.asarray(y)
    P = int((y == 1).sum())
    N = y.size - P
    if P == 0 or N == 0:
        return np.nan
    r = rankdata_avg(s)
    return float((r[y == 1].sum() - P * (P + 1) / 2.0) / (P * N))


def op_point_at_fpr(y, s, fpr_max=FPR_MAX):
    """FPR<=fpr_max를 만족하는 최대 recall 지점의 (threshold, tp, fp)."""
    tp, fp, thr = roc_points(y, s)
    if tp.size == 0 or tp[-1] == 0 or fp[-1] == 0:
        return np.inf, 0, 0
    ok = np.flatnonzero(fp / fp[-1] <= fpr_max)
    if not ok.size:
        return np.inf, 0, 0
    i = ok[-1]
    return float(thr[i]), int(tp[i]), int(fp[i])


def flag_topk(s, k):
    """상위 k건만 경보. 동점은 안정 정렬로 끊어 정확히 k건을 유지한다."""
    f = np.zeros(np.asarray(s).size, bool)
    if k > 0:
        f[np.argsort(-np.asarray(s, float), kind="mergesort")[:k]] = True
    return f


def churn(y, base_flag, cand_flag):
    """기준 모델 대비 새로 잡은/놓친 악성과 오탐."""
    pos = np.asarray(y) == 1
    c, b = cand_flag, base_flag
    return {
        "flagged": int(c.sum()),
        "tp": int((c & pos).sum()),
        "fp": int((c & ~pos).sum()),
        "new_tp": int((c & ~b & pos).sum()),
        "lost_tp": int((~c & b & pos).sum()),
        "new_fp": int((c & ~b & ~pos).sum()),
        "lost_fp": int((~c & b & ~pos).sum()),
    }


def spearman_matrix(mat):
    """열 단위 스피어만 상관. 척도 무관이라 확률/이상점수 혼재에도 쓸 수 있다."""
    r = np.column_stack([rankdata_avg(mat[:, j]) for j in range(mat.shape[1])])
    return np.corrcoef(r, rowvar=False)


def pearson_matrix(mat):
    """열 단위 피어슨 상관. 선형 변환에는 불변이지만 확률 <-> 마진처럼 비선형
    변환이 섞인 쌍은 값이 낮게 나온다 (svm_rbf/isolation_forest 행 해석 주의)."""
    return np.corrcoef(mat, rowvar=False)


def logit_fit(X, y, l2=1.0, iters=60, tol=1e-9):
    """IRLS 로지스틱 회귀. 절편 포함, 절편은 규제에서 제외. 스태킹 메타러너용.
    sklearn을 쓰지 않는 이유는 이 스크립트의 나머지가 numpy만 쓰기 때문이다."""
    X1 = np.column_stack([np.ones(np.asarray(X).shape[0]), np.asarray(X, float)])
    yy = np.asarray(y, float)
    w = np.zeros(X1.shape[1])
    Rg = l2 * np.eye(X1.shape[1])
    Rg[0, 0] = 0.0
    for _ in range(iters):
        pr = 1.0 / (1.0 + np.exp(-(X1 @ w)))
        W = np.clip(pr * (1.0 - pr), 1e-10, None)
        g = X1.T @ (yy - pr) - Rg @ w
        H = (X1.T * W) @ X1 + Rg
        try:
            stp = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            stp = np.linalg.lstsq(H, g, rcond=None)[0]
        w = w + stp
        if np.max(np.abs(stp)) < tol:
            break
    return w


def logit_predict(X, w):
    X1 = np.column_stack([np.ones(np.asarray(X).shape[0]), np.asarray(X, float)])
    return 1.0 / (1.0 + np.exp(-(X1 @ w)))


def stack_oof(F, y, fold, l2=1.0):
    """OOF 위에 또 OOF: fold k의 메타 예측은 나머지 fold로만 학습한 메타러너로 낸다.
    같은 fold로 학습하면 메타러너가 베이스 모델의 fold별 편향을 외워 누수가 된다."""
    out = np.empty(len(y), float)
    coefs = {}
    for f in np.unique(fold):
        te = fold == f
        w = logit_fit(F[~te], y[~te], l2)
        out[te] = logit_predict(F[te], w)
        coefs[int(f)] = w
    return out, coefs


def md_table(df):
    """tabulate 의존성 없이 markdown 표."""
    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return str(bool(v))
        if isinstance(v, float):
            return f"{v:.5g}" if np.isfinite(v) else ""   # 0.9999가 1로 보이지 않게
        return str(v)
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |",
           "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        out.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(out)


# ------------------------------------------------------- component bootstrap

class ComponentBootstrap:
    """component_id를 복원추출하고 선택된 성분의 행 전체를 쓴다."""

    def __init__(self, comp, seed=0):
        codes = pd.factorize(np.asarray(comp))[0]
        self.order = np.argsort(codes, kind="mergesort")
        c = codes[self.order]
        is_new = np.empty(c.size, bool)
        is_new[0] = True
        np.not_equal(c[1:], c[:-1], out=is_new[1:])
        self.starts = np.flatnonzero(is_new)
        self.counts = np.diff(np.append(self.starts, c.size))
        self.n_comp = self.starts.size
        self.seed = seed

    def rowsets(self, n):
        rng = np.random.default_rng(self.seed)  # 호출마다 같은 열 -> 쌍대 비교 가능
        for _ in range(n):
            pick = rng.integers(0, self.n_comp, self.n_comp)
            cnt = self.counts[pick]
            total = int(cnt.sum())
            off = np.repeat(np.cumsum(cnt) - cnt, cnt)
            idx = np.repeat(self.starts[pick], cnt) + (np.arange(total) - off)
            yield self.order[idx]


def ci(vals, alpha=0.05):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return np.nan, np.nan
    return tuple(float(q) for q in np.quantile(v, [alpha / 2, 1 - alpha / 2]))


# ------------------------------------------------------------------- loading

def load_oof(oof_dir, folds_path):
    folds = pd.read_parquet(folds_path)
    for c in ("sha256", "group_id", "component_id", "split", "fold"):
        if c not in folds.columns:
            sys.exit(f"{folds_path}: '{c}' 컬럼이 없다")

    files = sorted(glob.glob(os.path.join(oof_dir, "*.parquet")))
    if not files:
        sys.exit(f"OOF parquet이 없다: {oof_dir}")

    meta, frames = [], {}
    for p in files:
        name = os.path.splitext(os.path.basename(p))[0]
        d = pd.read_parquet(p)
        for c in ("sha256", "y_true"):
            if c not in d.columns:
                sys.exit(f"{name}: 필수 컬럼 '{c}'이 없다")
        has_proba = "y_pred_proba" in d.columns and d["y_pred_proba"].notna().any()
        col = "y_pred_proba" if has_proba else "score"
        if col not in d.columns:
            sys.exit(f"{name}: y_pred_proba도 score도 없다")
        keep = ["sha256", "y_true", col] + (["fold"] if "fold" in d.columns else [])
        d = d[keep].rename(columns={col: "v"}).dropna(subset=["v"])
        if d["sha256"].duplicated().any():
            sys.exit(f"{name}: sha256이 중복이다 (OOF는 샘플당 1행)")
        frames[name] = d
        meta.append({"model": name,
                     "kind": "probability" if has_proba else "anomaly_score",
                     "value_col": col, "file_rows": len(d)})

    base = folds.loc[folds["split"] == "dev", ["sha256", "component_id", "group_id", "fold"]]
    M, notes = base, []
    for name, d in frames.items():
        before = len(M)
        M = M.merge(d.rename(columns={"v": name, "y_true": f"_y_{name}",
                                      "fold": f"_f_{name}"}),
                    on="sha256", how="inner")
        if len(M) != before:
            notes.append(f"{name}: 교집합 적용으로 {before} -> {len(M)}행")

    if M.empty:
        sys.exit("모든 모델에 공통으로 존재하는 dev 행이 없다")

    ycols = [c for c in M.columns if c.startswith("_y_")]
    Y = M[ycols].to_numpy()
    if not (Y == Y[:, :1]).all():
        bad = int((~(Y == Y[:, :1]).all(axis=1)).sum())
        sys.exit(f"모델 간 y_true 불일치 {bad}행 - 라벨 정렬부터 확인할 것")
    y = Y[:, 0].astype(np.int8)

    for c in [c for c in M.columns if c.startswith("_f_")]:
        mism = int((M[c].to_numpy() != M["fold"].to_numpy()).sum())
        if mism:
            notes.append(f"경고 {c[3:]}: fold_assignment와 fold 불일치 {mism}행 (누수 점검 필요)")

    M = M.drop(columns=ycols + [c for c in M.columns if c.startswith("_f_")])
    return M, y, list(frames), pd.DataFrame(meta), notes


# -------------------------------------------------------------------- report

def heatmap(corr, names, path, title="OOF correlation"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"matplotlib 없음 -> 히트맵 생략 ({path})")
        return
    n = len(names)
    fig, ax = plt.subplots(figsize=(1.0 + 0.8 * n, 0.8 + 0.7 * n))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(n), names, rotation=45, ha="right")
    ax.set_yticks(range(n), names)
    if n <= 12:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description="OOF 앙상블 상관/성능/증분 분석")
    p.add_argument("--oof-dir", default="oof_predictions")
    p.add_argument("--folds", default="fold_assignment.parquet")
    p.add_argument("--out-dir", default="ensemble_report")
    p.add_argument("--fpr", type=float, default=FPR_MAX, help="운영점 FPR 상한")
    p.add_argument("--high-corr", type=float, default=HIGH_CORR)
    p.add_argument("--n-boot", type=int, default=1000, help="0이면 신뢰구간 생략")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--candidates", default="", help="앙상블 후보 (쉼표). 비우면 전체")
    p.add_argument("--optional", default="", help="포함/제외를 둘 다 측정할 모델")
    p.add_argument("--l2", type=float, default=1.0, help="스태킹 메타러너 L2 강도")
    p.add_argument("--baseline", default="", help="비교 기준 모델 (비우면 Recall@FPR 최고)")
    p.add_argument("--stacking-only", action="store_true",
                   help="voting/증분을 건너뛰고 stacking만 측정")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args(argv)

    if a.selftest:
        return selftest()

    M, y, models, meta, notes = load_oof(a.oof_dir, a.folds)
    os.makedirs(a.out_dir, exist_ok=True)
    fold = M["fold"].to_numpy()
    rcol = f"recall_fpr{a.fpr:g}"

    # 방향 정렬: AUC<0.5면 부호를 뒤집는다 (IsolationForest 부호 관례 차이 흡수)
    V, R, flipped = {}, {}, {}
    for m in models:
        v = M[m].to_numpy(float)
        fl = auc_rank(y, v) < 0.5
        if fl:
            v = -v
        V[m], flipped[m] = v, bool(fl)
        r = np.empty(v.size)
        for f in np.unique(fold):          # fold별 백분위 순위 -> 척도 무관 결합
            s = fold == f
            r[s] = rankdata_avg(v[s]) / s.sum()
        R[m] = r

    point = {m: all_metrics(y, V[m], a.fpr) for m in models}
    if a.baseline.strip():
        best = a.baseline.strip()
        if best not in models:
            sys.exit(f"--baseline 모델이 없다: {best}")
    else:
        best = max(models, key=lambda m: (point[m][2], point[m][0]))
    # 증분의 기준선은 '순위로 변환한 단일 최고 모델'이다. fold별 순위화는 전역
    # 단조변환이 아니라서 원점수 기준 recall과 조금 다르다. 둘 다 요약에 적는다.
    base_rank = all_metrics(y, R[best], a.fpr)

    # 상관
    # 상관: Pearson(요청 기준) + Spearman(척도 무관 교차검증)
    pairs = []
    if len(models) > 1:
        X = np.column_stack([V[m] for m in models])
        for nm, fn, lab in (("pearson", pearson_matrix, "Pearson"),
                            ("spearman", spearman_matrix, "Spearman")):
            C = fn(X)
            pd.DataFrame(C, index=models, columns=models).to_csv(
                os.path.join(a.out_dir, f"correlation_{nm}.csv"))
            heatmap(C, models, os.path.join(a.out_dir, f"correlation_{nm}.png"),
                    f"OOF {lab} correlation (n={y.size:,})")
            if nm == "pearson":
                pairs = [{"model_a": models[i], "model_b": models[j],
                          "pearson": float(C[i, j])}
                         for i in range(len(models)) for j in range(i + 1, len(models))
                         if abs(C[i, j]) > a.high_corr]
        pd.DataFrame(pairs, columns=["model_a", "model_b", "pearson"]).to_csv(
            os.path.join(a.out_dir, "high_correlation_pairs.csv"), index=False)

    # ---- 앙상블 후보 확정 ----
    cands = [m.strip() for m in a.candidates.split(",") if m.strip()] or list(models)
    unknown = [m for m in cands if m not in models]
    if unknown:
        sys.exit(f"--candidates에 없는 모델: {unknown}")
    optn = a.optional.strip()
    if optn and optn not in models:
        sys.exit(f"--optional 모델이 없다: {optn}")
    base_set = [m for m in cands if m != optn]
    full_set = base_set + ([optn] if optn else [])
    kind = dict(zip(meta["model"], meta["kind"]))
    probas = [m for m in full_set if kind.get(m) == "probability"]

    # 기준선 = 단일 최고 모델의 원점수 (실제로 배포되는 형태)
    thr_b, tp_b, fp_b = op_point_at_fpr(y, V[best], a.fpr)
    base_flag = V[best] >= thr_b
    k_base = int(base_flag.sum())
    base_topk = flag_topk(V[best], k_base)

    def vote(ms, w=None, src=None):
        """가중 평균. src 기본값 R = fold별 백분위 순위, src=V면 원값."""
        src = R if src is None else src
        W = np.ones(len(ms)) if w is None else np.asarray(w, float)
        W = W / W.sum()
        return np.sum([W[i] * src[m] for i, m in enumerate(ms)], axis=0)

    specs, stack_coefs, vote_w = [], {}, {}
    specs.append(("single_best_raw", "단일최고(원점수)", [best], V[best]))
    specs.append(("single_best_rank", "단일최고(순위변환)", [best], R[best]))
    if len(probas) > 1 and not a.stacking_only:
        # 순위 변환 전후 A/B: 멤버를 고정하고 입력만 바꾼다
        specs.append(("vote_equal_proba|확률모델만", "soft voting 균등(확률 원값)",
                      probas, vote(probas, src=V)))
        specs.append(("vote_equal_rank|확률모델만", "soft voting 균등(순위)",
                      probas, vote(probas)))
    lab_ex = f"excl_{optn}" if optn else "all"
    lab_in = f"incl_{optn}"
    for label, ms in ((lab_ex, base_set), (lab_in, full_set)):
        if len(ms) < 2 or (label == lab_in and not optn):
            continue
        wp = [max(point[m][0] - 0.5, 0.0) for m in ms]        # 성능 비례 = AUC-0.5
        if not a.stacking_only:
            vote_w[label] = (ms, list(np.asarray(wp) / sum(wp)))
            specs.append((f"vote_equal_rank|{label}", "soft voting 균등(순위)",
                          ms, vote(ms)))
            specs.append((f"vote_perf_rank|{label}", "soft voting 성능비례(순위)",
                          ms, vote(ms, wp)))
        F = np.column_stack([R[m] for m in ms])
        sv, cf = stack_oof(F, y, fold, a.l2)
        specs.append((f"stack_lr_rank|{label}", "stacking LR(순위)", ms, sv))
        stack_coefs[label] = (ms, cf)

    # ---- 탐욕적 전진 선택 (후보 안에서, Recall@FPR 기준) ----
    gstart = best if best in full_set else max(full_set, key=lambda m: point[m][2])
    sel, rows, gens = [gstart], [], {}
    rest = [] if a.stacking_only else [m for m in full_set if m != gstart]
    while not a.stacking_only:
        if len(sel) == 1:
            s_ens, added, bkey = V[gstart], gstart, gstart
        else:
            s_ens, added = vote(sel), sel[-1]
            bkey = "greedy|" + "+".join(sel)
            gens[bkey] = s_ens
        mt = all_metrics(y, s_ens, a.fpr)
        thr_c, _, _ = op_point_at_fpr(y, s_ens, a.fpr)
        c5 = churn(y, base_flag, s_ens >= thr_c)
        ck = churn(y, base_topk, flag_topk(s_ens, k_base))
        rows.append({"step": len(sel), "added_model": added, "members": "+".join(sel),
                     "n_models": len(sel), "boot_key": bkey,
                     "auc": mt[0], "ap": mt[1], rcol: mt[2],
                     "d_auc_vs_best": mt[0] - point[best][0],
                     "d_ap_vs_best": mt[1] - point[best][1],
                     "d_recall_vs_best": mt[2] - point[best][2],
                     **{f"fpr_{k}": v for k, v in c5.items()},
                     **{f"topk_{k}": v for k, v in ck.items()}})
        if not rest:
            break
        nxt = max(rest, key=lambda m: all_metrics(y, vote(sel + [m]), a.fpr)[2])
        sel.append(nxt)
        rest.remove(nxt)

    # ---- component_id 부트스트랩 (모든 대상을 같은 재표집으로 = 쌍대 비교) ----
    tgt = {m: V[m] for m in models}
    for k, _, _, sv_ in specs:
        tgt.setdefault(k, sv_)
    tgt.update(gens)
    tgt.pop("single_best_raw", None)              # V[best]와 같은 벡터
    arr, dlt = {}, {}
    if a.n_boot > 0:
        boot = ComponentBootstrap(M["component_id"].to_numpy(), a.seed)
        keys = list(tgt)
        acc = {k: [] for k in keys}
        for i, r in enumerate(boot.rowsets(a.n_boot), 1):
            yr = y[r]
            for k in keys:
                acc[k].append(all_metrics(yr, tgt[k][r], a.fpr))
            if i % 50 == 0:
                print(f"bootstrap {i}/{a.n_boot} (대상 {len(keys)}개)", file=sys.stderr)
        arr = {k: np.asarray(v, float) for k, v in acc.items()}
        dlt = {k: arr[k] - arr[best] for k in arr}

    def ci3(key, prefix=""):
        """세 지표 CI. prefix='d_'면 기준선 대비 증분의 CI (쌍대)."""
        out = {}
        src = dlt if prefix else arr
        if key in src:
            for j, nm in enumerate(["auc", "ap", "recall"]):
                out[f"{prefix}{nm}_lo"], out[f"{prefix}{nm}_hi"] = ci(src[key][:, j])
        return out

    # ---- 모델별 성능 ----
    pos = int((y == 1).sum())
    perf = []
    for m in models:
        auc, ap, r5 = point[m]
        thr, tp, fp = op_point_at_fpr(y, V[m], a.fpr)
        row = {"model": m, "rows": int(y.size), "n_pos": pos, "n_neg": int(y.size - pos),
               "auc": auc, "ap": ap, rcol: r5, "thr_at_fpr": thr,
               "tp_at_fpr": tp, "fp_at_fpr": fp, "oriented_flipped": flipped[m],
               "auc_before_flip": 1 - auc if flipped[m] else auc,
               "candidate": m in full_set}
        row.update(ci3(m))
        perf.append(row)
    perf = pd.DataFrame(perf).merge(meta, on="model", how="left").sort_values(
        rcol, ascending=False)
    perf.to_csv(os.path.join(a.out_dir, "model_performance.csv"), index=False)

    # ---- 앙상블 비교 ----
    comp = []
    for key, method, ms, sv_ in specs:
        bk = best if key == "single_best_raw" else key
        mt = all_metrics(y, sv_, a.fpr)
        thr_c, _, _ = op_point_at_fpr(y, sv_, a.fpr)
        c5 = churn(y, base_flag, sv_ >= thr_c)
        ck = churn(y, base_topk, flag_topk(sv_, k_base))
        row = {"key": key, "method": method, "n_models": len(ms),
               "members": "+".join(ms), "auc": mt[0], "ap": mt[1], rcol: mt[2],
               "d_auc": mt[0] - point[best][0], "d_ap": mt[1] - point[best][1],
               "d_recall": mt[2] - point[best][2]}
        row.update(ci3(bk))
        row.update(ci3(bk, "d_"))
        row.update({f"fpr_{k}": v for k, v in c5.items()})
        row.update({f"topk_{k}": v for k, v in ck.items()})
        comp.append(row)
    comp = pd.DataFrame(comp)
    comp["signif_recall"] = ((comp["d_recall_lo"] > 0)
                             if "d_recall_lo" in comp.columns else False)
    comp.to_csv(os.path.join(a.out_dir, "ensemble_comparison.csv"), index=False)

    if stack_coefs:
        sc = []
        for label, (ms, cf) in stack_coefs.items():
            for f, w in cf.items():
                sc.append({"set": label, "fold": f, "intercept": w[0],
                           **{m: w[i + 1] for i, m in enumerate(ms)}})
            W = np.mean(list(cf.values()), axis=0)
            sc.append({"set": label, "fold": "mean", "intercept": W[0],
                       **{m: W[i + 1] for i, m in enumerate(ms)}})
        pd.DataFrame(sc).to_csv(
            os.path.join(a.out_dir, "stacking_coefficients.csv"), index=False)
    if vote_w:
        pd.DataFrame([{"set": lb, "model": m, "weight": w}
                      for lb, (ms, ws) in vote_w.items()
                      for m, w in zip(ms, ws)]).to_csv(
            os.path.join(a.out_dir, "ensemble_weights.csv"), index=False)

    inc = pd.DataFrame(rows)
    for j, nm in enumerate([] if inc.empty else ["auc", "ap", "recall"]):
        inc[f"d_{nm}_ci_lo"] = [ci(dlt[k][:, j])[0] if k in dlt else np.nan
                                for k in inc["boot_key"]]
        inc[f"d_{nm}_ci_hi"] = [ci(dlt[k][:, j])[1] if k in dlt else np.nan
                                for k in inc["boot_key"]]
    if not inc.empty:
        inc["keep"] = inc["d_recall_ci_lo"] > 0
        inc.to_csv(os.path.join(a.out_dir, "incremental_greedy.csv"), index=False)

    md = ["# 앙상블 분석 요약", "",
          f"- 행 {y.size:,} (dev 공통 교집합), 악성 {pos:,}, 성분 {M['component_id'].nunique():,}",
          f"- 모델 {len(models)}개: {', '.join(models)}",
          f"- 운영점 FPR<={a.fpr:g}, 부트스트랩 {a.n_boot}회 (component_id 단위)",
          f"- 단일 최고: **{best}** (Recall@FPR {point[best][2]:.4f}, AUC {point[best][0]:.4f})",
          f"- 증분 기준선 = **{best} 원점수** (악성 {tp_b:,}건 탐지 / 오탐 "
          f"{fp_b:,}건 / 경보 {k_base:,}건). 같은 모델을 fold별 순위로 바꾸면 "
          f"Recall@FPR {base_rank[2]:.4f}", ""]
    if any(flipped.values()):
        md += ["부호를 뒤집은 모델: " + ", ".join(m for m in models if flipped[m]), ""]
    md += ["## 모델별 성능", "",
           md_table(perf.drop(columns=["file_rows"], errors="ignore")), "",
           f"## 앙상블 비교 (기준: {best} 원점수)", "",
           md_table(comp[["method", "n_models", "auc", "ap", rcol, "d_auc", "d_ap",
                          "d_recall", "d_recall_lo", "d_recall_hi", "signif_recall"]]), "",
           "순위 변환 효과는 `확률모델만` 두 행(확률 원값 평균 vs 같은 멤버의 순위 "
           "평균)을 비교해 읽는다. 선택 모델 포함/제외는 `excl_*`/`incl_*` "
           "라벨로 구분된다. `d_*`는 단일 최고 모델 대비 증분이고, CI는 같은 "
           "component_id 재표집에서 낸 쌍대 구간이다.", "",
           *([] if inc.empty else ["## 모델 추가 증분 (탐욕적 전진 선택)", ""]),
           *([] if inc.empty else [md_table(inc[[
               "step", "added_model", "auc", "ap", rcol, "d_auc_vs_best",
               "d_ap_vs_best", "d_recall_vs_best", "fpr_new_tp", "fpr_lost_tp",
               "fpr_new_fp", "topk_new_tp", "topk_new_fp", "d_recall_ci_lo",
               "d_recall_ci_hi", "keep"]]), ""]),
           f"`fpr_*`는 각 조합을 자기 FPR<={a.fpr:g} 운영점에서 평가한 것이고, "
           "`topk_*`는 단일 최고 모델과 같은 경보 건수에서 비교한 것이다. "
           "같은 검토량에서 `topk_new_tp`가 `topk_new_fp`보다 크고 "
           "`d_recall_ci_lo`>0이면 포함할 값이 있다.", "",
           f"## Pearson 상관 {a.high_corr:g} 초과 쌍", "",
           ("없음" if not pairs else md_table(pd.DataFrame(pairs))), "",
           "상관은 1차 선별용이다. 높게 겹쳐도 증분이 유의하면 남기고, "
           "낮아도 증분이 없으면 뺀다.", ""]
    if notes:
        md += ["## 입력 점검", ""] + [f"- {n}" for n in notes] + [""]
    with open(os.path.join(a.out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print("\n".join(md[:7]))
    print(f"산출물: {os.path.abspath(a.out_dir)}")
    return 0


# ------------------------------------------------------------------ selftest

def selftest():
    import tempfile

    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8])
    auc, ap, r5 = all_metrics(y, s, 0.5)
    assert abs(auc - 0.75) < 1e-12, auc
    assert abs(ap - 5 / 6) < 1e-12, ap          # sklearn average_precision_score와 동일
    assert abs(r5 - 1.0) < 1e-12, r5
    assert abs(auc_rank(y, s) - 0.75) < 1e-12

    rng = np.random.default_rng(0)
    for _ in range(20):                          # 동점 많은 입력에서 두 AUC 구현 교차검증
        yy = rng.integers(0, 2, 300)
        ss = rng.integers(0, 7, 300).astype(float)
        assert abs(auc_rank(yy, ss) - all_metrics(yy, ss)[0]) < 1e-9

    # FPR 상한을 만족하는 운영점이 없으면 recall 0
    assert all_metrics(np.array([1, 0]), np.array([0.0, 1.0]))[2] == 0.0
    assert op_point_at_fpr(y, s, 0.0) == (0.8, 1, 0)
    assert flag_topk(np.array([3.0, 1.0, 2.0]), 2).tolist() == [True, False, True]
    c = churn(np.array([1, 1, 0]), np.array([True, False, True]),
              np.array([False, True, True]))
    assert (c["new_tp"], c["lost_tp"], c["new_fp"], c["lost_fp"]) == (1, 1, 0, 0), c

    # IRLS 로지스틱 회귀가 알려진 계수를 복원하는지
    rg = np.random.default_rng(7)
    Xd = rg.normal(0, 1, (6000, 3))
    wt = np.array([-0.4, 1.5, -0.8, 0.3])
    pt = 1 / (1 + np.exp(-(wt[0] + Xd @ wt[1:])))
    yd = (rg.random(6000) < pt).astype(float)
    wh = logit_fit(Xd, yd, l2=1e-6)
    assert np.max(np.abs(wh - wt)) < 0.2, (wh, wt)
    assert np.allclose(logit_predict(Xd[:5], wh),
                       1 / (1 + np.exp(-(wh[0] + Xd[:5] @ wh[1:]))))
    # 누수 차단: fold별로 다른 계수가 나오고 예측은 확률 범위 안
    fd = np.arange(6000) % 5
    so, cf = stack_oof(Xd, yd, fd, l2=1.0)
    assert so.min() > 0 and so.max() < 1 and len(cf) == 5
    assert len({tuple(np.round(w, 6)) for w in cf.values()}) == 5
    # Pearson: 대각 1, 완전 선형 쌍은 1
    pm = pearson_matrix(np.column_stack([Xd[:, 0], 3 * Xd[:, 0] + 2, Xd[:, 1]]))
    assert np.allclose(np.diag(pm), 1) and abs(pm[0, 1] - 1) < 1e-12
    assert abs(pm[0, 2]) < 0.1

    n, rng = 4000, np.random.default_rng(1)
    comp = rng.integers(0, 900, n)
    yv = rng.integers(0, 2, n)
    sig = yv + rng.normal(0, 1.0, n)          # strong 계열이 보는 신호
    sig_o = yv + rng.normal(0, 1.0, n)        # orth가 보는 독립 신호 -> 실제 증분이 있다
    with tempfile.TemporaryDirectory() as td:
        oof = os.path.join(td, "oof")
        os.makedirs(oof)
        sha = np.array([f"{i:064x}" for i in range(n)])
        pd.DataFrame({"sha256": sha, "group_id": comp.astype(str),
                      "component_id": comp.astype(str), "split": "dev",
                      "fold": comp % 5}).to_parquet(os.path.join(td, "folds.parquet"))
        for nm, v in {"strong": 2 * sig,
                      "strong_dup": 2 * sig + rng.normal(0, 0.01, n),
                      "orth": 2 * sig_o,
                      "noise": rng.normal(0, 1, n)}.items():
            pd.DataFrame({"sha256": sha, "fold": comp % 5, "y_true": yv,
                          "y_pred_proba": 1 / (1 + np.exp(-v)),
                          "score": np.nan}).to_parquet(os.path.join(oof, f"{nm}.parquet"))
        # IsolationForest 류: 확률 없음 + 낮을수록 악성인 부호 관례
        pd.DataFrame({"sha256": sha, "fold": comp % 5, "y_true": yv,
                      "score": -(0.8 * sig + rng.normal(0, 1.0, n))}).to_parquet(
            os.path.join(oof, "iforest.parquet"))

        out = os.path.join(td, "rep")
        assert main(["--oof-dir", oof, "--folds", os.path.join(td, "folds.parquet"),
                     "--out-dir", out, "--n-boot", "60"]) == 0

        perf = pd.read_csv(os.path.join(out, "model_performance.csv")).set_index("model")
        inc = pd.read_csv(os.path.join(out, "incremental_greedy.csv"))
        hi = pd.read_csv(os.path.join(out, "high_correlation_pairs.csv"))
        for f in ("summary.md", "correlation_spearman.csv"):
            assert os.path.getsize(os.path.join(out, f)) > 0

        assert 0.70 < perf.loc["strong", "auc"] < 0.82                  # y+N(0,1) -> Φ(1/√2)
        assert abs(perf.loc["noise", "auc"] - 0.5) < 0.05
        assert bool(perf.loc["iforest", "oriented_flipped"]) is True    # 부호 뒤집힘 탐지
        assert perf.loc["iforest", "auc"] > 0.6                         # 뒤집은 뒤 신호 있음
        assert perf.loc["iforest", "auc_before_flip"] < 0.4
        assert perf.loc["iforest", "value_col"] == "score"
        assert perf.loc["iforest", "kind"] == "anomaly_score"
        assert perf.loc["strong", "kind"] == "probability"
        assert perf["rows"].nunique() == 1                              # 모델 간 동일 교집합
        assert {"strong", "strong_dup"} == set(hi.iloc[0][["model_a", "model_b"]]), hi
        assert len(hi) == 1                     # orth는 상관이 낮아 중복으로 잡히지 않는다
        for m in ("strong", "noise"):
            assert perf.loc[m, "auc_lo"] <= perf.loc[m, "auc"] <= perf.loc[m, "auc_hi"]
        assert inc.iloc[0]["added_model"] == perf.index[0]              # 기준선 = 단일 최고
        assert inc.iloc[0]["d_recall_vs_best"] == 0                     # 자기 자신이므로 0
        assert inc.iloc[0][[c for c in inc if c.startswith("fpr_new")]].sum() == 0
        assert inc["n_models"].tolist() == [1, 2, 3, 4, 5]
        # 보완적인 모델이 먼저 선택되고, 유의한 증분으로 판정되어야 한다
        step2 = inc.iloc[1]
        assert step2["added_model"] in ("orth", "iforest"), step2["added_model"]
        assert step2["d_recall_vs_best"] > 0.02 and step2["d_recall_ci_lo"] > 0, step2
        assert bool(step2["keep"]) is True
        assert step2["topk_new_tp"] > step2["topk_new_fp"]              # 같은 검토량에서 이득
        assert inc["keep"].iloc[1:].sum() >= 1
        # 앙상블 비교표
        cmp_ = pd.read_csv(os.path.join(out, "ensemble_comparison.csv"))
        keys = set(cmp_["key"])
        assert {"single_best_raw", "single_best_rank",
                "vote_equal_proba|확률모델만", "vote_equal_rank|확률모델만",
                "vote_equal_rank|all", "vote_perf_rank|all",
                "stack_lr_rank|all"} <= keys, keys
        base_row = cmp_[cmp_.key == "single_best_raw"].iloc[0]
        assert abs(base_row.d_auc) < 1e-12 and abs(base_row.d_recall) < 1e-12
        # iforest는 확률이 없으니 확률 평균 멤버에서 빠진다
        pr_row = cmp_[cmp_.key == "vote_equal_proba|확률모델만"].iloc[0]
        assert "iforest" not in pr_row.members and pr_row.n_models == 4
        # 순위 평균이 보완 모델까지 넣어 확률 평균보다 낫다
        rk_row = cmp_[cmp_.key == "vote_equal_rank|all"].iloc[0]
        assert rk_row.n_models == 5 and rk_row.d_recall > 0
        # 스태킹 계수: 잡음 모델이 strong 계열보다 작게 받는다
        sc = pd.read_csv(os.path.join(out, "stacking_coefficients.csv"))
        mean_row = sc[sc.fold == "mean"].iloc[0]
        assert mean_row["noise"] < mean_row["strong"], mean_row
        assert len(sc) == 6                       # fold 5개 + mean
        wts = pd.read_csv(os.path.join(out, "ensemble_weights.csv"))
        assert abs(wts.weight.sum() - 1) < 1e-9 and (wts.weight >= 0).all()
        assert os.path.getsize(os.path.join(out, "correlation_pearson.csv")) > 0
        # 거의 같은 모델을 더 넣는 것은 유의한 증분이 아니다
        dup = inc[inc["added_model"] == "strong_dup"]
        assert len(dup) == 1 and not bool(dup.iloc[0]["keep"]), dup

    print("selftest OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
