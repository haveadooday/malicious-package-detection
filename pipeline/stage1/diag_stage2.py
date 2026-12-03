"""진단(모델·임계값 변경 없음, dev만): (1) 실제 유입 점수 분위수 vs dev 정상 OOF 점수 분위수, (2) (b)의 dev FPR 5/10/20% 임계값을
실제 유입에 적용했을 때 통과율과 하루 건수. 임계값 규칙은 freeze_inputs와 같다: 정상 행 FPR<=상한이 되는 가장 낮은 점수, score>=t, 동점 비분할.
검증: 전역 5%가 freeze_inputs fpr0.05(0.23980548480105504)와 같아야 계속한다.
사용: diag_stage2.py <dev_oof_b.parquet> <out_dir> <db> <t0> <t1> [<label>]"""
import json, os, sqlite3, sys
import numpy as np, pandas as pd

oof_path, out, dbp, t0, t1 = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
label = sys.argv[6] if len(sys.argv) > 6 else "window"
os.makedirs(out, exist_ok=True)
fz = json.load(open("/srv/detect/inputs/freeze_inputs.json"))
ref5 = None
for k, v in fz.items():
    if isinstance(v, dict) and "b_static_name_37" in v and isinstance(v["b_static_name_37"], dict) and "thresholds" in v["b_static_name_37"]:
        ref5 = v["b_static_name_37"]["thresholds"]["fpr0.05"]["threshold"]
oof = pd.read_parquet(oof_path)
print("oof columns", oof.columns.tolist(), len(oof))
score_col = next(c for c in ("oof_score", "score", "pred", "proba", "oof") if c in oof.columns)
if "ecosystem" not in oof.columns:
    nf = pd.read_parquet("/srv/detect/src_review/name_bundle/name_features_self_excluded.parquet", columns=["sha256", "ecosystem"])
    oof = oof.merge(nf, on="sha256", how="left")
if "label" not in oof.columns:
    oof = oof.merge(pd.read_parquet("/root/release_v2/labels.parquet"), on="sha256", how="left")
fa = pd.read_parquet("/root/release_v2/fold_assignment.parquet")
oof = oof[oof.sha256.isin(set(fa[fa.split == "dev"].sha256))]          # dev만 (test 행이 섞여 있으면 뺀다)
neg = oof[oof.label == 0]


def thr(scores, lim):
    """FPR<=lim 을 만족하는 가장 낮은 점수 (score>=t, 동점 비분할). 없으면 +inf."""
    s = np.sort(np.asarray(scores))[::-1]
    n = len(s)
    best = np.inf
    for u in np.unique(s)[::-1]:
        if (s >= u).sum() / n <= lim:
            best = u
        else:
            break
    return float(best)


g5 = thr(neg[score_col], 0.05)
ok = ref5 is not None and abs(g5 - ref5) < 1e-12
print("global fpr0.05 reproduced:", g5, "ref", ref5, "OK" if ok else "MISMATCH")
if not ok:
    sys.exit("임계값 재현 실패 — OOF 파일이 freeze_inputs와 다르다. 멈춘다.")
lims = [0.05, 0.10, 0.20]
T = {"global": {f"fpr{l:g}": thr(neg[score_col], l) for l in lims}}
for e in ("npm", "pypi", "gem"):
    T[e] = {f"fpr{l:g}": thr(neg[neg.ecosystem == e][score_col], l) for l in lims}
db = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
live = pd.read_sql("SELECT eco, score FROM items WHERE status='done' AND discovered_at>=? AND discovered_at<?", db, params=(t0, t1))
hours = (t1 - t0) / 3600
qs = [0.5, 0.9, 0.95, 0.99, 0.999]
Q = []
for e in ("npm", "pypi", "gem", "전체"):
    lv = live.score if e == "전체" else live[live.eco == e].score
    dv = neg[score_col] if e == "전체" else neg[neg.ecosystem == e][score_col]
    Q.append({"생태계": e, "집단": f"실제 유입({label})", "n": len(lv), **{f"{q * 100:g}%": round(lv.quantile(q), 4) for q in qs}})
    Q.append({"생태계": e, "집단": "dev 정상 OOF", "n": len(dv), **{f"{q * 100:g}%": round(dv.quantile(q), 4) for q in qs}})
Q = pd.DataFrame(Q)
P = []
for basis in ("global", "per_eco"):
    for l in lims:
        k = f"fpr{l:g}"
        for e in ("npm", "pypi", "gem"):
            t = T["global"][k] if basis == "global" else T[e][k]
            lv = live[live.eco == e].score
            p = float((lv >= t).mean()) if len(lv) else np.nan
            P.append({"기준": basis, "dev FPR": k, "생태계": e, "임계값": t, "통과율": round(p, 4),
                      "하루 통과 추정": round((lv >= t).sum() / hours * 24) if len(lv) else 0})
P = pd.DataFrame(P)
Q.to_csv(os.path.join(out, f"score_quantiles_live_vs_dev_{label}.csv"), index=False)
P.to_csv(os.path.join(out, f"stage2_pass_{label}.csv"), index=False)
json.dump(T, open(os.path.join(out, "stage2_candidate_thresholds_dev.json"), "w"), indent=1)
print(Q.to_markdown(index=False)); print(); print(P.to_markdown(index=False))
