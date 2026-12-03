#!/usr/bin/env python3
"""라이브러리 가용성 + kNN n_jobs 병렬 실측. dev 5,000행만 쓴다."""
import sys, time, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tune_catboost as T
print("=== 라이브러리 ===")
for m in ("catboost","lightgbm","xgboost","sklearn","numpy","pandas","pyarrow"):
    try:
        mod=__import__(m); print(f"  {m:12} {getattr(mod,'__version__','?')}")
    except ImportError as e:
        print(f"  {m:12} 없음 ({e})")
print(f"  nproc={os.cpu_count()}  SLURM_CPUS_PER_TASK={os.environ.get('SLURM_CPUS_PER_TASK','unset')}")
print("\n=== kNN n_jobs 병렬 실측 (학습 4,000 / 예측 1,000, 86피처) ===")
dev = pd.read_parquet("dev_features.parquet")
feat, cats = T.classify(dev, [c for c in dev.columns if c not in T.ID_COLS])
feat, cats = T.apply_drop(feat, cats, ",".join(T.DROP_COLS))
A=list(feat); CAT="static_parse_method"
rng=np.random.default_rng(42); sel=rng.choice(len(dev),5000,replace=False)
d=dev.iloc[sel]
M=np.empty((len(d),len(A)))
for i,c in enumerate(A):
    if c==CAT:
        v=d[c].astype("string").fillna("__MISSING__").astype(str)
        M[:,i]=pd.Index(sorted(v.unique())).get_indexer(v)
    else:
        M[:,i]=pd.to_numeric(d[c],errors="coerce").to_numpy(float)
med=np.nanmedian(M,axis=0); med=np.where(np.isnan(med),0.0,med)
M=np.where(np.isnan(M),med,M)
mu,sd=M.mean(0),M.std(0); sd=np.where(sd<1e-12,1.0,sd); M=(M-mu)/sd
y=d["label"].to_numpy().astype(int)
Xtr,ytr,Xte=M[:4000],y[:4000],M[4000:]
from sklearn.neighbors import KNeighborsClassifier
base=None
for nj in (1,8,-1):
    k=KNeighborsClassifier(n_jobs=nj); k.fit(Xtr,ytr)
    t0=time.time(); k.predict_proba(Xte); el=time.time()-t0
    if base is None: base=el
    print(f"  n_jobs={nj:>3}: {el:7.3f}s  (n_jobs=1 대비 {base/el:5.2f}배)")
# 전량 외삽: 93,792 x 23,449 x 5겹 / (4,000 x 1,000)
scale = (93792*23449*5)/(4000*1000)
print(f"\n  전량(5겹) 규모는 이 실측의 {scale:,.0f}배")
print(f"  n_jobs=-1 실측 {el:.3f}s 기준 외삽: {el*scale/3600:.2f}시간")
