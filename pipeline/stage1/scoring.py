"""이름 피처 + 모델 채점 (venv_detect). 행렬 구성은 1단계 검증(compare.py)과 같다:
수치 float32(결측 NaN), 범주형 static_parse_method 결측 '__MISSING__'."""
import math, sys
import numpy as np, pandas as pd
from model_loader import load_model


class Scorer:
    def __init__(self, cfg):
        sys.path.insert(0, cfg["name_features"]["bundle"])
        import compute_name_features as cnf
        self.cnf, self.bundle = cnf, cfg["name_features"]["bundle"]
        self.model = load_model(cfg["model"]["path"], cfg["model"]["sha256"])
        self.feats = self.model.feature_names_
        self.cat = {self.feats[i] for i in self.model.get_cat_feature_indices()}
        self.static = [f for f in self.feats if f.startswith("static_")]
        self.name = [f for f in self.feats if f.startswith("name_")]
        self.na_cat = cfg["model"]["na_cat"]
        assert len(self.static) == 30 and len(self.name) == 7

    @staticmethod
    def feature_name(eco, registry_name):
        """학습·기준 목록 표기: npm scoped '@scope/name' → '@scope@name'."""
        return registry_name.replace("/", "@") if eco == "npm" else registry_name

    def name_features(self, ecos, names):
        df = pd.DataFrame({"ecosystem": ecos, "package_name": [self.feature_name(e, n) for e, n in zip(ecos, names)]})
        return self.cnf.extract_features(df, self.bundle)[self.name]

    def matrix(self, static_rows, name_df):
        cols = {}
        for f in self.feats:
            vals = [r.get(f) for r in static_rows] if f in self.static else list(name_df[f])
            if f in self.cat:
                cols[f] = [self.na_cat if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in vals]
            else:
                cols[f] = np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float32)
        return pd.DataFrame(cols)[self.feats]

    def score(self, X):
        return self.model.predict_proba(X)[:, 1]

    @staticmethod
    def stored_features(row):
        """DB 저장용 피처 dict (2026-11-24 승인 [A]-1). 모델 입력 X 는 건드리지 않고 저장 형식만 바꾼다:
        numpy 스칼라 → 파이썬 값, NaN·무한대 → None(JSON null). 호출 쪽은 json.dumps(allow_nan=False) 로 표준 JSON 만 쓴다."""
        out = {}
        for f, v in row.items():
            v = v.item() if hasattr(v, "item") else v
            out[f] = None if isinstance(v, float) and not math.isfinite(v) else v
        return out

    def name_features_safe(self, ecos, names):
        """이름 피처 (2026-11-24 승인 [A]-2, 제안 7). 묶음 계산이 예외를 내면 한 건씩 다시 계산해 예외가 난 패키지만 실패로 돌려준다.
        반환: (성공한 행의 피처 DataFrame, 입력 순서 유지), {실패한 입력 위치: 사유}"""
        try:
            return self.name_features(ecos, names).reset_index(drop=True), {}
        except Exception:
            pass
        parts, failed = [], {}
        for k, (e, n) in enumerate(zip(ecos, names)):
            try:
                parts.append(self.name_features([e], [n]))
            except Exception as ex:
                failed[k] = f"{type(ex).__name__}: {ex}"
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=self.name)
        return df, failed
