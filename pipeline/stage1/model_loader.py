"""모델 로더: 불러오기 전에 sha256을 대조하고 다르면 중단한다."""
import hashlib
from catboost import CatBoostClassifier

MODEL_SHA256 = "f0be4771e3367ba5f595e24a16bd55270bc5bfeb2f7725dfcb0e475ca88a8773"


def load_model(path, expected=MODEL_SHA256):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise SystemExit(f"model sha256 mismatch: {h.hexdigest()} != {expected}")
    m = CatBoostClassifier()
    m.load_model(path)
    return m
