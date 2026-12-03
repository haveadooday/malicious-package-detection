#!/usr/bin/env python3
"""6단계 CNN·결합 단계 (venv_cnn).
1) 회귀 검사 (매번 먼저): tok_cnn_ref_200.parquet 의 기준 input_ids 로 다섯 폴드 로짓과 s_cnn5 를 내어
   ref_logit_fold{k}·ref_s_cnn5 와 비교. 폴드별 |차| > tol_fold_logit 또는 |s_cnn5 차| > tol_s_cnn5 인 행이 하나라도
   있으면 채점하지 않고 멈춘다(종료 코드 3). ref_s_blend5 는 읽지 않는다.
2) CNN: train_cnn1d.build_model, 가중치 torch.load(weights_only=True), 조회표는 stage6/lut 파일만(sha256 대조).
   추론 순서는 score_cv5_test.py 의 infer 와 같다. s_cnn5 = 다섯 로짓의 산술 평균 (ANNEX_G §1.4)
3) 결합 (ANNEX_F §4): 토큰 있음 → 2입력, 토큰 없음 → 1입력. ensemble_analysis.logit_predict 그대로.
4) 결합 기준 (ANNEX_F §5): score >= threshold
토크나이저 자식 프로세스가 실패(시간 초과·비정상 종료)한 행은 ANNEX 에 규칙이 없어 결합 점수를 내지 않는다(tok_failed).
사용: python -I -B s6_cnn.py CONFIG FEAT.jsonl FULL.jsonl OUT.jsonl REPORT.json
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    cfg_p, feat_p, full_p, outp, rep_p = sys.argv[1:6]
    cfg = json.load(open(cfg_p, encoding="utf-8"))
    cc, rg, cb = cfg["cnn"], cfg["regression"], cfg["combiner"]
    sys.path.insert(0, cc["code"])
    import torch
    from ensemble_analysis import logit_predict
    from score_cv5_test import build_X
    from train_cnn1d import build_model, load_vocab_json
    torch.set_num_threads(int(cc["threads"]))
    rep = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch.__version__}

    vpath = os.path.join(cc["ckpt_dir"], "vocabulary.json")
    if sha(vpath) != cc["vocab_sha256"]:
        sys.exit("어휘 sha256 불일치")
    vsize = int(load_vocab_json(vpath)[0])
    man = json.load(open(os.path.join(cc["lut_dir"], "lut_manifest.json"), encoding="utf-8"))
    luts, models = [], []
    for k in range(5):
        lp = os.path.join(cc["lut_dir"], f"fold{k}_lut.npy")
        if sha(lp) != man["lut_sha256"][f"fold{k}_lut.npy"]:
            sys.exit(f"조회표 sha256 불일치: {lp}")
        lut = np.load(lp, allow_pickle=False)
        assert lut.dtype == np.int32 and lut.shape == (vsize,)
        luts.append(lut)
        ck = os.path.join(cc["ckpt_dir"], f"fold{k}_best.pt")
        if sha(ck) != cc["ckpt_sha256"][str(k)]:
            sys.exit(f"가중치 sha256 불일치: {ck}")
        try:
            st = torch.load(ck, map_location="cpu", weights_only=True)
        except Exception as e:
            sys.exit(f"weights_only=True 로 읽히지 않음 ({ck}): {type(e).__name__}: {e}")
        m = build_model(vsize, cc["emb_dim"], cc["n_filters"], cc["kernels"], cc["dropout"])
        m.load_state_dict(st["model"])
        m.eval()
        models.append(m)

    def infer(model, X):                     # score_cv5_test.py main() 의 infer 와 같은 순서
        model.eval()
        out = np.empty(len(X), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(X), cc["eval_batch"]):
                xb = torch.from_numpy(X[i:i + cc["eval_batch"]].astype(np.int64))
                out[i:i + len(xb)] = model(xb).float().cpu().numpy()
        return out

    def logits_of(X):
        if X.max(initial=0) >= vsize:
            raise ValueError("어휘 범위를 넘는 id")
        return np.stack([infer(models[k], np.take(luts[k], X)) for k in range(5)])

    # ---- 1) 회귀 검사 ----
    if sha(rg["ref"]) != rg["ref_sha256"]:
        sys.exit("회귀 기준 파일 sha256 불일치")
    cols = ["sha256", "input_ids"] + [f"ref_logit_fold{k}" for k in range(5)] + ["ref_s_cnn5"]
    ref = pd.read_parquet(rg["ref"], columns=cols)
    L = logits_of(build_X(ref, "input_ids", 2048))
    R = ref[[f"ref_logit_fold{k}" for k in range(5)]].to_numpy().T
    dfold = np.abs(L - R)
    dmean = np.abs(L.mean(axis=0) - ref.ref_s_cnn5.to_numpy())
    reg = {"rows": int(len(ref)), "fold_max_abs": [float(x) for x in dfold.max(axis=1)], "s_cnn5_max_abs": float(dmean.max()),
           "tol_fold_logit": rg["tol_fold_logit"], "tol_s_cnn5": rg["tol_s_cnn5"],
           "rows_over_fold_tol": int((dfold > rg["tol_fold_logit"]).any(axis=0).sum()),
           "rows_over_mean_tol": int((dmean > rg["tol_s_cnn5"]).sum())}
    reg["passed"] = reg["rows_over_fold_tol"] == 0 and reg["rows_over_mean_tol"] == 0
    rep["regression"] = reg
    print("regression", json.dumps(reg), flush=True)
    if not reg["passed"]:
        json.dump(rep, open(rep_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("STOP 회귀 검사 실패 — 채점하지 않는다", flush=True)
        sys.exit(3)

    # ---- 2) CNN ----
    feats = [json.loads(x) for x in open(feat_p, encoding="utf-8") if x.strip()]
    full = {r["id"]: r for r in map(json.loads, open(full_p, encoding="utf-8"))}
    tok_ok = [r for r in feats if r["tok"].get("run") == "ok" and r["tok"].get("status") == "ok" and r["tok"].get("has_tokens")]
    cnn = {}
    if tok_ok:
        X = build_X(pd.DataFrame({"input_ids": [r["tok"]["input_ids"] for r in tok_ok]}), "input_ids", 2048)
        t0 = time.perf_counter()
        Lg = logits_of(X)
        rep["cnn_batch_seconds"] = time.perf_counter() - t0
        for i, r in enumerate(tok_ok):
            cnn[r["id"]] = (float(Lg[:, i].mean()), [float(x) for x in Lg[:, i]])

    # ---- 3) 결합, 4) 기준 ----
    th = {k: v for k, v in cfg["thresholds_combined"].items() if not k.startswith("_")}
    t2, t1 = cb["two_input"], cb["one_input"]
    with open(outp, "w", encoding="utf-8") as f:
        for r in feats:
            fr = full.get(r["id"], {})
            o = {"id": r["id"], "eco": r["eco"], "full_ok": fr.get("full_ok", False), "p_full": fr.get("p_full"),
                 "raw_full": fr.get("raw_full"), "tok_run": r["tok"].get("run"), "tok_status": r["tok"].get("status"),
                 "has_tokens": bool(r["tok"].get("has_tokens")), "s_cnn5": None, "logits": None,
                 "combiner": None, "combined": None, "alerts": None, "error": None}
            if not o["full_ok"]:
                o["error"] = f"full: {fr.get('full_error')}"
            elif r["tok"].get("run") != "ok":
                o["error"] = f"tok_failed: {r['tok'].get('run')}"      # ANNEX 에 규칙 없음 → 결합 점수 내지 않음
            else:
                p = float(o["p_full"])
                if r["id"] in cnn:
                    s, lg = cnn[r["id"]]
                    o["s_cnn5"], o["logits"] = s, lg
                    z = [[(p - t2["catboost_mean"]) / max(1e-12, t2["catboost_std"]), (s - t2["cnn_mean"]) / max(1e-12, t2["cnn_std"])]]
                    o["combiner"], o["combined"] = "two_input", float(logit_predict(np.array(z), np.array(t2["w"]))[0])
                else:
                    z = [[(p - t1["catboost_mean"]) / max(1e-12, t1["catboost_std"])]]
                    o["combiner"], o["combined"] = "one_input", float(logit_predict(np.array(z), np.array(t1["w"]))[0])
                o["alerts"] = {k: bool(o["combined"] >= v) for k, v in th.items()}
            f.write(json.dumps(o) + "\n")
    rep["rows"] = len(feats)
    rep["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(rep, open(rep_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("cnn/combine done", len(feats), flush=True)


if __name__ == "__main__":
    main()
