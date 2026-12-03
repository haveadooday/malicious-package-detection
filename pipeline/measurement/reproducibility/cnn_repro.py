#!/usr/bin/env python3
"""재현 검증 2 (가) 비교, (나) 기준 토큰열 CNN, (다) 우리 토큰열 CNN (2026-11-25).

- 모델 정의 build_model 은 train_cnn1d.py, build_X 는 score_cv5_test.py 에서 import 한다(복사·수정 없음).
- 조회표는 [승인 6] 에서 저장한 stage6/lut/fold{k}_lut.npy 만 쓴다(sha256 을 manifest 와 대조).
- 가중치는 torch.load(..., weights_only=True). 안 읽히면 방식을 바꾸지 않고 멈춘다.
- 추론은 score_cv5_test.py main() 안의 infer 와 같은 순서(eval, no_grad, eval_batch 묶음, int64 입력, float 출력).
- 최종 점수 s_cnn5 = 다섯 로짓의 산술 평균 (score_cv5_test.py 와 같음). ref_s_blend5 는 읽지 않는다.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

EXPECT_CKPT = {0: "68801134f92f", 1: "2ad403325c7a", 2: "69de28447626", 3: "61f34ead42e8", 4: "aaa4d4c562e5"}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage6", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--download", required=True)
    p.add_argument("--tok", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--eval-batch", type=int, default=512)
    a = p.parse_args()

    sys.path.insert(0, os.path.join(a.stage6, "code"))
    import torch
    from score_cv5_test import build_X
    from train_cnn1d import build_model, load_vocab_json, UNK_ID
    torch.set_num_threads(a.threads)
    rep = {"torch": torch.__version__, "threads": a.threads, "device": "cpu"}

    vsize, _ = load_vocab_json(os.path.join(a.stage6, "model", "vocabulary.json"))
    vsize = int(vsize)
    man = json.load(open(os.path.join(a.stage6, "lut", "lut_manifest.json"), encoding="utf-8"))
    luts = []
    for k in range(5):
        fp = os.path.join(a.stage6, "lut", "fold%d_lut.npy" % k)
        if sha(fp) != man["lut_sha256"]["fold%d_lut.npy" % k]:
            sys.exit("조회표 sha256 불일치: %s" % fp)
        lut = np.load(fp, allow_pickle=False)
        assert lut.dtype == np.int32 and lut.shape == (vsize,)
        luts.append(lut)
    models = []
    for k in range(5):
        ck = os.path.join(a.stage6, "model", "fold%d_best.pt" % k)
        if not sha(ck).startswith(EXPECT_CKPT[k]):
            sys.exit("가중치 sha256 불일치: %s" % ck)
        try:
            st = torch.load(ck, map_location="cpu", weights_only=True)
        except Exception as e:
            sys.exit("weights_only=True 로 읽히지 않음 (%s): %s: %s" % (ck, type(e).__name__, e))
        m = build_model(vsize, 128, 128, [3, 5, 7], 0.3)
        m.load_state_dict(st["model"])
        m.eval()
        models.append(m)

    def infer(model, X):                       # score_cv5_test.py main() 의 infer 와 같은 순서
        model.eval()
        out = np.empty(len(X), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(X), a.eval_batch):
                xb = torch.from_numpy(X[i:i + a.eval_batch].astype(np.int64))
                out[i:i + len(xb)] = model(xb).float().cpu().numpy()
        return out

    def score_all(X):
        lg = np.zeros((5, len(X)), dtype=np.float64)
        for k in range(5):
            lg[k] = infer(models[k], np.take(luts[k], X))
        return lg

    cols = ["sha256", "ecosystem", "status", "has_tokens", "seq_len", "n_unk", "input_ids", "extractor_version"] + \
           ["ref_logit_fold%d" % k for k in range(5)] + ["ref_s_cnn5"]
    ref = pd.read_parquet(a.ref, columns=cols).reset_index(drop=True)
    rep["ref_rows"] = int(len(ref))
    rep["ref_input_ids_len"] = sorted({len(x) for x in ref.input_ids})
    dl = {r["sha256"]: r for r in map(json.loads, open(a.download, encoding="utf-8"))}
    tk = {r["sha256"]: r for r in map(json.loads, open(a.tok, encoding="utf-8"))}

    # ---------------- (가) 토큰열 비교 ----------------
    rows = []
    for i, r in ref.iterrows():
        d, t = dl.get(r.sha256), tk.get(r.sha256)
        row = {"i": i, "sha256": r.sha256, "eco": r.ecosystem, "download": d["status"] if d else "absent",
               "tok_run": t["run"] if t else None}
        if t and t["run"] == "ok":
            ri = np.asarray(r.input_ids, dtype=np.int64)
            oi = np.asarray(t["input_ids"], dtype=np.int64)
            ids_eq = ri.shape == oi.shape and bool((ri == oi).all())
            if not ids_eq:
                n = min(len(ri), len(oi))
                diff = np.flatnonzero(ri[:n] != oi[:n])
                first = int(diff[0]) if len(diff) else n
            else:
                first = None
            row.update(ids_equal=ids_eq, seq_len_ref=int(r.seq_len), seq_len_got=int(t["seq_len"]),
                       n_unk_ref=int(r.n_unk), n_unk_got=int(t["n_unk"]), first_diff_pos=first,
                       status_got=t["status"], error_got=t.get("error"),
                       exact=bool(ids_eq and int(r.seq_len) == t["seq_len"] and int(r.n_unk) == t["n_unk"]),
                       ver_got=t.get("extractor_version"), ver_ref=r.extractor_version, tok_t_s=t["t_s"])
        rows.append(row)
    cmp_ = pd.DataFrame(rows)
    rep["ga"] = {
        "download": cmp_.groupby(["eco", "download"]).size().unstack(fill_value=0).to_dict("index"),
        "tok_run": cmp_.tok_run.value_counts(dropna=False).to_dict(),
    }
    c = cmp_[cmp_.tok_run == "ok"].copy()
    c["exact"] = c.exact.astype(bool); c["ids_equal"] = c.ids_equal.astype(bool)
    rep["ga"]["compared"] = int(len(c))
    rep["ga"]["exact"] = int(c.exact.sum())
    rep["ga"]["exact_by_eco"] = c.groupby("eco").exact.agg(["sum", "count"]).astype(int).to_dict("index")
    rep["ga"]["ids_equal"] = int(c.ids_equal.sum())
    rep["ga"]["seq_len_equal"] = int((c.seq_len_ref == c.seq_len_got).sum())
    rep["ga"]["n_unk_equal"] = int((c.n_unk_ref == c.n_unk_got).sum())
    mm = c[~c.exact]
    rep["ga"]["mismatches"] = [
        {"eco": x.eco, "first_diff_pos": x.first_diff_pos, "seq_len_ref": x.seq_len_ref, "seq_len_got": x.seq_len_got,
         "n_unk_ref": x.n_unk_ref, "n_unk_got": x.n_unk_got, "status_got": x.status_got, "error_got": x.error_got,
         "sha12": x.sha256[:12]} for x in mm.itertuples()]
    rep["ga"]["tok_time_s"] = {e: {"median": float(g.tok_t_s.median()), "p95": float(g.tok_t_s.quantile(.95)),
                                   "max": float(g.tok_t_s.max())} for e, g in c.groupby("eco")}
    rep["ga"]["extractor_version_got"] = sorted(set(c.ver_got.dropna()))
    rep["ga"]["extractor_version_ref"] = sorted(set(ref.extractor_version))

    # ---------------- (나) 기준 input_ids 로 CNN ----------------
    Xr = build_X(ref, "input_ids", 2048)
    if Xr.max() >= vsize:
        sys.exit("기준 input_ids 에 어휘 범위를 넘는 id")
    t0 = time.perf_counter()
    lg = score_all(Xr)
    batch_s = time.perf_counter() - t0
    R = ref[["ref_logit_fold%d" % k for k in range(5)]].to_numpy().T
    s = lg.mean(axis=0)
    nb = {"folds": {}, "batch_total_s": batch_s, "rows": int(len(Xr))}
    for k in range(5):
        d = np.abs(lg[k] - R[k])
        nb["folds"][k] = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                          "unk_after_lut_pct": float((np.take(luts[k], Xr) == UNK_ID).mean() * 100)}
    ds = np.abs(s - ref.ref_s_cnn5.to_numpy())
    nb["s_cnn5"] = {"max_abs_diff": float(ds.max()), "mean_abs_diff": float(ds.mean()),
                    "by_eco": {e: {"max": float(ds[ref.ecosystem == e].max()), "mean": float(ds[ref.ecosystem == e].mean())}
                               for e in sorted(ref.ecosystem.unique())}}
    nb["ref_mean_check"] = float(np.abs(R.mean(axis=0) - ref.ref_s_cnn5.to_numpy()).max())
    # 패키지당 추론 시간: 1건씩, 조회표 적용 + 5폴드
    per = []
    with torch.no_grad():
        for i in range(len(Xr)):
            t = time.perf_counter()
            for k in range(5):
                xb = torch.from_numpy(np.take(luts[k], Xr[i:i + 1]).astype(np.int64))
                models[k](xb)
            per.append(time.perf_counter() - t)
    per = np.array(per) * 1000
    nb["per_package_ms"] = {"median": float(np.median(per)), "p95": float(np.percentile(per, 95)),
                            "max": float(per.max()), "mean": float(per.mean())}
    rep["na"] = nb

    # ---------------- (다) 우리 토큰열로 CNN ----------------
    ok_idx = [i for i in range(len(ref)) if (tk.get(ref.sha256[i]) or {}).get("run") == "ok"]
    da = {"rows": len(ok_idx)}
    if ok_idx:
        sub = pd.DataFrame({"input_ids": [tk[ref.sha256[i]]["input_ids"] for i in ok_idx]})
        Xo = build_X(sub, "input_ids", 2048)
        if Xo.max() >= vsize:
            sys.exit("우리 input_ids 에 어휘 범위를 넘는 id")
        lo = score_all(Xo)
        so = lo.mean(axis=0)
        da["folds"] = {}
        for k in range(5):
            d = np.abs(lo[k] - R[k][ok_idx])
            da["folds"][k] = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean())}
        dso = np.abs(so - ref.ref_s_cnn5.to_numpy()[ok_idx])
        exact_mask = np.array([bool(cmp_.loc[i, "exact"]) for i in ok_idx])
        da["s_cnn5"] = {"max_abs_diff": float(dso.max()), "mean_abs_diff": float(dso.mean())}
        da["s_cnn5_tokens_exact"] = ({"n": int(exact_mask.sum()), "max": float(dso[exact_mask].max()),
                                      "mean": float(dso[exact_mask].mean())} if exact_mask.any() else None)
        da["s_cnn5_tokens_differ"] = ({"n": int((~exact_mask).sum()), "max": float(dso[~exact_mask].max()),
                                       "mean": float(dso[~exact_mask].mean()),
                                       "values": sorted([round(float(v), 6) for v in dso[~exact_mask]], reverse=True)[:20]}
                                      if (~exact_mask).any() else None)
        da["vs_na_s_cnn5_max_abs"] = float(np.abs(so - s[ok_idx]).max())
    rep["da"] = da

    os.makedirs(a.out, exist_ok=True)
    cmp_.drop(columns=[]).to_csv(os.path.join(a.out, "tok_compare.csv"), index=False)
    pd.DataFrame({"sha256": ref.sha256, "eco": ref.ecosystem, **{"logit_fold%d" % k: lg[k] for k in range(5)},
                  "s_cnn5": s, "ref_s_cnn5": ref.ref_s_cnn5}).to_csv(os.path.join(a.out, "cnn_na.csv"), index=False)
    with open(os.path.join(a.out, "repro2_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
