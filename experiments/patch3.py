#!/usr/bin/env python3
"""핵심 버그(키 불일치) 수정 + 부트스트랩을 저장 뒤로 옮기고 조건별 증분 기록."""
import io

p = "table3_table2_v2.py"
s = io.open(p, encoding="utf-8").read()
n0 = len(s)

# ---------- 6. 표2 루프도 즉시 저장 ----------
old_ab = '''        o, _ = run_oof(dev, cols, y, fold, comp, "cb", "native_nan_cat", None, sn)
        ab[sn] = {"n_features": len(cols), "n_cat": ncat, **at_limits(y, o)}
        oofs["AB__" + sn] = o
        print(f"  AUC {ab[sn]['auc']:.6f} R@5% {ab[sn]['recall_fpr0.05']:.6f}")'''
new_ab = '''        o = try_resume(a.out, "AB__" + sn, dev_sha, y, fold) if a.resume else None
        if o is None:
            o, _ = run_oof(dev, cols, y, fold, comp, "cb", "native_nan_cat",
                           None, sn)
        else:
            print(f"    {sn}: 저장된 OOF 재사용 (학습 생략)")
        ab[sn] = {"n_features": len(cols), "n_cat": ncat, **at_limits(y, o)}
        oofs["AB__" + sn] = o
        save_model(a.out, "AB__" + sn, dev_sha, fold, y, o, ab[sn],
                   ["표2 조건: " + sn])
        print(f"  AUC {ab[sn]['auc']:.6f} R@5% {ab[sn]['recall_fpr0.05']:.6f}")'''
assert old_ab in s, "표2 루프 못 찾음"
s = s.replace(old_ab, new_ab, 1)

# ---------- 7. ★ 핵심 버그: ab 키와 oofs 키가 달라 KeyError ----------
#   ab["동적 전체 제외 (모델 (c) 재사용)"]  vs  oofs["AB__동적 전체 제외"]
#   ci_rows 가 k.replace("AB__","") -> "동적 전체 제외" 로 ab 를 찾아 터졌다.
#   키를 맞추고, (c) OOF 도 dev 행 순서로 정렬한다.
old_c = '''    if os.path.exists(a.oof_c):
        oc2 = pd.read_parquet(a.oof_c)
        mm = at_limits(oc2["y_true"].to_numpy().astype(int), oc2["score"].to_numpy())
        ab["동적 전체 제외 (모델 (c) 재사용)"] = {
            "n_features": 37, "n_cat": 1, **mm,
            "source": f"{a.oof_c} sha256 {sha(a.oof_c)}",
            "note": "이 조건은 모델 (c) c_static_name_old_37 과 피처 구성이 동일하므로 "
                    "동결 산출물을 재사용했다. 새로 학습하지 않았다."}
        oofs["AB__동적 전체 제외"] = oc2["score"].to_numpy()
        print(f"\\n[표2] 동적 전체 제외 = 모델 (c) 재사용: AUC {mm['auc']:.6f}")'''
new_c = '''    C_KEY = "동적 전체 제외"
    if os.path.exists(a.oof_c):
        # 위치 기반 부트스트랩을 쓰므로 dev 행 순서로 정렬해야 한다
        oc_s = load_ext_oof(a.oof_c, dev_sha, y, fold, "모델 (c)")
        mm = at_limits(y, oc_s)
        # ab 키와 oofs 키를 반드시 같게 둔다 (이전 실패 원인: KeyError)
        ab[C_KEY] = {
            "n_features": 37, "n_cat": 1, **mm,
            "source": a.oof_c + " sha256 " + sha(a.oof_c),
            "note": "이 조건은 모델 (c) c_static_name_old_37 과 피처 구성이 동일하므로 "
                    "동결 산출물을 재사용했다. 새로 학습하지 않았다."}
        oofs["AB__" + C_KEY] = oc_s
        save_model(a.out, "AB__" + C_KEY, dev_sha, fold, y, oc_s, ab[C_KEY],
                   ["모델 (c) 재사용 — 새로 학습하지 않았다"])
        print(f"\\n[표2] {C_KEY} = 모델 (c) 재사용: AUC {mm['auc']:.6f}")'''
assert old_c in s, "(c) 재사용 블록 못 찾음"
s = s.replace(old_c, new_c, 1)

# ---------- 8. 부트스트랩: 모든 저장이 끝난 뒤 + 조건별 증분 기록 ----------
old_boot = '''    # ---------- 쌍대 CI ----------
    print("\\n쌍대 component 부트스트랩 (1,000회, 시드 42)")
    base3 = oofs["catboost"]; base2 = oofs["AB__전체 86"]
    acc3 = {k: {l: [] for l in LIMS} for k in oofs if not k.startswith("AB__")}
    acc2 = {k: {l: [] for l in LIMS} for k in oofs if k.startswith("AB__")}
    for idx in boot.rowsets(a.n_boot):
        yb = y[idx]
        if len(set(yb.tolist())) < 2:
            continue
        for l in LIMS:
            r3 = recall_at(yb, base3[idx], l); r2 = recall_at(yb, base2[idx], l)
            for k in acc3:
                acc3[k][l].append(recall_at(yb, oofs[k][idx], l) - r3)
            for k in acc2:
                acc2[k][l].append(recall_at(yb, oofs[k][idx], l) - r2)
    def ci_rows(acc, baseline_name, store):
        out = []
        for k, d in acc.items():
            for l in LIMS:
                lo, hi = Q(d[l])
                nm = k.replace("AB__", "")
                dd = store[nm][f"recall_fpr{l:g}"] - (
                    store[baseline_name][f"recall_fpr{l:g}"])
                out.append({"group": baseline_name, "name": nm, "limit": l,
                            "delta": dd, "lo": lo, "hi": hi,
                            "sig": "유의" if (lo > 0 or hi < 0) else "유의하지 않다"})
        return out
    rows = ci_rows(acc3, "catboost", res) + ci_rows(acc2, "전체 86", ab)

    # ---------- 저장 ----------
    for k, o in oofs.items():
        if k.startswith("AB__"):
            continue
        pd.DataFrame({"sha256": dev["sha256"], "fold": fold,
                      "y_true": y.astype(np.int8), "score": o}).to_parquet(
            os.path.join(a.out, "oof", f"{k}.parquet"), index=False)
    pd.DataFrame(res).T.to_csv(os.path.join(a.out, "table3.csv"))
    pd.DataFrame(ab).T.to_csv(os.path.join(a.out, "table2.csv"))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "paired_ci.csv"), index=False)'''

new_boot = '''    # ---------- 표 먼저 저장 (부트스트랩 전에) ----------
    #   이전 실패에서 18분의 학습이 버려졌다. 점추정치와 OOF 는 이미 모델별로
    #   기록됐고, 여기서 표까지 확정해 둔다. 부트스트랩이 터져도 남는다.
    pd.DataFrame(res).T.to_csv(os.path.join(a.out, "table3.csv"))
    pd.DataFrame(ab).T.to_csv(os.path.join(a.out, "table2.csv"))
    print("\\ntable3.csv / table2.csv 저장 완료 (부트스트랩 전)")

    # ---------- 쌍대 CI: 조건 하나가 끝날 때마다 덧붙여 쓴다 ----------
    print(f"\\n쌍대 component 부트스트랩 ({a.n_boot}회, 시드 {SEED})")
    base3 = oofs["catboost"]
    base2 = oofs["AB__전체 86"]
    # 키 정합성 선검사: 없는 키를 미리 잡아 부트스트랩 비용을 버리지 않는다
    bad = ([k for k in oofs if not k.startswith("AB__") and k not in res]
           + [k for k in oofs if k.startswith("AB__")
              and k.replace("AB__", "") not in ab])
    if bad:
        sys.exit(f"FATAL: oofs 키가 res/ab 에 없다 {bad} — 집계 전에 멈춘다")
    idxs = list(boot.rowsets(a.n_boot))
    cip = os.path.join(a.out, "paired_ci.jsonl")
    open(cip, "w", encoding="utf-8").close()
    rows = []
    for k in sorted(oofs):
        isab = k.startswith("AB__")
        nm = k.replace("AB__", "")
        base = base2 if isab else base3
        store, bname = (ab, "전체 86") if isab else (res, "catboost")
        if nm == bname:
            continue
        acc = {l: [] for l in LIMS}
        for idx in idxs:
            yb = y[idx]
            if len(set(yb.tolist())) < 2:
                continue
            ok = oofs[k][idx]
            bk = base[idx]
            for l in LIMS:
                acc[l].append(recall_at(yb, ok, l) - recall_at(yb, bk, l))
        for l in LIMS:
            lo, hi = Q(acc[l])
            dd = (store[nm][f"recall_fpr{l:g}"]
                  - store[bname][f"recall_fpr{l:g}"])
            r = {"group": bname, "name": nm, "limit": l, "delta": dd,
                 "lo": lo, "hi": hi,
                 "sig": "유의" if (lo > 0 or hi < 0) else "유의하지 않다"}
            rows.append(r)
            with open(cip, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False, default=float) + "\\n")
        print(f"    {nm}: CI 완료 (기준 {bname})", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "paired_ci.csv"), index=False)'''

assert old_boot in s, "부트스트랩 블록 못 찾음"
s = s.replace(old_boot, new_boot, 1)

io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("6~8 적용: %d -> %d 바이트" % (n0, len(s)))
