#!/usr/bin/env python3
"""table3_table2_v2.py 에 4~5 단계 수정을 적용한다."""
import io

p = "table3_table2_v2.py"
s = io.open(p, encoding="utf-8").read()
n0 = len(s)

# ---------- 4. isolation_forest 두 변종 ----------
old_if = (
    '    M["isolation_forest"] = ("impute", "iforest",\n'
    '                             IsolationForest(random_state=SEED, n_jobs=-1))'
)
new_if = (
    '    # 이전 스크리닝(AUC 0.8051)과 이번(0.533)의 차이를 가리기 위해 두 변종을 모두 낸다.\n'
    '    #   iforest_all    : 학습 폴드 전체로 적합 (악성 52% 포함)\n'
    '    #   iforest_benign : 학습 폴드의 정상만으로 적합 (고전적 이상탐지 설정)\n'
    '    M["isolation_forest"] = ("impute", "iforest_all",\n'
    '                             IsolationForest(random_state=SEED, n_jobs=-1))\n'
    '    M["isolation_forest_benign"] = ("impute", "iforest_benign",\n'
    '                                    IsolationForest(random_state=SEED, n_jobs=-1))'
)
assert old_if in s, "iforest 정의 못 찾음"
s = s.replace(old_if, new_if, 1)

old_fit = (
    '    if kind == "iforest":\n'
    '        from sklearn.base import clone\n'
    '        e = clone(est); e.fit(Xtr)                     # 비지도: 라벨 안 씀\n'
    '        return -e.decision_function(Xte)               # 높을수록 이상'
)
new_fit = (
    '    if kind in ("iforest", "iforest_all"):\n'
    '        from sklearn.base import clone\n'
    '        e = clone(est); e.fit(Xtr)                     # 비지도: 라벨 안 씀\n'
    '        return -e.decision_function(Xte)               # 높을수록 이상\n'
    '    if kind == "iforest_benign":\n'
    '        from sklearn.base import clone\n'
    '        e = clone(est)\n'
    '        e.fit(Xtr[ytr == 0])                           # 정상만으로 적합\n'
    '        return -e.decision_function(Xte)'
)
assert old_fit in s, "iforest fit 분기 못 찾음"
s = s.replace(old_fit, new_fit, 1)

# ---------- 5. 표3 루프: 이어하기 + 즉시 저장 + SVM 주입 ----------
old3 = '''        for nm, (mode, kind, est) in MODELS.items():
            if nm == "catboost" or kind == "missing":
                continue
            if only and nm not in only:
                continue
            print(f"\\n[표3] {nm} (전처리 {mode})")
            o, nt = run_oof(dev, A, y, fold, comp, kind, mode, est, nm)
            res[nm], oofs[nm], prepro[nm] = at_limits(y, o), o, nt
            print(f"  AUC {res[nm]['auc']:.6f} AP {res[nm]['ap']:.6f} "
                  f"R@5% {res[nm]['recall_fpr0.05']:.6f}")'''

new3 = '''        for nm, (mode, kind, est) in MODELS.items():
            if nm == "catboost" or kind == "missing":
                continue
            if only and nm not in only:
                continue
            print(f"\\n[표3] {nm} (전처리 {mode})")
            o = try_resume(a.out, nm, dev_sha, y, fold) if a.resume else None
            if o is None:
                o, nt = run_oof(dev, A, y, fold, comp, kind, mode, est, nm)
            else:
                nt = ["이어하기: 저장된 OOF 재사용"]
                print(f"    {nm}: 저장된 OOF 재사용 (학습 생략)")
            res[nm], oofs[nm], prepro[nm] = at_limits(y, o), o, nt
            if kind in ("iforest", "iforest_all", "iforest_benign"):
                # 부호 관례 진단: 이전 스크리닝은 AUC<0.5 면 뒤집어 보고했다
                res[nm]["auc_flipped"] = float(auc_ap(y, -o)[0])
                print(f"    (부호 뒤집은 AUC {res[nm]['auc_flipped']:.6f})")
            save_model(a.out, nm, dev_sha, fold, y, o, res[nm], nt)
            print(f"  AUC {res[nm]['auc']:.6f} AP {res[nm]['ap']:.6f} "
                  f"R@5% {res[nm]['recall_fpr0.05']:.6f}")

        # SVM RBF 전량: 별도 잡의 OOF 를 읽어 표 3 에 넣는다 (여기서 학습하지 않는다)
        if os.path.exists(a.oof_svm):
            print("\\n[표3] svm_rbf (별도 잡 OOF 읽기)")
            o = load_ext_oof(a.oof_svm, dev_sha, y, fold, "svm_rbf")
            res["svm_rbf"] = at_limits(y, o)
            oofs["svm_rbf"] = o
            prepro["svm_rbf"] = ["별도 잡 svm_full.py: 중위수 대치 -> 학습 폴드 "
                                 "표준화 -> static_parse_method one-hot(89열), "
                                 "SVC(rbf, C=1.0, gamma=scale), decision_function",
                                 "출처 " + a.oof_svm + " sha256 " + sha(a.oof_svm)]
            save_model(a.out, "svm_rbf", dev_sha, fold, y, o, res["svm_rbf"],
                       prepro["svm_rbf"])
            print(f"  AUC {res['svm_rbf']['auc']:.6f} "
                  f"AP {res['svm_rbf']['ap']:.6f} "
                  f"R@5% {res['svm_rbf']['recall_fpr0.05']:.6f}")
        else:
            print("\\n!! SVM OOF 없음: " + a.oof_svm + " — 표 3 에서 빠진다")'''

assert old3 in s, "표3 루프 못 찾음"
s = s.replace(old3, new3, 1)

io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("4~5 적용: %d -> %d 바이트" % (n0, len(s)))
