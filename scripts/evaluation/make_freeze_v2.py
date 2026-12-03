#!/usr/bin/env python3
"""FREEZE.md 재구성본 생성기.

**원본 `make_freeze.py` 와 `FREEZE.md`(sha256 e422aee6…) 는 2026-11-14 21:42 에
로컬에서 소실됐다.** 원본 생성기가 없으므로 바이트 단위 재현은 불가능하다.
이 스크립트는 **무손상으로 검증된 `test_eval/freeze_inputs.json`(61735a8e…)** 에서
동결 내용을 다시 렌더링하고, 원본이 직접 계산해 문서에만 남겼던 통계는
원본 데이터에서 **재계산**한다.

원칙은 원본과 같다 — 임계값 16개·해시·파라미터를 손으로 옮기지 않는다.
전부 JSON 에서 읽는다.

  $ python make_freeze_v2.py --out FREEZE_RECONSTRUCTED.md
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_test as E

FPR_LABEL = {"fpr0.05": "5%", "fpr0.01": "1%",
             "fpr0.002": "0.2%", "fpr0.001": "0.1%"}
ORDER = ["a_default_86", "b_static_name_37", "c_static_name_old_37",
         "d_full_name_new_86"]
TAG = {"a_default_86": "(a)", "b_static_name_37": "(b)",
       "c_static_name_old_37": "(c)", "d_full_name_new_86": "(d)"}
ROLE = {"a_default_86": "주 보고", "b_static_name_37": "운영 파이프라인",
        "c_static_name_old_37": "해석용 (운영에 쓰지 않는다)",
        "d_full_name_new_86": "민감도 (기준 목록 교체)"}
LOST = "e422aee6a380b40501a23293c91f8222e84cdfeace4b5bcc2779fb77f481d13e"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ident_stats(dv):
    """10·11절 통계 재계산. 원본과 같은 규칙: 묶음 = (group_id, version),
    버전이 ^[vV]?\\d 에 맞지 않으면 합치지 않는다."""
    v = dv["version"].fillna("")
    ok = v.str.match(E.VER_OK).fillna(False)
    key = dv["group_id"].astype(str) + "\x00" + v
    out = {"rule": E.VER_OK, "rows": int(len(dv))}

    # 분리 오류: 버전이 숫자로 시작하지 않는 행 (빈 값 포함)
    bad = dv.loc[~ok]
    out["malformed_rows"] = int(len(bad))
    out["malformed_groups"] = int(bad["group_id"].nunique())
    out["malformed_by_eco"] = bad.groupby("ecosystem").size().to_dict()
    out["malformed_by_label"] = bad.groupby("label").size().to_dict()

    # 중복 사본은 **모든 묶음**에서 센다 — "같은 패키지·버전 사본이 몇 개 있나"는
    # 질문이므로 분리오류 묶음도 포함한다. 합치느냐(병합 규칙)는 별개 문제다.
    def dup_of(mask, pre):
        d = dv.loc[mask].assign(_k=key[mask])
        sz = d.groupby("_k").size()
        dk = set(sz[sz >= 2].index)
        de = d[d["_k"].isin(dk)]
        out[pre + "groups_total"] = int(len(sz))
        out[pre + "dup_groups"] = int(len(dk))
        out[pre + "dup_rows"] = int(sz[sz >= 2].sum())
        out[pre + "dup_groups_by_eco"] = de.groupby("ecosystem")["_k"].nunique().to_dict()
        out[pre + "dup_rows_by_eco"] = de.groupby("ecosystem").size().to_dict()

    dup_of(pd.Series(True, index=dv.index), "")          # 전체 (원본 10절 기준)
    dup_of(ok, "merged_")                                 # 실제로 합쳐지는 것만
    dup_of(~ok, "malformed_")                             # 분리오류라 안 합치는 것

    # 묶음당 1행으로 셀 때
    keep, st = E.dedup_keep_mask(dv)
    out["kept_units"] = int(st["kept"])
    out["dropped"] = int(st["dropped"])
    kd = dv.loc[keep]
    out["kept_by_label"] = kd.groupby("label").size().to_dict()
    return out


def md_models(info):
    L = ["| | 모델 | 피처 | 범주형 | 역할 |", "|---|---|---|---|---|"]
    for n in ORDER:
        m = info["models"][n]
        L.append(f"| {TAG[n]} | `{n}` | {m['n_features']}개 | "
                 f"{', '.join(f'`{c}`' for c in m['cat_features'])} | {ROLE[n]} |")
    return "\n".join(L)


def md_ident(info):
    L = ["| | 피처목록 sha256 | 피처행렬 sha256 | 이름피처 출처 sha256 |",
         "|---|---|---|---|"]
    src = info["name_feature_sources"]
    for n in ORDER:
        m = info["models"][n]
        s = src.get(n, {})
        L.append(f"| {TAG[n]} | `{m['feature_sha256'][:16]}…` | "
                 f"`{m['feature_matrix_sha256'][:16]}…` | "
                 f"`{(s.get('sha256') or '?')[:16]}…` ({s.get('file', '?')}) |")
    return "\n".join(L)


def md_thresholds(info):
    L = ["| 모델 | 상한 | 임계값 | dev Recall | dev TP | dev FP | dev 실제 FPR |",
         "|---|---|---|---|---|---|---|"]
    for n in ORDER:
        for k, lab in FPR_LABEL.items():
            t = info["models"][n]["thresholds"][k]
            tv = ("+inf" if t["threshold"] == float("inf")
                  else f"{t['threshold']:.10f}")
            L.append(f"| {TAG[n]} | FPR≤{lab} | `{tv}` | {t['dev_recall']:.6f} | "
                     f"{t['dev_tp']:,} | {t['dev_fp']:,} | "
                     f"{t['dev_fpr_actual'] * 100:.4f}% |")
    return "\n".join(L)


def md_params(info):
    keys = ["learning_rate", "depth", "iterations", "l2_leaf_reg",
            "border_count", "bootstrap_type", "subsample", "grow_policy", "rsm"]
    L = ["| 모델 | 학습행 | " + " | ".join(f"`{k}`" for k in keys) + " |",
         "|---" * (len(keys) + 2) + "|"]
    for n in ORDER:
        rp = info["models"][n]["resolved_params_full_dev"]
        L.append(f"| {TAG[n]} | {rp.get('train_rows', '?'):,} | "
                 + " | ".join(str(rp.get(k)) for k in keys) + " |")
    return "\n".join(L)


def md_files(info):
    L = ["| 모델 | 파일 | bytes | sha256 (전체) |", "|---|---|---|---|"]
    for n in ORDER:
        m = info["models"][n]
        L.append(f"| {TAG[n]} | `{m['full_model_file']}` | "
                 f"{m['full_model_bytes']:,} | `{m['full_model_sha256']}` |")
    return "\n".join(L)


def md_devperf(info):
    L = ["| 모델 | dev OOF ROC-AUC | dev OOF AP |", "|---|---|---|"]
    for n in ORDER:
        m = info["models"][n]
        L.append(f"| {TAG[n]} | {m['dev_oof_auc']:.6f} | {m['dev_oof_ap']:.6f} |")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", default="test_eval/freeze_inputs.json")
    p.add_argument("--data-dir", default=".")
    p.add_argument("--folds", default="fold_assignment.parquet")
    p.add_argument("--out", default="FREEZE_RECONSTRUCTED.md")
    a = p.parse_args()

    fzh = sha_file(a.freeze)
    info = json.load(open(a.freeze, encoding="utf-8"))
    print(f"입력 {a.freeze} sha256 {fzh}")
    if fzh != "61735a8eb22f41caa1045b5065b6e2fcc12bbe5d0bc8d8982737f8a86deb1403":
        sys.exit("freeze_inputs.json 해시가 동결값과 다르다 — 중단")

    dv = E.assemble("dev", a.data_dir, a.folds)
    if len(dv) != info["dev_rows"]:
        sys.exit(f"dev 행수 {len(dv)} != 동결값 {info['dev_rows']}")
    print(f"dev {len(dv):,}행 조립 (동결값과 일치)")
    st = ident_stats(dv)
    nir = info["name_in_reference_audit"]

    ds = ", ".join(f"{k} {v:,}묶음 {st['dup_rows_by_eco'].get(k, 0):,}행"
                   for k, v in sorted(st["dup_groups_by_eco"].items()))
    dm = ", ".join(f"{k} {v:,}묶음 {st['merged_dup_rows_by_eco'].get(k, 0):,}행"
                   for k, v in sorted(st["merged_dup_groups_by_eco"].items()))
    ms = ", ".join(f"{k} {v:,}행" for k, v in sorted(st["malformed_by_eco"].items()))
    kb = st["kept_by_label"]

    doc = f"""# FREEZE.md (재구성본) — test 평가 전 고정 문서

> ## ⚠ 이 문서는 원본이 아니다
>
> 원본 `FREEZE.md` 는 2026-11-13T02:16:56 에 작성됐고 sha256 은
> `{LOST}` 였다.
> 2026-11-14 21:42:28 에 Windows 저장 공간 센스가 `Downloads` 를 정리하면서
> 원본 문서와 그 생성기 `make_freeze.py` 가 함께 삭제됐다. 생성기가 없으므로
> **바이트 단위 재현은 불가능하며, 이 재구성본의 해시는 원본과 다르다.**
>
> **동결의 실체는 남아 있다.** 원본 문서가 머리에서 선언한
> `freeze_inputs.json` sha256 `{fzh}` 은 한강 클러스터에서 무손상으로 검증됐고,
> 임계값 16개·피처 정체성·모델 해시·해석된 파라미터·결정 규칙·역할 배정·
> 이름 피처 감사가 전부 그 파일에 들어 있다. 아래 3·4·5절은 **그 JSON 에서
> 기계적으로 렌더링**한 것이며 손으로 옮긴 값이 없다.
>
> 10·11절 통계는 원본 생성기가 계산해 문서에만 남겼던 값이라 JSON 에 없다.
> **원본 데이터(`fold_assignment.parquet` + 조립 입력)에서 같은 규칙으로
> 재계산**했다. 재계산본이며 원본 렌더링이 아니다.
>
> 재구성 {time.strftime('%Y-%m-%dT%H:%M:%S')} · 생성 `make_freeze_v2.py`
> 열람 기록은 `TEST_ACCESS_LOG.md` 에 있다.

동결 입력 `freeze_inputs.json` sha256 `{fzh}`
동결 입력 작성 시각 `{info['created']}`

dev {info['dev_rows']:,}행 (악성 {info['dev_pos']:,} / 정상 {info['dev_neg']:,}),
기존 5겹 fold. 결측 범주 `{info['na_cat']}`, 수치 dtype `{info['numeric_dtype']}`,
seed {info['seed']}.
**원본 문서는 작성 전에 test 행을 읽지 않았다.** 1차 test 열람은 그보다 뒤인
2026-11-14T16:00:55 에 이뤄졌다 (`TEST_ACCESS_LOG.md` #1).

## 0. 평가 대상 모델 4종

{md_models(info)}

{md_ident(info)}

피처 해시 표준형: {info['feature_hash_canonical_form']}

## 1. 비교의 의미 (test 결과와 무관하게 유지)

| 비교 | 뜻 |
|---|---|
| (a) vs (c) | {info['comparison_semantics']['a_vs_c']} |
| (c) vs (b) | {info['comparison_semantics']['c_vs_b']} |
| (a) vs (d) | {info['comparison_semantics']['a_vs_d']} |

- 주 보고 모델: **{info['comparison_semantics']['primary_report_model']}**
- 민감도 분석: {info['comparison_semantics']['sensitivity_model']}
- 운영 파이프라인: {info['comparison_semantics']['pipeline_model']}
- 해석 전용: {info['comparison_semantics']['interpretive_only']}
- **{info['comparison_semantics']['roles_fixed']}**

## 2. 이름 피처 감사 (dev 전용)

`name_in_reference` × `name_contains_popular` 교차표 (라벨별):

```
{json.dumps(nir['crosstab_by_label'], ensure_ascii=False, indent=2)}
```

| 항목 | 값 |
|---|---|
| `name_in_reference=1` 행수 | {nir['in_reference_true_rows']:,} |
| 그중 기존 `contains_popular=1` | {nir['in_reference_true_cp_old_1']:,} ({nir['in_reference_true_cp_old_1_pct']}%) |
| 그중 재추출에서 0으로 바뀐 행 | {nir['of_those_changed_to_0']:,} ({nir['of_those_changed_to_0_pct']}%) |
| `name_in_reference` 비율 | {json.dumps(nir['name_in_reference_rate'], ensure_ascii=False)} |
| 자기포함 증거 | {nir['self_inclusion_evidence']} |
| **판정** | **{nir['verdict']}** |
| `name_in_reference` 제외 사유 | {nir['name_in_reference_exclusion_reason']} |

## 3. 임계값

규칙: **{info['threshold_rule']}**

{md_thresholds(info)}

## 4. 해석된 파라미터와 모델 파일

{md_params(info)}

### 모델 파일 (2단계가 그대로 적재해 쓴다)

{md_files(info)}

### 이름 피처 출처

```
{json.dumps(info['name_feature_sources'], ensure_ascii=False, indent=2)}
```

### dev OOF 성능 (참고)

{md_devperf(info)}

## 5. 결정 규칙

- 튜닝본 채택 여부는 **dev의 쌍대 부트스트랩과 시드 변동으로만** 정한다
- **test 수치는 모델 선택에 쓰지 않는다**
- 돌고 있는 튜닝 잡의 탐색 범위·중단 시점을 test 결과에 맞춰 바꾸지 않는다
- 결과를 보고 설정을 바꿔 다시 돌리지 않는다. 수치가 예상과 달라도 그대로 보고한다

## 6. 알려진 한계

npm 기준 목록은 release_v2의 **dev benign npm 이름에서 선택**됐다. 자기 이름 제외는
자기만 뺀 것이고 **다른 benign 이름과 관련 이름은 목록에 남아 있다**
→ **npm 유사도 피처에 잔여 라벨 연관이 있을 수 있다.** 기준 목록은 이 감사의 추출
전에 동결됐으나, **이전 모델 평가 시점 이전의 가용성은 소급 증명할 수 없다.**

## 7. test 열람 기록

**원본 7절의 표는 이 재구성본에서 복원하지 않는다.** 원본 문서는 "이후 수정 금지"와
"열 때마다 이 표에 추가한다"를 동시에 요구해 충돌했고, 그래서 기록을 별도 파일
`TEST_ACCESS_LOG.md` 로 옮겼다. **열람 기록의 정본은 그 파일이다.**

## 8. 보고 항목 (미리 고정)

test에서 아래를 **모두** 보고한다. 일부만 골라 보고하지 않는다.
**모델 (a)·(b)·(c)·(d) 네 개 모두 같은 항목으로** 보고한다.

- ROC-AUC, AP
- 고정 임계값 4개에서의 **Recall, 실제 FPR, 탐지·오탐 건수**
- 참고: **test 자체에서 FPR≤5%가 되는 지점의 Recall** — 고정 임계값 결과와 **구분해 표기**
- 생태계별(npm, pypi, gem) 동일 항목
- 신뢰구간: **test의 `component_id` 단위 부트스트랩 1,000회**
- **dev OOF 수치와 나란히 놓은 비교표**
- 악성 비율을 0.1%로 가정했을 때 임계값별 정밀도

## 9. 임계값 이전에 대한 주의

임계값은 **폴드 모델의 OOF**에서 정했고, test 예측은 **dev 전체로 학습한 모델**이 한다.
두 모델의 점수 분포가 조금 달라 **test의 실제 FPR이 상한과 다를 수 있다.**
그래서 실제 FPR을 **항상 함께 보고**하고, **상한과 차이가 나도 임계값을 다시 정하지 않는다.**

순수 기본값에서는 이 차이가 더 커질 수 있다 — `learning_rate`가 학습 행 수에 따라
자동으로 달라지므로 두 모델은 하이퍼파라미터까지 미세하게 다르다(4절 표 참조).

## 10. 중복 사본에 대한 민감도 분석 (재계산)

같은 패키지·버전이 **다른 sha256의 사본**으로 여러 번 들어 있어 같은 패키지가
여러 번 집계된다. 묶음 기준은 **`(group_id, version)`**, 유지 규칙은 sha256 오름차순
첫 행이다.

**사본이 몇 개 있나** (모든 묶음 기준. 분리오류 묶음도 센다):

| 항목 | 값 |
|---|---|
| 묶음 총수 | {st['groups_total']:,} |
| 2행 이상 묶음 | **{st['dup_groups']:,}묶음 {st['dup_rows']:,}행** |
| 생태계별 | {ds} |

**실제로 합쳐지는 것** (분리오류 묶음은 병합 규칙상 제외 — 11절):

| 항목 | 값 |
|---|---|
| 2행 이상 묶음 | {st['merged_dup_groups']:,}묶음 {st['merged_dup_rows']:,}행 |
| 생태계별 | {dm} |
| 병합 제외 (분리오류) | **{st['malformed_dup_groups']:,}묶음 {st['malformed_dup_rows']:,}행** |
| 묶음당 1행으로 셀 때 | **{st['kept_units']:,}단위** (제거 {st['dropped']:,}행) |
| 라벨별 단위수 | 정상 {kb.get(0, 0):,} / 악성 {kb.get(1, 0):,} |

검산: {st['merged_dup_groups']:,} + {st['malformed_dup_groups']:,} = {st['dup_groups']:,}묶음,
{st['merged_dup_rows']:,} + {st['malformed_dup_rows']:,} = {st['dup_rows']:,}행

## 11. 알려진 데이터 문제 — 이름·버전 분리 오류 (재계산)

버전이 정규식 `{st['rule']}` 에 맞지 않는 행은 **묶지 않는다.** 파일명에서 이름과
버전을 분리할 때 생긴 오류이기 때문이다 (예: `foo-bar-baz-1.6.0` →
이름 `foo`, 버전 `bar`).

| 항목 | 값 |
|---|---|
| 분리 오류 행 | **{st['malformed_rows']:,}행** / {st['malformed_groups']:,}묶음 |
| 생태계별 | {ms} |
| 라벨별 | 정상 {st['malformed_by_label'].get(0, 0):,} / 악성 {st['malformed_by_label'].get(1, 0):,} |

이 처리는 **보수적**이다 — 합칠 수 있었던 사본을 합치지 않아 중복이 남을 뿐,
없는 중복을 만들지 않는다. 누수 방향이 아니다. **분할을 다시 만들지 않는다.**

분리 오류 행은 **잘린 이름으로 7개 이름 피처가 계산됐다.** 모델 (b)와 (d)도 이 영향을
물려받는다. 잘린 이름이 실제 인기 패키지명과 일치하는 경우가 있어
`name_contains_popular` 가 1이 되기도 한다.
**운영 파이프라인에서는 이름과 버전을 파일명에서 분리하지 않고 레지스트리가 제공하는
값을 쓴다.**

### 설계 전제 (이번 고정에서 고치지 않는다)

- `fold` 는 release_v2 가 준 것을 그대로 쓴다. 다시 나누지 않는다
- 묶음 민감도는 **보고 시 함께 제시**하고, 주 결과는 전체 행 기준으로 둔다
- 분리 오류를 사후 교정하지 않는다. 교정하면 동결 이후 입력이 바뀐다
"""
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(doc)
    print(f"\n{a.out} 작성")
    print(f"  행수 {doc.count(chr(10)) + 1} / 문자 {len(doc)}")
    print(f"  sha256 {sha_file(a.out)}")
    print(f"\n원본(소실) sha256 {LOST}")
    print("재구성본은 원본과 해시가 다르다. 문서 머리에 그 사실을 적었다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
