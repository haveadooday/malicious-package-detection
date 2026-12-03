# results

실험별 집계 결과입니다. 건수·비율·지표만 들어 있고, 패키지 단위 자료는 없습니다.

| 폴더 | 내용 |
|---|---|
| `test_result/`, `test_result_e/`, `test_eval/`, `test/` | 시험 세트 최종 평가 |
| `t32_final/`, `hg_t3/` | 알고리즘 비교와 특징군 비교 표 |
| `screening/`, `tuning_v2/` | 하이퍼파라미터 탐색 기록 |
| `stack_c/`, `stack_final/`, `stack_vs_tuned/` | 스태킹 앙상블 |
| `paired_e_vs_a/` | 탐색한 설정과 기본 설정의 쌍체 비교 |
| `cnn_980103/`, `cnn_980508/` | 토큰 1D-CNN 교차검증 |
| `cnn_vs_catboost/`, `cnn_blend_tuned/` | 표 모델과 CNN 비교 |
| `blend_c/`, `blend_full_dev/`, `blend_size_base/`, `transduction/` | 표 모델과 CNN 결합 효과 |
| `size_control_hg/` | 패키지 크기 통제 |
| `devtest_dup/`, `dup_audit/` | 내용 중복 점검 |
| `firstseen/`, `firstseen_fv/` | 처음 보는 표본만으로 평가 |
| `regroup/` | 토큰열로 묶어 다시 분할한 실험 |
| `cascade/`, `cascade_v2/` | 정적 모델 → 전체 모델 연쇄 판정 |
| `review4/` | 추가 검증 실험 (A~H) |

최상위의 `split_label_counts.csv`, `dev_fold_label_counts.csv`는 분할별 정상·악성 건수입니다.
