# scripts

실험에 쓴 스크립트를 목적별로 나눴습니다.
패키지 단위 자료와 모델 가중치는 공개하지 않아서, 그대로 실행되지는 않습니다.

| 폴더 | 내용 | 대표 파일 |
|---|---|---|
| `training/` | 모델 학습, 앙상블, 하이퍼파라미터 탐색 | `train_cnn1d.py`, `tune_catboost_v2.py`, `stack_final.py`, `fit_final.py` |
| `evaluation/` | 평가 기준 고정, 시험 세트 평가, 표 계산 | `make_freeze_v2.py`, `eval_test.py`, `table3_table2_v2.py`, `eco_thresholds_b.py` |
| `validity/` | 내용 중복, 처음 보는 표본, 크기 통제, 결합 효과 검증 | `token_dup_audit.py`, `compare_firstseen.py`, `size_control.py`, `blend_c_final.py` |
| `name_features/` | 인기 패키지 이름과의 유사도 특징 계산 | `compute_name_features.py` |
| `jobs/` | 클러스터 작업 제출 스크립트 | `job_eval.sh` |
| `tools/` | 환경 점검과 보조 스크립트 | `probe_env.py` |

`validity/review4/`와 `validity/regroup/`에는 추가 검증 실험이 단계별(A~H)로 들어 있습니다.
각 실험의 결과는 [`../results/`](../results/README.md)의 같은 이름 폴더에, 보고서는 [`../docs/reports/`](../docs/reports)에 있습니다.
