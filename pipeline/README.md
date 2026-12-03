# pipeline

실시간 탐지 파이프라인의 코드입니다. 서버에서 실제로 돌린 코드를 2026-12-03 기준으로 옮겼습니다.

| 폴더 | 내용 | 대표 파일 |
|---|---|---|
| `stage1/` | 저장소 피드 수집, 정적·이름 특징 추출, 1단계 채점 | `feeds.py`, `extract_batch.py`, `scoring.py`, `run.py` |
| `ops/` | 2단계 대기열과 샌드박스 실행기, 격리 규칙, 상시 가동 스크립트 | `dynamic_queue.py`, `dynamic_runner.py`, `sandbox_fw.sh`, `sandbox_cgroup.sh` |
| `stage2/` | 동적 특징 추출, 토큰화, CNN 채점, 결합 판정 | `stage6.py`, `s6_feat.py`, `s6_cnn.py`, `s6_full.py` |
| `measurement/operations/` | 운영 집계, 처리량 측정 | `paper_stats.py`, `bench_workers.py` |
| `measurement/reproducibility/` | 동적 특징·토큰·CNN 재현성 검증 | `dyn_compare.py`, `cnn_repro.py` |
| `measurement/guarddog/` | GuardDog 정적 검사와의 비교 | `k6_scan.py`, `k6_report.py` |
| `docs/` | 2단계 설계 문서 | `DYNAMIC_STAGE_DESIGN.md`, `STAGE6_REQUIREMENTS.md` |
| `config/` | 설정 예시 | `pipeline.example.yaml` |

## 흐름

1. `stage1/`이 세 저장소의 새 패키지를 받아 메모리에서 특징을 뽑고 1단계 모델로 채점했습니다.
2. 경보된 패키지 중 행동 신호가 있는 것만 `ops/dynamic_queue.py`가 대기열에 넣었습니다.
3. `ops/dynamic_runner.py`가 격리된 샌드박스에서 패키지를 실행했습니다.
4. `stage2/`가 실행 결과로 동적 특징을 만들고, 표 모델과 토큰 CNN을 결합해 최종 점수를 냈습니다.

## 참고

- 서버 주소와 계정 이름은 `<SERVER>`, `<IP>`, `<ACCOUNT>` 같은 자리표시로 바꿨습니다.
- 모델 파일, 실제 설정, 수집한 패키지, 실행 결과는 들어 있지 않아서 그대로 실행되지는 않습니다.
- 검토 사이트와 운영 규칙 문서는 운영 중인 서비스의 보안을 위해 공개하지 않았습니다.
