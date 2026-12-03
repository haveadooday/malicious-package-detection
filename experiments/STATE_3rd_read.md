# 3차 열람 준비 — 중단 시점 상태 (2026-11-20 00:07)

사용자 지시로 2단계 gem 항목 도중 중단. test 라벨은 읽지 않았고, 점수와 합치지 않았다.

## 끝난 것

| 단계 | 상태 |
| --- | --- |
| 0단계 재고 확인 | 완료 |
| 1단계 BKC test 토큰화 | 완료 (test 7,972건) |
| 2단계 ① staging_manifest | 완료 (받기만) |
| 2단계 ② npm_benign_dataset.zip | 완료 (test 1,921건), ZIP 삭제됨 |
| 2단계 ③ pypi_malregistry.zip | 완료 (test 2,501건), ZIP 삭제됨 |
| 2단계 ④ gem 폴더 5개 | **다운로드 43%에서 중단** |
| 2단계 ⑤~⑦ | 시작 안 함 |
| 3~6단계 | 시작 안 함 |

## test 토큰화 누적

- 합집합(sha256 중복 제거) **11,701 / 28,994**
- out_bkc 7,972 · out_npm_benign 1,921 · out_pypi_malregistry_r2 2,501 (단순 합 12,394)
- 겹침: out_bkc ∩ out_pypi_malregistry_r2 = 693건. 나머지 쌍은 0
- **남은 숙제**: 겹친 693건의 토큰열이 실제로 같은지 2단계 마지막 집계에서 확인해 보고할 것

## 산출물 위치

- `C:\work\release_v2\test\out_bkc\` / `out_npm_benign\` / `out_pypi_malregistry_r2\`
  각각 sequences_L2048.parquet, summary.json, run_config.json, SHA256SUMS
- WSL `~/gate/test/out_*` 에 parts 포함 원본 (이어하기용)
- manifest(경로 포함)와 errors.jsonl 은 WSL 안에만 있다. 밖으로 내보내지 않았다

## 코드 동일성

모든 실행에서 동일:
- vocab_sha256 `b0296b5c80b5dad42081dafa496258ce4af9bd231f86d6bbb2463b2b24d6dcd8`
- code_sha256 `42f7e959200b59da34233f34ffe068b543efa2f71728b377ded31c79d8f88fe2`
- 추출기 3개 파일(hook_first_sequences.py, archive.py, tokenize_to_ids.py) 수정 없음

## 확장자 종류 불일치 처리 (ANNEX_F 기재 항목)

문구 초안: "상위 ZIP 안의 이름이 데이터셋의 파일명과 형식이 다른 경우, 해시를 확인한 뒤
데이터셋의 파일명으로 읽었다. 건수 N."

현재 N = 89 (pypi_malregistry.zip: dev 5, test 84, 전부 targets `.whl` vs 원본 `.tar.gz` 계열).
out_bkc 0건, out_npm_benign 0건 (소급 검사 완료).
2단계가 끝나면 N 을 전체 합계로 갱신할 것.

## 중단 지점

- `D:\professor\gdrive_dl\gems\` 에 **6,429 / 14,929개 (2.7GB / 7.87GB)**. `.partial` 0개
- 5개 폴더를 한 폴더에 모아 받는 중 (make_manifest `--root` 가 재귀라 문제 없음,
  파일명 순위 접두로 충돌 없음)
- rclone 프로세스 모두 종료됨. D: 여유 88GB

## 이어서 할 것

1. gem 다운로드 재개 (같은 명령, 이미 받은 파일은 건너뛴다):
   ```
   rclone copy gdrive: D:/professor/gdrive_dl/gems --drive-root-folder-id <폴더ID> \
     --transfers 32 --checkers 32 --stats-one-line --stats 120s \
     --log-file D:/professor/gdrive_dl/rclone_gems.log --log-level INFO
   ```
   폴더 ID 5개: 1d5RQ3CH9VfmYi4SRILh_k7racZsdUtEh / 1tJWlABRnVn6fmKtpFcDjHBQ9djoxnG9H /
   1Z0lPNj-sWYol3MFW5UQRqorwCNvT2bvb / 1LjZDRParijIQx7gDkWh6jj6R8zeC9X_- /
   1YzOmcHFNZjjVZr9QtXG0dKWmhAvVugWV

2. 처리: `wsl bash /mnt/c/work/wsl_gate/step2_item.sh gems root /mnt/d/professor/gdrive_dl/gems`

3. 남은 소스 (파일 ID·크기는 아래)
   - pypi_top_1to (폴더) `1LzfwR-QYFCY9ynrPubejJObq3hMCtf7k` — 1,904개 2.99GB
   - DataDog ZIP `1itlw969NHuHnH2pMjJgf4GmL2JtQcede` — 21,166,805,462B (dev 표본만 먼저 restage)
   - pypi_top_13898.zip `12GyMXWGNFLuSAjfRNTWxetj3YptyQShH` — 17,842,501,168B
   - pypi_top_17001to30000 `1MVlRx5pbj-572el9qB6TdLDT6_4oE9jK` — 16,184,014,270B
   - pypi_top_30001to50000_18097.zip `1qiSn2jmd9yEVfcTynH7OT34qKsg-X43J` — 23,028,851,948B

## 환경에서 걸린 것들

- `wsl.exe` 호출마다 마운트 네임스페이스가 분리된다. 마운트와 실행을 한 호출에 묶어야 한다
- Git Bash 가 `/mnt/...` 를 변환한다. 인자로 넘기지 말고 따옴표 안에 둘 것
- Git Bash 큰따옴표 안의 `\\$n` 에서 변수가 전개되지 않았다. 목적지 경로는 슬래시로 쓸 것
- rclone 작은 파일: `--transfers 8` 초당 1개 → `--transfers 32` 초당 4~7개
- rclone 큰 파일: 단일 스트림 3~9 MiB/s. 남은 73GiB 는 `--multi-thread-streams 12`,
  `--multi-thread-cutoff 100M`, `--drive-pacer-min-sleep 10ms` 를 시도할 것
- rclone 공용 client_id 는 2026년 중 중단 예정 (로그 경고). 필요해지면 본인 것 발급

## 만든 스크립트

- `C:\work\wsl_gate\step1_bkc.sh` — 1단계
- `C:\work\wsl_gate\step2_item.sh` — 2단계 항목 1개 처리 (21b 확장자 검사 포함)
- `C:\work\wsl_gate\fix_ext.py` — 확장자 종류 불일치 점검·재배치
- `C:\work\wsl_gate\watch1.sh` / `watch2.sh` — 진행 감시
