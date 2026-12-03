# 피처 컬럼 사전

`None`은 0이 아니다. 0은 측정할 수 있었고 해당 현상이 없었다는 뜻이다.  
`None`은 배포 형식에 적용되지 않거나, 분석 도구·결과가 없어 측정할 수 없었다는 뜻이다.  
학습 전 일괄적인 0 대체를 피하고, 컬럼별 결측 의미를 별도 신호로 다룬다.

아래 47개 컬럼은 현재 정적 피처 출력 스키마를 기준으로 한다.

## 키/라벨

| 컬럼명 | 의미 | 적용 생태계 | 결측(None)의 의미 | 값 범위 |
|---|---|---|---|---|
| `ecosystem` | 패키지 생태계 | 공통 | 없음 | `pypi`, `npm`, `gem` |
| `package_name` | 정규화 전 패키지 이름 | 공통 | 이름 추출 실패 | 문자열 |
| `version` | 패키지 버전 | 공통 | 버전 추출 실패 | 문자열 |
| `sha256` | 아카이브 SHA-256 | 공통 | 해시 계산 실패 | 64자리 16진 문자열 |
| `dist_format` | 배포 아카이브 형식 | 공통 | 형식 판별 실패 | `sdist`, `wheel`, `tgz`, `gem` |
| `label` | 학습 라벨 | 공통 | 라벨 미제공 | 정수(통상 0/1) |
| `archive_name` | 원본 아카이브 파일명; 재시작·추적용 키 | 공통 | 이름 미기록 | 문자열 |
| `group_id` | 동일 패키지/계열을 묶는 교차검증 그룹 | 공통 | 그룹 미할당 | 0 이상의 정수 |

## 정적 피처(설치 훅)

| 컬럼명 | 의미 | 적용 생태계 | 결측(None)의 의미 | 값 범위 |
|---|---|---|---|---|
| `static_setup_present` | PyPI sdist에서는 `setup.py` 존재 여부. wheel은 항상 false이며, npm/gem에는 setup.py 의미가 없다 | 공통 출력, 실질적으로 PyPI sdist | 없음 | boolean |
| `static_setup_has_code` | PyPI sdist의 `setup.py`에 허용된 선언·setup 호출 외 실행문이 있는지 | PyPI sdist | wheel 및 npm/gem처럼 setup.py 분석이 적용되지 않음 | boolean |
| `static_install_hook` | PyPI sdist는 setup.py의 `cmdclass`/명령 오버라이드, gem은 metadata의 `extensions`/`post_install_message`, npm은 `scripts.preinstall`/`install`/`postinstall` 존재 여부 | PyPI sdist, npm, gem | wheel처럼 설치 훅 검사가 적용되지 않음 | boolean |

## 정적 피처(코드 카운터)

언어별 분석기는 서로 다른 API 표면을 센다.

- PyPI/Python: `ast`로 `exec`/`eval`/`compile`, `subprocess`·`os.system`, 네트워크·디코드 API, 동적 import를 센다.
- npm/JavaScript·TypeScript: tree-sitter-javascript로 `eval`/`Function`, `child_process`, `fetch`/HTTP, `Buffer.from` 등과 동적 `require`/`import()`를 센다.
- gem/Ruby: tree-sitter-ruby로 `eval`, `system`/`exec`/백틱, `Net::HTTP`, Base64/Marshal/Zlib, 동적 dispatch·require를 센다.

파서가 제한되거나 사용할 수 없으면 정규식 폴백이 같은 범주의 근사치를 계산한다.

| 컬럼명 | 의미 | 적용 생태계 | 결측(None)의 의미 | 값 범위 |
|---|---|---|---|---|
| `static_exec_eval_count` | 동적 코드 실행 API 호출 수 | 공통(언어별 API 상이) | 없음 | 0 이상의 정수 |
| `static_subprocess_count` | 프로세스·셸 실행 API 호출 수 | 공통(언어별 API 상이) | 없음 | 0 이상의 정수 |
| `static_network_api_count` | 네트워크 API 호출 수 | 공통(언어별 API 상이) | 없음 | 0 이상의 정수 |
| `static_decode_api_count` | Base64·hex·압축/역직렬화 계열 디코드 API 호출 수 | 공통(언어별 API 상이) | 없음 | 0 이상의 정수 |
| `static_dynamic_import_count` | 계산된 이름을 쓰는 동적 import/require/dispatch 수 | 공통(언어별 API 상이) | 없음 | 0 이상의 정수 |
| `static_toplevel_stmt_count` | 선언·통상 메타데이터를 제외한 최상위 실행문 수 | 공통(언어별 기준 상이) | 없음 | 0 이상의 정수 |
| `static_init_has_code` | 가장 얕은 Python `__init__.py`에 최상위 실행 코드가 있는지 | Python 파일이 있는 패키지 | `__init__.py` 없음 또는 분석 불가 | boolean |
| `static_has_binary` | 네이티브 실행 파일/라이브러리 확장자 포함 여부 | 공통 | 없음 | boolean |

## 정적 피처(엔트로피·문자열)

| 컬럼명 | 의미 | 적용 생태계 | 결측(None)의 의미 | 값 범위 |
|---|---|---|---|---|
| `static_entropy_max` | 읽은 파일별 바이트 Shannon 엔트로피의 최댓값 | 공통 | 없음; 읽은 파일이 없으면 0 | 0.0~8.0 |
| `static_entropy_mean` | 읽은 파일별 바이트 Shannon 엔트로피 평균 | 공통 | 없음; 읽은 파일이 없으면 0 | 0.0~8.0 |
| `static_string_entropy_max` | 길이 20 이상 코드 문자열의 최대 문자 엔트로피 | 공통 | 없음; 대상 문자열이 없으면 0 | 0 이상의 실수 |
| `static_longest_string_len` | 코드에서 찾은 문자열 리터럴의 최대 길이 | 공통 | 없음 | 0 이상의 정수 |
| `static_b64_blob_count` | 코드 텍스트의 긴 Base64 형태 문자열 수 | 공통 | 없음 | 0 이상의 정수 |

## 정적 피처(파싱 메타)

| 컬럼명 | 의미 | 적용 생태계 | 결측(None)의 의미 | 값 범위 |
|---|---|---|---|---|
| `static_file_count` | 안전성 검사를 통과한 전체 아카이브 파일 수 | 공통 | 없음 | 0 이상의 정수 |
| `static_code_file_count` | 정적 카운터가 대상으로 삼는 확장자의 코드 파일 수 | 공통 | 없음 | 0 이상의 정수 |
| `static_max_code_file_bytes` | 코드 파일 중 가장 큰 파일의 원본 크기 | 공통 | 코드 파일 없음 | 0 이상의 정수(bytes) |
| `static_max_code_file_ratio` | 가장 큰 코드 파일 크기 / 전체 코드 파일 원본 크기 합 | 공통 | 코드 파일이 없거나 코드 파일 크기 합이 0 | 0.0~1.0 |
| `static_parse_error_nodes` | tree-sitter 구문 트리 안의 `ERROR` 노드 합계 | npm/gem 및 혼합 아카이브의 JS/Ruby | tree-sitter로 파싱한 파일이 하나도 없음; PyPI는 대부분 None | 0 이상의 정수 |
| `static_parse_failed_files` | 어떤 파서나 정규식 폴백으로도 카운터에 반영하지 못한 코드 파일 수 | 공통 | 없음; 코드 파일이 없으면 0 | 0 이상의 정수 |
| `static_parse_error_ratio` | `static_parse_error_nodes / max(static_files_parsed, 1)` | tree-sitter 사용 아카이브 | `static_parse_error_nodes`가 None | 0 이상의 실수 |
| `static_parse_method` | 아카이브 대표 파싱 방법. 혼합 시 ast가 tree-sitter보다 우선 표시됨 | 공통 | 없음 | `ast`, `tree-sitter`, `regex`, `failed`, `not_applicable` |
| `static_oversize_skipped` | 크기 제한·읽기 오류로 읽지 못한 파일 수 | 공통 | 없음 | 0 이상의 정수 |
| `static_oversize_max_bytes` | 읽지 못한 파일 중 확인 가능한 최대 원본 크기 | 공통 | 건너뛴 파일이 없거나 크기 확인 불가 | 0 이상의 정수(bytes) |
| `static_files_parsed` | 인식한 코드 파일 수 | 공통 | 없음 | 0 이상의 정수 |
| `static_files_truncated` | 파일 수 상한 때문에 정밀 파싱 대상이 제한되었는지 | 공통 | 없음 | boolean |
| `static_text_truncated` | 바이트·긴 줄·노드 상한 때문에 텍스트 분석이 일부로 제한되었는지. True이면 파일 일부(앞 2MB)만 보고 계산했으므로 카운터가 과소추정(underestimate)되며, 8MB 초과 파일의 부분 읽기도 포함됨 | 공통 | 없음 | boolean |

`static_text_truncated`, `static_yara_skipped`, `static_oversize_skipped`에 값이 있으면 관련 피처가 파일 전체가 아니라 일부만 보고 계산되었을 수 있다는 경고다. 특히 뒤의 두 컬럼은 0보다 클 때 불완전 분석을 뜻한다.

## YARA/GuardDog

| 컬럼명 | 의미 | 적용 생태계 | 결측(None)의 의미 | 값 범위 |
|---|---|---|---|---|
| `static_yara_available` | YARA 엔진과 규칙 사용 가능 여부 | 공통 | 없음 | boolean |
| `static_yara_skipped` | 크기·시간·매칭 오류로 YARA를 적용하지 못한 파일 수 | 공통 | YARA 자체가 사용 불가 | 0 이상의 정수 |
| `static_yara_hit_count` | 매칭된 YARA 규칙 수 | 공통 | YARA 사용 불가 | 0 이상의 정수 |
| `static_yara_hit_exfil` | 정보 유출 범주 규칙 적중 여부 | 공통 | YARA 사용 불가 | boolean |
| `static_yara_hit_obfusc` | 난독화 범주 규칙 적중 여부 | 공통 | YARA 사용 불가 | boolean |
| `static_yara_hit_wallet` | 지갑 탈취 범주 규칙 적중 여부 | 공통 | YARA 사용 불가 | boolean |
| `static_yara_hit_persistence` | 지속성 범주 규칙 적중 여부 | 공통 | YARA 사용 불가 | boolean |
| `static_yara_hit_recon` | 정찰 범주 규칙 적중 여부 | 공통 | YARA 사용 불가 | boolean |
| `static_guarddog_available` | GuardDog 분석 사용 가능 여부 | 공통 | 없음; 현재 항상 false | boolean |
| `static_guarddog_hit_count` | GuardDog 탐지 수 | 공통 | GuardDog 미구현·사용 불가; 현재 항상 None | 0 이상의 정수 |

## 이름·메타·동적 피처

현재 `out/bkc.parquet`에는 이름(`name_*`), 레지스트리 메타(`meta_*`), 동적 분석(`dyn_*`) 피처가 포함되어 있지 않다. 해당 그룹을 켠 별도 출력에서는 그룹별 컬럼이 추가되며, 메타 조회 실패와 동적 결과 부재의 `None`도 0과 구분해야 한다.

## 학습 시 주의

- 실측 데이터에서 npm의 `static_text_truncated` 비율은 23.7%, `static_yara_skipped` 비율은 13.2%다. 이 행의 일부 정적 피처는 패키지 전체를 반영하지 않을 수 있다.
- `static_max_code_file_ratio == 1.0`이면서 `static_code_file_count == 1`인 조합은 단일 파일에 페이로드를 몰아넣은 구조를 뜻한다. 실제 악성 샘플(Shai-Hulud 계열, flask 타이포스쿼팅)에서 관측됐으며 정상군 base rate와 비교해야 한다.
- `static_parse_method`의 주 방법 비율은 PyPI `ast` 97.5%, npm `tree-sitter` 89.1%, gem `tree-sitter` 68.5%다. 파싱 방법 차이를 생태계·언어 차이와 함께 해석한다.
- 같은 패키지 계열이 train/test에 동시에 들어가지 않도록 `group_id`를 기준으로 `GroupKFold`를 사용한다.
