# 피처 추출기 인수인계 가이드

공급망 공격 탐지 연구용 피처 추출기다. PyPI(.tar.gz/.whl), RubyGems(.gem), npm(.tgz)
아카이브를 받아 ML 학습용 피처 테이블(parquet)을 만든다. 정상 ~17,000 + 악성 ~20,000 규모를 전제로 짰다.

---

## 1. 환경 준비

```powershell
pip install -r requirements.txt          # rapidfuzz, pytest
pip install pandas pyarrow tqdm          # CLI 출력용
pip install yara-python                  # 선택. 없으면 static_yara_hit_count가 None
python -m pytest tests -q                # 20개 통과해야 정상
```

Python 3.12 기준. Windows/Linux 양쪽에서 돈다 (동적 분석 단계만 Linux 전용, 4절 참고).

## 2. 정적 피처 추출 — 실제 패키지로 돌리는 법

아카이브를 라벨별 디렉토리로 나눠 놓는 것이 전부다. 디렉토리 구분이 곧 `label` 컬럼이다.

```
data/
  benign/     ← label=0. 하위 디렉토리 있어도 재귀로 다 찾는다
  malicious/  ← label=1
```

**먼저 100개로 리허설한다.** 전체 37,000개를 처음부터 돌리지 말 것.

```powershell
python -m src.extract `
  --benign data/benign --malicious data/malicious `
  --groups static --no-meta-fetch `
  --workers 8 --limit 100 `
  --out out/smoke.parquet --failures out/smoke_failures.csv
```

결과를 확인한다. `failures.csv`가 이상하게 크면(>5%) 아카이브 수집 쪽 문제다.

```python
import pandas as pd
d = pd.read_parquet("out/smoke.parquet")
print(d.groupby(["label", "dist_format"]).size())
print(d.isna().mean().sort_values(ascending=False).head(15))  # None 비율
```

**본 실행.** `--resume`을 항상 켜 둔다. 중단되면 같은 명령을 그대로 다시 치면 이어서 돈다.

```powershell
python -m src.extract `
  --benign data/benign --malicious data/malicious `
  --groups name,static `
  --popular-names data/popular_pypi.txt `
  --no-meta-fetch `
  --workers 12 --resume `
  --out out/features.parquet --failures out/failures.csv
```

500개마다 `out/features.parquet.parts/part-XXXX.parquet`로 증분 저장된다. Ctrl+C로 끊어도
저장된 shard는 남는다. 마지막에 shard를 합쳐 `--out` 하나로 쓰고, shard 디렉토리는 재개용으로 남겨둔다.

`--popular-names`는 인기 패키지명 한 줄에 하나씩 넣은 텍스트 파일이다
(PyPI top 5k 등). 없으면 `name_*` 컬럼이 전부 None이 된다.

### 실제 사례: bkc 악성 컬렉션 41,018개

`D:\professorkc\samples` (Backstabber's Knife Collection) 전량을 한 번에 돌린 명령이다.
`<생태계>/<이름>/<버전>/<아카이브>` 구조이고 전부 악성이라 `--malicious` 로 준다.

```powershell
python -m src.extract `
  --malicious D:/professor/bkc/samples/pypi `
  --malicious D:/professor/bkc/samples/gem `
  --malicious D:/professor/bkc/samples/npm `
  --ecosystem auto --groups static --no-meta-fetch `
  --workers 10 --resume `
  --out out/bkc.parquet --failures out/bkc_failures.csv
```

- **생태계 디렉토리를 따로 지정한다.** 루트(`samples`)를 그냥 주면 cargo/composer/maven/
  vscode-extension 까지 긁어오는데, `.crate`/`.jar`/`.vsix` 는 지원하지 않고
  composer 의 `.zip` 은 wheel 로 오인된다.
- 41,018개 = pypi 9,020 (sdist 6,067 + wheel 2,953) + gem 3,546 + npm 28,452.
  패키지 폴더는 19,812개인데 버전별·포맷별로 파일이 나뉘어 행 수가 더 많다.
- 12 코어 / `--workers 10` 에서 약 12분, 실패 0건, parquet 4.7MB.

실측 분포 (라벨이 전부 1이라 생태계별 base rate 로 읽으면 된다):

| 생태계 | 건수 | 설치훅 | exec/eval | subprocess | network | decode | b64 blob | 바이너리 | 엔트로피max |
|---|---|---|---|---|---|---|---|---|---|
| gem | 3,546 | 22.7% | 0% | 0% | 0% | 0% | 6.5% | 0.3% | 2.76 |
| npm | 28,452 | 60.2% | 0.2% | 0.8% | 0.7% | 0.3% | 37.6% | 0.8% | 5.54 |
| pypi | 9,020 | 20.9% | 14.9% | 45.2% | 46.5% | 15.7% | 36.6% | 4.0% | 5.42 |

생태계마다 주력 수법이 다르다. npm 은 `postinstall` 훅(60%), pypi 는 setup.py 안의
`subprocess`/네트워크 호출(45%)이다. **gem 의 코드 카운터가 전부 0인 것은 버그가 아니라
`.rb` 를 ast 로 파싱하지 않기 때문이다** — gem 은 `extensions`/`post_install_message` 와
엔트로피로만 판별하고 있으므로, Ruby 정적 카운터가 필요하면 그때 추가해야 한다.

## 3. 레지스트리 메타데이터 (`--groups meta`)

PyPI/RubyGems/npm API를 때리는 단계다. 네트워크가 필요하고 느리다.

```powershell
python -m src.extract --benign data/benign --malicious data/malicious `
  --groups meta --meta-cache out/meta_cache.sqlite `
  --workers 4 --resume --out out/meta.parquet
```

- 응답은 sqlite에 캐시된다. **재실행 시 재요청하지 않는다.** 캐시 파일을 지우지 말 것.
- 삭제된 패키지의 404는 정상이다. 0이 아니라 전 컬럼 None + `meta_is_missing=True`로 기록된다.
- rate limit 때문에 `--workers`를 4 이하로 두는 게 안전하다. 레지스트리에서 차단당하면
  캐시만 남기고 며칠 쉬어야 한다.
- `meta_downloads_total`은 항상 None이다. PyPI JSON API에 다운로드 수가 없다.
  필요하면 BigQuery 공개 데이터셋이나 pypistats를 따로 붙여야 한다.

## 4. 동적 분석 (OSSF Package Analysis)

**이 단계만 악성 코드를 실제로 실행한다. Linux + Docker 전용이고, 격리된 전용 머신에서만 돌린다.**
자세한 위험과 원칙은 [SAFETY.md](SAFETY.md)를 먼저 읽을 것.

```bash
# OSSF 리포에서 run_analysis.sh를 가져온다 (이 리포에는 없다)
git clone https://github.com/ossf/package-analysis /opt/package-analysis

python scripts/run_dynamic_batch.py \
  --archives data/malicious \
  --out out/dynamic \
  --analysis-script /opt/package-analysis/scripts/run_analysis.sh \
  --results-dir /opt/package-analysis/results \
  --timeout 300 --workers 2 --resume \
  --failures out/dynamic_failures.csv
```

- `--workers`는 동시 컨테이너 수다. 2~4 이상 올리면 호스트가 죽는다.
- 결과는 `{ecosystem}__{name}__{version}__{sha256[:12]}.json` 이름으로 `--out`에 저장된다.
  **이 파일명 규칙이 피처 추출기와의 계약이다. 바꾸면 조인이 깨진다.**
- 실패 사유는 `timeout` / `crash` / `parse_error` 셋 중 하나로 CSV에 남는다.
  타임아웃은 정상적으로 흔하다 (네트워크를 기다리는 악성 코드).

그 다음 동적 피처를 붙인다. 별도 join 스크립트는 없다 — 추출기가
`(ecosystem, name, version, sha256)`으로 결과 파일을 직접 찾아 붙인다.

```powershell
python -m src.extract --benign data/benign --malicious data/malicious `
  --groups static,dynamic --dynamic-results out/dynamic `
  --no-meta-fetch --workers 8 --resume --out out/full.parquet
```

동적 결과가 없는 행은 `dyn_is_missing=True`로 남는다. **0으로 채우지 않는다.**

### 동적 피처의 노이즈 필터 — 왜 이렇게 걸러내는지

실제 OSSF 결과(`tests/fixtures/8.6.json`)로 검증했더니, 곧이곧대로 세면 정상 설치에서도
항상 켜지는 피처가 나온다. 그래서 다음을 제외한다. 값을 해석할 때 알고 있어야 한다.

| 피처 | 제외 대상 | 이유 |
|---|---|---|
| `nonstd_port` | 포트 53, 0 | 53은 정상 DNS, 0은 OSSF 아티팩트. 안 빼면 거의 모든 패키지가 True |
| `write_outside_count` | `/dev/`, `pipe:`, `host:`, `socket:`, `anon_inode:`, `/proc/`, `/sys/` | OSSF가 Files로 보고하는 의사 FD. 안 빼면 정상 패키지도 39건씩 나온다 |
| `sensitive_access` | `/etc/passwd`(→ 별도 컬럼 `etc_passwd_access`), `pip.conf`, `/root/.netrc` | 정상 설치에서 pip이 항상 읽는다. `cookies`류는 basename 완전일치만 (`cookies.py` 오탐 제거) |

**`shell_exec`는 아직 걸러내지 않았다.** 정상 sdist도 빌드 과정에서 `sh`를 쓰기 때문에
base rate가 높을 수 있다 (검증한 정상 샘플도 True). 라벨별 분포를 먼저 확인하고,
판별력이 없으면 `Command[0]` 대신 셸에 넘긴 인자 내용을 보는 쪽으로 바꿀 것.

## 5. 출력 읽는 법 — 반드시 알아야 할 3가지

### None과 0은 다르다

| 컬럼 | None의 의미 |
|---|---|
| `static_setup_has_code`, `static_install_hook` | wheel/gem/npm이라 **setup.py를 확인할 수 없음** ("훅이 없음"이 아니다) |
| `static_init_has_code` | `__init__.py` 자체가 없음 |
| `meta_*` (+ `meta_is_missing=True`) | 레지스트리에서 삭제됨 / 조회 실패 |
| `dyn_*` (+ `dyn_is_missing=True`) | 동적 분석을 돌리지 않았음 |
| `static_yara_hit_count`, `static_guarddog_hit_count` | 도구 미설치 (yara) / 미구현 (guarddog) |

**학습 전에 None을 0으로 일괄 imputation 하면 안 된다.** 결측 자체가 신호다
(예: wheel로만 배포된 악성 패키지는 setup.py 훅이 아니라 import 시점 실행을 쓴다).
`_is_missing` 플래그를 피처로 쓰고, 나머지는 결측을 다루는 모델(LightGBM 등)에 그냥 넣는 편이 낫다.

### dtype은 전부 nullable이다

`Int64` / `Float64` / `boolean` (대문자, pandas nullable). `int64`/`bool`이 아니다.
sklearn에 바로 넣으면 터진다. `.astype("float64")` 로 변환하거나 LightGBM을 쓴다.

### 키 컬럼과 부가 컬럼

키는 `(ecosystem, package_name, version, sha256)`. `archive_name`은 `--resume` 판정용으로
들어가는 컬럼이라 학습 시에는 키 컬럼과 함께 drop한다.

### 학습 시 train/test 분할

`group_id`는 정규화한 `(ecosystem, package_name)`별 연속 정수이며, 버전·배포 포맷이 달라도 같은 패키지를 한 fold에 묶어 누수를 막는다.
```python
from sklearn.model_selection import GroupKFold
for train_idx, test_idx in GroupKFold(5).split(X, y, groups=df["group_id"]):
    ...
```
`1-as-identity_function`/`1-as_identity_function` 같은 하이픈·언더스코어 변종은 같은 그룹이지만, `requests`/`reqeusts` 같은 그 외 타이포스쿼팅 변종은 서로 다른 그룹이다.

## 6. 피처 그룹 (ablation)

`--groups`로 켜고 끈다. 꺼진 그룹의 컬럼은 **아예 생성되지 않는다** (None으로 채우는 게 아니다).

| 그룹 | 내용 | 비용 |
|---|---|---|
| `name` | 인기 패키지명과의 타이포스쿼팅 유사도 7개 | 빠름, `--popular-names` 필요 |
| `meta` | 레지스트리 메타데이터 8개 | 느림, 네트워크 |
| `static` | ast 파싱 + 엔트로피 + 룰 20여개 | 보통, CPU 바운드 |
| `dynamic` | OSSF 샌드박스 결과 49개 (install/import/execute × 16 + `dyn_is_missing`) | 사전 분석 필요 |

## 7. 구조

```
src/
  extract.py              CLI 배치 러너 (multiprocessing, parquet shard, resume)
  archive.py              아카이브를 메모리로만 읽는 추상화 (.tar.gz/.gem/.tgz/.whl)
  features/
    base.py               extract_features() ← 단일 진입점
    name_features.py      rapidfuzz 기반 이름 유사도
    meta_features.py      MetaClient (sqlite 캐시) + 메타 피처
    static_features.py    ast 파싱, 엔트로피, 설치 훅, yara
    dynamic_features.py   OSSF JSON 파서 (실행하지 않는다, 파싱만)
scripts/
  run_dynamic_batch.py    OSSF 샌드박스 배치 실행 (Linux+Docker 전용)
rules/suspicious.yar      yara 룰
tests/                    20개. 아카이브를 코드로 생성하므로 픽스처 바이너리가 없다
```

새 피처를 추가할 때는 해당 `*_features.py`에 컬럼을 추가하고 `base.py`가 그룹으로 묶는다.
`extract.py`는 컬럼을 모른다 — 행마다 컬럼이 달라도 union해서 쓴다.

## 8. 자주 밟는 함정

- **아카이브를 절대 풀거나 실행하지 말 것.** `archive.py`가 메모리로만 읽는다. 여기에 디스크
  추출을 추가하면 path traversal 방어가 무의미해진다. 자세한 건 [SAFETY.md](SAFETY.md).
- **개별 실패는 예외를 던지지 않는다.** `extract_features()`는 실패해도 `error` 키가 든 dict를
  돌려준다. 이걸 예외로 바꾸면 37,000개 배치가 한 패키지 때문에 죽는다.
- `--resume` 판정은 `(ecosystem, 아카이브 파일명)` 기준이다. sha256으로 하면 파일을 두 번 해싱한다.
- Windows에서 `--workers`를 늘릴 때 spawn 오버헤드가 크다. 워커별 sqlite 커넥션은
  `initializer=`로 만든다 (커넥션은 pickle이 안 된다).
- 타이포스쿼팅 거리는 평범한 Levenshtein이다. `reqeusts`처럼 **전치 오타가 거리 2로 잡힌다.**
  Damerau-Levenshtein이 더 맞을 수 있는데, 실험 결과를 보고 바꿀 것.
