# Package Feature Extractor

Python 3.12에서 PyPI, RubyGem, npm 아카이브를 설치하거나 실행하지 않고 분석합니다.

## Install

```powershell
pip install pandas pyarrow tqdm rapidfuzz
```

## Run

```powershell
python -m src.extract --benign data/benign --malicious data/malicious --out features.parquet
python -m src.extract --benign data/pypi --ecosystem pypi --groups name,static --no-meta-fetch
python -m src.extract --malicious data/npm --ecosystem npm --dynamic-dir analysis --resume --workers 4
```

`name`은 인기 패키지명과의 유사도를, `meta`는 레지스트리 메타데이터를 수집합니다.
`static`은 아카이브 내부 코드와 설치 훅을 검사하고, `dynamic`은 기존 OSSF Package Analysis JSON을 읽습니다.
그룹은 `--groups name,meta,static,dynamic`으로 선택합니다.

## OSSF 동적 분석 배치

OSSF Package Analysis 저장소의 `scripts/run_analysis.sh`를 준비한 뒤 아카이브 디렉터리를 배치 분석할 수 있습니다.

```powershell
python scripts/run_dynamic_batch.py --archives data/packages --out analysis --analysis-script scripts/run_analysis.sh --results-dir results --workers 4 --timeout 300 --resume
```

지원 확장자는 `.whl`, `.tar.gz`, `.gem`, `.tgz`입니다. `--limit N`으로 처리 개수를 제한할 수 있고, 실패 내역은 기본적으로 `dynamic_failures.csv`에 기록됩니다(`--failures PATH`로 변경).

## 문서

- [docs/HANDOFF.md](docs/HANDOFF.md) — 실제 패키지로 돌리는 방법, 출력 읽는 법, 함정
- [docs/SAFETY.md](docs/SAFETY.md) — 악성 패키지를 다룰 때의 안전성 (동적 분석 전에 반드시 읽을 것)
