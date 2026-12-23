<div align="center">

# 🛡️ 오픈소스 공급망 공격 대응을 위한<br>AI 기반 악성 패키지 탐지

**npm · PyPI · RubyGems 패키지를 대상으로 한 2단계 정적·동적 탐지 파이프라인**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2.10-FFCC00)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C?logo=pytorch&logoColor=white)
![Ecosystems](https://img.shields.io/badge/ecosystems-npm%20%7C%20PyPI%20%7C%20RubyGems-7B1E26)

광운대학교 2026학년도 2학기 참빛설계학기 · 팀 **정상보안합니다**

[English](README.md) · **한국어**

</div>

---

## 📌 한눈에 보기

패키지 저장소에는 하루 약 11만 건의 새 패키지가 올라옵니다.
저희는 그중 악성 패키지를 **설치 전에** 걸러내는 탐지 모델을 만들고, 실제 저장소 유입에 연결해 운영했습니다.

| | |
|---|---|
| 📦 **데이터** | 패키지 146,235건 (정상 69,752 / 악성 76,483), 3개 생태계 |
| 🧩 **특징** | 86개 (정적 30 · 동적 49 · 이름 7) |
| 🎯 **탐지율** | 오탐률 5%에서 **98.2%**, 오탐률 0.1%에서 **92.5%** (결합 모델) |
| 📈 **ROC-AUC** | 0.9937 (학습에 쓰지 않은 시험 세트 28,994건) |
| ⚙️ **실시간 운영** | 7일간 784,426건 수집·채점, 수집 공백 0건 |
| 🚨 **제보** | 탐지한 악성 의심 패키지 9건을 저장소에 제보했습니다 |

---

## 🏗️ 시스템 구조

비용이 다른 두 단계로 나눴습니다.
1단계는 모든 패키지를 **코드 실행 없이** 채점하고, 2단계는 1단계가 고른 후보만 격리된 샌드박스에서 실행합니다.

```mermaid
flowchart LR
    A["📥 저장소 피드<br/>npm · PyPI · RubyGems<br/>하루 약 11만 건"] --> B

    subgraph S1["1단계 · 모든 패키지 · 코드 실행 없음"]
        direction LR
        B["수집<br/>(메모리에서만 분석)"] --> C["정적·이름 특징<br/>37개"] --> D["CatBoost<br/>1차 판정"]
    end

    D -->|"경보<br/>하루 약 8,400건"| E

    subgraph S2["2단계 · 대기열에 든 패키지만 · 격리 실행"]
        direction LR
        E["행동 조건 · 대기열<br/>하루 약 900건"] --> F["샌드박스 실행<br/>OSSF Package Analysis"]
        F --> G["동적 특징 49개"]
        F --> H["설치 훅 우선 토큰"]
        G --> I["CatBoost + 1D-CNN<br/>결합 판정"]
        H --> I
    end

    I --> J["👀 사람 검토 → 제보"]
```

---

## 📊 주요 결과

### 탐지 성능 (시험 세트)

모델과 판정 기준은 시험 세트를 열기 **전에** 고정했습니다.

| 모델 | 오탐률 5% | 오탐률 1% | 오탐률 0.2% | 오탐률 0.1% |
|---|:---:|:---:|:---:|:---:|
| 정적 + 이름 특징 (37개) | 96.6% | 91.7% | 84.5% | 80.2% |
| 전체 특징 (86개) | 98.2% | 95.7% | 88.7% | 85.7% |
| **전체 특징 + 토큰 CNN 결합** | **99.2%** | **97.4%** | **94.0%** | **92.5%** |

> 💡 하루 11만 건이 들어올 때 오탐률 5%는 매일 오경보 5,500건, 0.1%는 110건입니다.
> 사람이 검토할 수 있는 수준인 **오탐률 0.1%** 구간의 탐지율을 중요하게 봤습니다.

### 실제 저장소 유입에서 7일 운영 (2026-11-25 ~ 12-01)

| 단계 | 건수 |
|---|---:|
| 수집 | 784,426 |
| 1단계 채점 | 769,798 |
| 1단계 경보 | 59,014 |
| 샌드박스 실행 완료 | 6,108 |
| 2단계 기준 초과 (사람 검토 대상) | 4,622 |

운영하면서 오프라인 평가와 다른 점도 확인했습니다.

- 오탐률 0.2%에 맞춘 1단계 기준이 실제 npm 유입에서는 **8.3%** 를 경보했습니다. 정상 학습 표본이 인기 패키지에 치우쳐 있었기 때문입니다.
- 같은 패키지를 다시 실행했을 때 동적 특징 49개가 모두 같게 나온 경우는 **약 18%** 였습니다. 다만 최종 판정은 거의 그대로였습니다.
- 샌드박스 작업자를 1개에서 4개로 늘리자 처리량이 **3.77배** 가 됐습니다.

---

## 📁 저장소 구성

```
.
├── extractor/             특징 추출기 (정적 · 동적 · 이름 특징, 테스트 포함)
├── pipeline/
│   ├── stage1/            수집 · 특징 추출 · 1단계 채점
│   ├── ops/               2단계 대기열 · 샌드박스 실행기 · 격리 규칙
│   ├── stage2/            동적 특징 · 토큰 CNN · 결합 판정
│   ├── measurement/       운영 집계 · 재현성 검증 · GuardDog 비교
│   └── docs/              2단계 설계 문서
├── docs/
│   ├── preregistration/   시험 전에 고정한 평가 계획과 시험 세트 열람 기록
│   ├── reports/           검증 실험 보고서
│   └── DATA_SPLIT.md      데이터 분할 방식 설명
├── scripts/
│   ├── training/          모델 학습 · 앙상블 · 하이퍼파라미터 탐색
│   ├── evaluation/        시험 세트 평가 · 기준 고정 · 표 계산
│   ├── validity/          내용 중복 · 크기 통제 · 결합 효과 검증
│   ├── name_features/     이름 유사도 특징 계산
│   ├── jobs/              클러스터 작업 제출 스크립트
│   └── tools/             보조 스크립트
└── results/               실험별 집계 결과 (csv, json)
```

각 폴더의 자세한 내용은 [`pipeline/README.md`](pipeline/README.md), [`extractor/README.md`](extractor/README.md), [`scripts/README.md`](scripts/README.md), [`results/README.md`](results/README.md)에 정리했습니다.

`scripts/`와 `results/`는 모델을 만들고 평가한 오프라인 실험이고, `pipeline/`과 `extractor/`는 실제 저장소 유입에 연결해 돌린 코드입니다.

---

## 👥 팀

| 이름 | 역할 |
|---|---|
| 오태호 (팀장) | PM · 보안 분석 · 실시간 파이프라인 |
| 류한솔 | ML 모델링 |
| 오시연 | 데이터 수집 |
| 최유민 | 정적 분석 · 문서화 |

지도교수: 유지현 교수님 (광운대학교 컴퓨터정보공학부)

---

## 📚 참고한 자료

- DataDog, [Malicious Software Packages Dataset](https://github.com/DataDog/malicious-software-packages-dataset)
- [pypi_malregistry](https://github.com/lxyeternal/pypi_malregistry)
- [Backstabber's Knife Collection](https://dasfreak.github.io/Backstabbers-Knife-Collection/)
- OpenSSF, [Package Analysis](https://github.com/ossf/package-analysis)
