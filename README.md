<div align="center">

# 🛡️ AI-Based Malicious Package Detection<br>for Open-Source Supply Chain Defense

**A two-stage static/dynamic detection pipeline for npm · PyPI · RubyGems packages**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2.10-FFCC00)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C?logo=pytorch&logoColor=white)
![Ecosystems](https://img.shields.io/badge/ecosystems-npm%20%7C%20PyPI%20%7C%20RubyGems-7B1E26)

Kwangwoon University, 2026 Fall Capstone Design · Team **정상보안합니다**

**English** · [한국어](README.ko.md)

</div>

---

## 📌 At a Glance

Package registries receive roughly 110,000 new packages every day.
We built a detector that screens out the malicious ones **before installation**, and ran it live against real registry feeds.

| | |
|---|---|
| 📦 **Data** | 146,235 packages (69,752 benign / 76,483 malicious) across 3 ecosystems |
| 🧩 **Features** | 86 total (30 static · 49 dynamic · 7 name-based) |
| 🎯 **Detection rate** | **98.2%** at 5% FPR, **92.5%** at 0.1% FPR (blended model) |
| 📈 **ROC-AUC** | 0.9937 on a 28,994-package held-out test set |
| ⚙️ **Live operation** | 784,426 packages collected and scored over 7 days, zero collection gaps |
| 🚨 **Disclosure** | 9 suspected malicious packages reported to the registries |

---

## 🏗️ System Architecture

The pipeline splits into two stages with very different costs.
Stage 1 scores **every** package without executing any code; Stage 2 detonates only the candidates Stage 1 flags, inside an isolated sandbox.

```mermaid
flowchart LR
    A["📥 Registry feeds<br/>npm · PyPI · RubyGems<br/>~110k/day"] --> B

    subgraph S1["Stage 1 · every package · no code execution"]
        direction LR
        B["Collection<br/>(analyzed in memory only)"] --> C["Static + name features<br/>37"] --> D["CatBoost<br/>first-pass verdict"]
    end

    D -->|"alerts<br/>~8,400/day"| E

    subgraph S2["Stage 2 · queued packages only · isolated execution"]
        direction LR
        E["Behavioral criteria · queue<br/>~900/day"] --> F["Sandbox execution<br/>OSSF Package Analysis"]
        F --> G["49 dynamic features"]
        F --> H["Install-hook-first tokens"]
        G --> I["CatBoost + 1D-CNN<br/>blended verdict"]
        H --> I
    end

    I --> J["👀 Human review → disclosure"]
```

---

## 📊 Key Results

### Detection performance (test set)

Models and decision thresholds were frozen **before** the test set was opened.

| Model | FPR 5% | FPR 1% | FPR 0.2% | FPR 0.1% |
|---|:---:|:---:|:---:|:---:|
| Static + name features (37) | 96.6% | 91.7% | 84.5% | 80.2% |
| All features (86) | 98.2% | 95.7% | 88.7% | 85.7% |
| **All features + token CNN blend** | **99.2%** | **97.4%** | **94.0%** | **92.5%** |

> 💡 At 110,000 packages per day, a 5% false positive rate means 5,500 false alarms daily; 0.1% means 110.
> We treated detection rate at **0.1% FPR** — the range a human team can actually review — as the figure that matters.

### Seven days against live registry feeds (2026-11-25 → 12-01)

| Stage | Count |
|---|---:|
| Collected | 784,426 |
| Stage 1 scored | 769,798 |
| Stage 1 alerts | 59,014 |
| Sandbox executions completed | 6,108 |
| Over Stage 2 threshold (sent to human review) | 4,622 |

Running it live surfaced differences from the offline evaluation:

- A Stage 1 threshold calibrated to 0.2% FPR alerted on **8.3%** of real npm arrivals. The benign training sample was skewed toward popular packages.
- Re-running the same package reproduced all 49 dynamic features identically only about **18%** of the time — though the final verdict was nearly always unchanged.
- Scaling sandbox workers from 1 to 4 increased throughput **3.77×**.

---

## 📁 Repository Layout

```
.
├── extractor/             Feature extractor (static · dynamic · name features, with tests)
├── pipeline/
│   ├── stage1/            Collection · feature extraction · Stage 1 scoring
│   ├── ops/               Stage 2 queue · sandbox runner · isolation rules
│   ├── stage2/            Dynamic features · token CNN · blended verdict
│   ├── measurement/       Operational aggregation · reproducibility checks · GuardDog comparison
│   └── docs/              Stage 2 design documents
├── docs/
│   ├── preregistration/   Evaluation plan frozen before testing, and the test-set access log
│   ├── reports/           Validity experiment reports
│   └── DATA_SPLIT.md      How the data was split
├── scripts/
│   ├── training/          Model training · ensembling · hyperparameter search
│   ├── evaluation/        Test-set evaluation · threshold freezing · table computation
│   ├── validity/          Content duplication · size control · blend effect checks
│   ├── name_features/     Name similarity features
│   ├── jobs/              Cluster job submission scripts
│   └── tools/             Helper scripts
└── results/               Per-experiment aggregated results (csv, json)
```

Each directory is documented in [`pipeline/README.md`](pipeline/README.md), [`extractor/README.md`](extractor/README.md), [`scripts/README.md`](scripts/README.md), and [`results/README.md`](results/README.md).

`scripts/` and `results/` hold the offline experiments that built and evaluated the models; `pipeline/` and `extractor/` hold the code that ran against live registry feeds.

---

## 👥 Team

| Name | Role |
|---|---|
| Taeho Oh (lead) | PM · security analysis · real-time pipeline |
| Hansol Ryu | ML modeling |
| Siyeon Oh | Data collection |
| Yumin Choi | Static analysis · documentation |

Advisor: Prof. Jihyeon Ryu (School of Computer and Information Engineering, Kwangwoon University)

---

## 📚 References

- DataDog, [Malicious Software Packages Dataset](https://github.com/DataDog/malicious-software-packages-dataset)
- [pypi_malregistry](https://github.com/lxyeternal/pypi_malregistry)
- [Backstabber's Knife Collection](https://dasfreak.github.io/Backstabbers-Knife-Collection/)
- OpenSSF, [Package Analysis](https://github.com/ossf/package-analysis)
