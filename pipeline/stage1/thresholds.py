"""임계값 로더. thresholds.yaml 의 생태계별 값이 변경 이력(threshold_changelog.csv)의 마지막 new_value 와
같지 않으면 시작을 거부한다 — 이력 없이 임계값을 바꿀 수 없게 하기 위함."""
import csv, yaml

TIERS = ("tier1_review", "tier2_record")


def load_thresholds(cfg_path, changelog_path):
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    eco = cfg["ecosystem"]
    last = {}
    for row in csv.DictReader(open(changelog_path, encoding="utf-8")):
        last[(row["ecosystem"], row["tier"])] = float(row["new_value"])
    for tier in TIERS:
        for name, value in eco[tier].items():
            if last.get((name, tier)) != float(value):
                raise SystemExit(f"threshold {name}/{tier}={value} has no matching changelog entry (last={last.get((name, tier))})")
        assert all(eco["tier2_record"][n] <= eco["tier1_review"][n] for n in eco["tier1_review"]), "tier2 must be <= tier1"
    return cfg


def tier_of(cfg, ecosystem, score):
    e = cfg["ecosystem"]
    if score >= e["tier1_review"][ecosystem]:
        return 1
    if score >= e["tier2_record"][ecosystem]:
        return 2
    return None
