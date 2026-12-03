"""시험 가동 보고서. 사용: report_trial.py <db> <out_dir> <run_id>"""
import json, os, sqlite3, subprocess, sys
import numpy as np, pandas as pd, yaml

db_path, out, run_id = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(out, exist_ok=True)
db = sqlite3.connect(db_path)
cfg = yaml.safe_load(open("/srv/detect/config/pipeline.yaml", encoding="utf-8"))
th = yaml.safe_load(open(cfg["thresholds_file"], encoding="utf-8"))
run = pd.read_sql("select * from runs where id=?", db, params=(run_id,)).iloc[0]
cur = dict(db.execute("select key, value from cursors where key like ?", (f"run{run_id}_%",)).fetchall())
t0, t_end_collect, t_end = run.started, float(cur.get(f"run{run_id}_collect_end", run.ended)), run.ended
hours = (t_end_collect - t0) / 3600
it = pd.read_sql("select * from items", db)
fl = pd.read_sql("select * from feed_log", db)
in_win = (it.discovered_at >= t0) & (it.discovered_at <= t_end_collect)
it_w = it[in_win].copy()
it.drop(columns=["features"]).to_parquet(os.path.join(out, "trial_items.parquet"), index=False)
# 모든 패키지 점수 (임계값 미만 포함)
it[it.status == "done"][["eco", "name", "version", "filename", "sha256", "size", "published_at", "first_name", "score", "tier",
                          "global_alerts", "features"]].to_parquet(os.path.join(out, "trial_scores_all.parquet"), index=False)

L = [f"# 시험 가동 보고 (run {run_id})", "",
     f"- 수집 {pd.Timestamp(t0, unit='s', tz='Asia/Seoul'):%Y-%m-%d %H:%M:%S} ~ {pd.Timestamp(t_end_collect, unit='s', tz='Asia/Seoul'):%H:%M:%S} KST ({hours * 60:.1f}분), "
     f"처리 마감 {pd.Timestamp(t_end, unit='s', tz='Asia/Seoul'):%H:%M:%S}",
     f"- 설정 sha256 `{run.config_sha256}`, 모델 sha256 `{cfg['model']['sha256'][:12]}…`, 추출기 `{cfg['extractor']['commit'][:7]}`", ""]

# 1) 유입·처리·실패
fw = fl[(fl.ts >= t0) & (fl.ts <= t_end_collect)]
rows = []
for eco in ("npm", "pypi", "gem"):
    s = it_w[it_w.eco == eco]
    k = fw[fw.eco == eco].groupby("kind").n.sum()
    inflow = int(k.get("new_version", 0) + k.get("new_release", 0))
    rows.append({"생태계": eco, "피드 변경(npm changes)": int(k.get("changes", 0)) if eco == "npm" else None,
                 "유입(새 버전/릴리스)": inflow, "처리 대상 파일": len(s), "채점 완료": int((s.status == "done").sum()),
                 "실패": int((s.status == "failed").sum()), "중복(이미 본 sha256)": int((s.status == "duplicate").sum()),
                 "미처리(마감 시 대기)": int(s.status.isin(["queued", "downloaded"]).sum()),
                 "하루 유입 추정": round(inflow / hours * 24), "처음 등록된 이름": int(s.first_name.sum())})
flow = pd.DataFrame(rows)
flow.to_csv(os.path.join(out, "flow.csv"), index=False)
L += ["## 유입·처리", "", flow.to_markdown(index=False), "",
      "하루 유입 추정은 1시간 실측을 24배 한 값이다. 요일·시간대 변동을 반영하지 못한다.", ""]
fr = it_w[it_w.status == "failed"].fail_reason.fillna("").str.replace(r"\d{6,}", "N", regex=True).str.split(":").str[0]
fail = it_w[it_w.status == "failed"].assign(reason=fr).groupby(["eco", "reason"]).size().rename("건수").reset_index()
pe = fw[fw.kind.isin(["packument_error", "release_error", "poll_error", "feed_gap_possible", "unpublished", "release_no_file"])]
L += ["## 실패 사유", "", fail.to_markdown(index=False) if len(fail) else "(없음)", "",
      "피드 단계 사건:", "", pe.groupby(["eco", "kind"]).n.sum().rename("건수").reset_index().to_markdown(index=False) if len(pe) else "(없음)", ""]

# 2) 처리 시간
d = it[(it.status == "done") & in_win]
q = [0.5, 0.9, 0.99, 1.0]
tt = pd.DataFrame({c: d[c].quantile(q).values for c in ["t_queue_wait", "t_download", "t_extract", "t_name_score", "t_total"]},
                  index=["p50", "p90", "p99", "max"]).round(3)
tt.to_csv(os.path.join(out, "timing_quantiles.csv"))
by_eco = d.groupby("eco")[["t_download", "t_extract", "t_total"]].median().round(3)
slow = d.sort_values("t_extract", ascending=False).head(8)[["eco", "name", "version", "size", "t_extract", "t_total", "score"]]
L += ["## 건당 처리 시간 (초)", "", "단계: 대기열 대기 / 내려받기 / 정적 추출(작업자 1개 기준) / 이름 피처·채점 / 발견→채점 완료",
      "", tt.reset_index().rename(columns={"index": "분위"}).to_markdown(index=False), "", "생태계별 중앙값:", "",
      by_eco.reset_index().to_markdown(index=False), "", "추출이 가장 오래 걸린 사례:", "", slow.to_markdown(index=False), ""]

# 3) 전량 처리 가능성
W = cfg["extractor"]["workers"]
cap_rows = []
for eco in ("npm", "pypi", "gem"):
    s = d[d.eco == eco]
    daily = flow.set_index("생태계").loc[eco, "하루 유입 추정"]
    cpu = s.t_extract.mean() if len(s) else np.nan
    cap_rows.append({"생태계": eco, "하루 유입 추정": daily, "평균 추출 시간(s)": round(cpu, 3),
                     "하루 필요 작업자·초": round(daily * cpu), "평균 파일 크기(MB)": round(s["size"].mean() / 1e6, 2) if len(s) else None,
                     "하루 내려받기(GB)": round(daily * s["size"].mean() / 1e9, 1) if len(s) else None})
cap = pd.DataFrame(cap_rows)
need = cap["하루 필요 작업자·초"].sum()
avail = W * 86400
reqs = json.loads(cur.get(f"run{run_id}_http_requests", "{}"))
L += ["## 전량 처리 가능성", "", cap.to_markdown(index=False), "",
      f"- 추출: 하루 필요 {need:,.0f} 작업자·초 / 가용 {avail:,} (작업자 {W}개) → 사용률 {need / avail:.1%}",
      f"- 마감 시 미처리: {int(flow['미처리(마감 시 대기)'].sum())}건",
      f"- 요청 수 (호스트별, 가동 전체): {reqs}", ""]

# 4) 점수 분포와 경보
qs = [0.5, 0.9, 0.95, 0.99, 0.999]
sq = d.groupby("eco").score.quantile(qs).unstack().round(4)
sq.loc["전체"] = d.score.quantile(qs).round(4)
sq.columns = [f"{int(c * 1000) / 10:g}%" for c in sq.columns]
sq.insert(0, "n", d.groupby("eco").size().reindex(sq.index).fillna(len(d)).astype(int))
sq.to_csv(os.path.join(out, "score_quantiles.csv"))
ga = pd.DataFrame([json.loads(x) for x in d.global_alerts], index=d.index)
gtab = ga.groupby(d.eco).sum().astype(int)
gtab.loc["전체"] = ga.sum().astype(int)
gtab.columns = [f"전체 임계값 {c} ({th['global'][c]:.4f})" for c in gtab.columns]
tier = pd.crosstab(d.eco, d.tier.fillna(0).astype(int)).reindex(columns=[1, 2], fill_value=0)
tier.columns = ["1순위(검토)", "2순위(기록)"]
tier["1순위 임계값"] = [th["ecosystem"]["tier1_review"][e] for e in tier.index]
tier["2순위 임계값"] = [th["ecosystem"]["tier2_record"][e] for e in tier.index]
tier["하루 1순위 추정"] = (tier["1순위(검토)"] / hours * 24).round(1)
L += ["## 점수 분포 (채점 완료 전부)", "", sq.reset_index().rename(columns={"eco": "생태계"}).to_markdown(index=False), "",
      "## 전체 임계값 4개별 경보 건수", "", gtab.reset_index().rename(columns={"eco": "생태계"}).to_markdown(index=False), "",
      "## 생태계별 1·2순위", "", tier.reset_index().rename(columns={"eco": "생태계"}).to_markdown(index=False), ""]
top = d.sort_values("score", ascending=False).head(15)[["eco", "name", "version", "score", "tier", "first_name"]]
L += ["점수 상위 15건 (판정 아님, 사람 검토 전):", "", top.to_markdown(index=False), ""]
du = subprocess.run(["du", "-sh", cfg["paths"]["downloads"]], capture_output=True, text=True).stdout.split()[0]
L += [f"- 내려받은 원본 디스크 사용량: {du}", ""]
open(os.path.join(out, "TRIAL_REPORT.md"), "w", encoding="utf-8").write("\n".join(L))
print("\n".join(L))
