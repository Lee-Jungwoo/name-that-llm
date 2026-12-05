"""v15-H3k: expq 큐 표(out/orchestration/cpu_queue.md)의 kaggle_kernel 줄로 Kaggle GPU 사용 시간을 주별로 어림합니다 (S1 요청, 쿼터 소진 가능성 가늠).

- 한 줄의 시간 = 접수 시각 → 끝 시각(큐가 끝을 알아챈 시각). Kaggle 대기·큐의 5분 간격 확인이 들어가므로 **위쪽 어림**입니다.
- Kaggle GPU 쿼터의 주는 토요일 00:00 UTC(= 토요일 09:00 KST)에 바뀐다고 알려져 있습니다(Kaggle 안내 기준, 이 스크립트가 확인한 값은 아님).
- 웹에서 연 대화형 세션과 큐 밖에서 돌린 커널은 이 표에 없습니다.
사용: .venv/bin/python -I analysis_v15/H3k_kernel/kaggle_gpu_usage.py
"""
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
rows = []
for line in (ROOT / "out/orchestration/cpu_queue.md").read_text(encoding="utf-8").splitlines():
    c = [x.strip() for x in line.split("|")]
    if len(c) > 9 and c[3] == "kaggle_kernel":
        t0 = datetime.strptime(c[1], "%Y-%m-%d %H:%M:%S")
        t1 = datetime.strptime(c[8], "%Y-%m-%d %H:%M:%S") if c[8][:2] == "20" else None
        rows.append((t0, t1, c[5], c[6], c[2][:46], c[9][:40]))


def week_start(t):  # 토요일 09:00 KST
    d = t - timedelta(hours=9)
    d = d - timedelta(days=(d.weekday() - 5) % 7)
    return datetime(d.year, d.month, d.day) + timedelta(hours=9)


weeks = {}
print("| 접수 (KST) | 끝 (KST) | 시간(위쪽 어림) | 상태 | 커널 | 일 |\n|---|---|:-:|---|---|---|")
for t0, t1, st, kern, title, why in rows:
    h = (t1 - t0).total_seconds() / 3600 if t1 else float("nan")
    note = " (시작 전 대기, GPU 미사용)" if "h3k-probe" in kern and st == "failed" else (f" ({why})" if st == "failed" else "")
    used = 0.0 if "h3k-probe" in kern and st == "failed" else h
    weeks.setdefault(week_start(t0), []).append(used)
    te = f"{t1:%m-%d %H:%M}" if t1 else "—"
    print(f"| {t0:%m-%d %H:%M} | {te} | {h:.2f} | {st}{note} | {kern} | {title} |")
print("\n| 주 (토 09:00 KST 시작) | 커널 실행 수 | 시간 합(위쪽 어림) |\n|---|:-:|:-:|")
for w, v in sorted(weeks.items()):
    print(f"| {w:%Y-%m-%d} | {len(v)} | {sum(x for x in v if x == x):.1f}시간 |")
