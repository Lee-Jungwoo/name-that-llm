"""v22-H2: Avkir '시간이 사는 것' 천장 표 + fold 어댑터 시간 장부 (서버 CPU, 표준 라이브러리만).
  python3 -I analysis_v22/H2_newaxis/ledger_h2.py > analysis_v22/H2_newaxis/logs/ledger_h2.log
입력(커밋된 로그): v21-H11 K2 kernel log(어댑터별 시각 · train featurize 초), v21-H54 tab log 6장(q38r 덮개),
v21-H41 check_duels.log(결투 차 구간), 상수는 출처 줄과 함께 적음."""
import json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
N_TEST, N_TRAIN = 4053, 2699
LB_RATIO = 1 / 3  # design 1장: 대리 x 1/3 (H34 경험값 위쪽)

# 1. fold 어댑터 시간(v21-H11 K2, T4x2, live run = 첫 run)
log = (ROOT / 'analysis_v21/H11_s10pre/logs/k2_kernel.log').read_text()
ev = []
for m in re.finditer(r'\[\s*(\d+)s\]\s+(l24 \w+: adapter \w+ done|l24 \w+(?=\\n))', log):
    ev.append((int(m.group(1)), m.group(2).strip()))
live = []
for t, s in ev:
    if live and t < live[-1][0]:
        break  # 둘째(pre) run 시작: 시계가 0으로 돌아감
    live.append((t, s))
verdict = json.load(open(ROOT / 'analysis_v21/H11_s10pre/results/h11_verdict.json'))
per_row = {k: verdict['check'][k]['train_featurize_s'] / N_TRAIN for k in ('q14v5', 'q8v5')}
print('## 1. fold 어댑터 시간 (v21-H11 K2 live run, test 71행 + 마지막 어댑터는 train 2,699행 featurize 포함)')
for name in ('q14v5', 'q8v5'):
    ts = [t for t, s in live if s.startswith(f'l24 {name}: adapter') or s == f'l24 {name}']
    d = [b - a for a, b in zip(ts, ts[1:])]
    print(f'{name}: 시각 {ts} → 어댑터별 초(71행) {d}')
    print(f'  train featurize {verdict["check"][name]["train_featurize_s"]:.1f} s / {N_TRAIN}행 = {per_row[name]:.4f} s/행')
q14_pass = per_row['q14v5'] * N_TEST; q8_pass = per_row['q8v5'] * N_TEST
ll8_pass = q8_pass  # 추정: ll8v5 = Llama-3.1-8B keep 24, bs 16, dp — q8v5와 같은 꼴(재지 않음)
print(f'test {N_TEST}행 한 패스(추정): q14v5 {q14_pass:.0f} s · q8v5 {q8_pass:.0f} s · ll8v5 ≈ {ll8_pass:.0f} s (q8v5 값, 추정)')
save = {'q14v5 fold 5개 뺌': 5 * q14_pass, 'q8v5 fold 5개 뺌': 5 * q8_pass, 'll8v5 fold 5개 뺌(추정)': 5 * ll8_pass}
save['q8v5 + ll8v5'] = save['q8v5 fold 5개 뺌'] + save['ll8v5 fold 5개 뺌(추정)']
save['셋 모두'] = sum(v for k, v in save.items() if k.endswith('뺌') or k.endswith('(추정)'))
for k, v in save.items():
    print(f'  {k}: {v:,.0f} s = {v / 3600:.2f} h')
fold_total = 6 * (q14_pass + q8_pass + ll8_pass)
print(f'  어댑터 6개 패스 합(세 판독기) ≈ {fold_total:,.0f} s = {fold_total / 3600:.2f} h (S10 추정 6.70h의 {fold_total / 3600 / 6.70:.0%})')

# 2. Kimi 문에 모자란 초 (H84 노드 · v22-H1 노드, S10 6.70h)
print('\n## 2. Kimi 문 (9h - 1,800 - 경과; probe 3,000 / full 4,000)')
for node, left in (('H84 노드(Flash 1,096 s/240행)', 2242), ('v22-H1 노드(Flash x1.47)', 664)):
    print(f'  {node}: 남음 {left} s → probe +{3000 - left} s · full +{4000 - left} s 필요')
    for k, v in save.items():
        st = 'full' if left + v >= 4000 else ('probe' if left + v >= 3000 else '닫힘')
        print(f'    {k}: {left + v:,.0f} s → {st}')
print(f'  K1 상한(H87 T_pre 651 + 셀 15 I/O 317.8 = 968.8 s): H84 노드 {2242 + 969} s → probe만 · H1 노드 {664 + 969} s → 닫힘')

# 3. '시간이 사는 것' 천장 표 (대리 Δ → LB x 1/3)
tab = (ROOT / 'analysis_v21/H54_cqerr/logs/tab_h54.log').read_text().splitlines()
q38 = {}
for ln in tab:
    m = re.match(r's=(\S+) rows=\s*(\d+) fixed Δ ([+-]\S+) (\[.*?\]) (\d+)/(\d+) 2SD (\S+) \| nested Δ ([+-]\S+) (\[.*?\])', ln)
    if m:
        q38[float(m.group(1))] = dict(fixed=float(m.group(3)), ci=m.group(4), fx=int(m.group(5)), bk=int(m.group(6)), sd2=float(m.group(7)), nested=float(m.group(8)), nci=m.group(9))
duel = (ROOT / 'analysis_v21/H41_kirilltym/logs/check_duels.log').read_text()
bin175 = re.search(r'1\.00-1\.75\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)', duel).groups()
print('\n## 3. 시간이 사는 것 — 천장(대리 Δ, LB = 대리 x 1/3)')
rows = [
    ('V1 덮개 0.33 → 0.40 (max-cover 상한, INT4)', 0.0007, 'v21-H36 result 63줄: 0.243 → 0.40 INT4 +0.0007', 'CPU 대리'),
    ('ATLAS MAX_GAP 1.75 → 넓힘', 0.0, f'v21-H41 check_duels 1.00-1.75 구간 read 169 · changed {bin175[1]} · gained {bin175[2]} · lost {bin175[3]} → 1.75 위는 0.4 x delta > gap 으로 거의 못 바꿈', 'train 재현'),
    ('q38r 덮개 25 → 40 % (H1 판, stop 8.833h 여유 약 470 s)', q38[0.4]['nested'], f'v21-H54 tab 6장 s 0.40: fixed {q38[0.4]["fixed"]:+.4f} {q38[0.4]["ci"]} {q38[0.4]["fx"]}/{q38[0.4]["bk"]} 2SD {q38[0.4]["sd2"]} · nested {q38[0.4]["nested"]:+.4f} {q38[0.4]["nci"]}', 'Cq 바탕'),
    ('q38r 덮개 25 → 50 %', q38[0.5]['nested'], f'같은 곳 s 0.50: fixed {q38[0.5]["fixed"]:+.4f} · nested {q38[0.5]["nested"]:+.4f}', 'Cq 바탕'),
    ('Kimi 문 열기(probe/full)', 0.0030, 'v21-H65 카드 2: H56 Kimi 몫 q38r 고른 행 밖 +0.0030(Cq) · H35 단독 nested +0.0048(A_w, 584행)', 'Cq 바탕'),
]
for name, d, src, kind in rows:
    print(f'  {name}: 대리 {d:+.4f} → LB 천장 {d * LB_RATIO:+.4f} | {src} ({kind})')
ceil = max(r[1] for r in rows) * LB_RATIO
print(f'  가장 큰 한 칸 LB 천장 {ceil:+.4f}; 셋(Kimi + q38r 40 % + V1)을 다 사도 {(0.0030 + q38[0.4]["nested"] + 0.0007) * LB_RATIO:+.4f} (겹침 무시 위쪽)')

# 4. 카드 E x p
print('\n## 4. 카드 E x p (R84 (a) E x p, (b) 기대 대리 Δ / 대리 2SD)')
cards = [
    ('K1 train 쪽 미리 계산 + 셀 15 I/O', 0.0030 * LB_RATIO, 0.3 * 0.5, 0.0, 0.0030 / 0.0070,
     'H84 노드에서 probe만(969 s ≥ 758), H1 노드 닫힘 → p(문 열림) 0.5; Kimi 대리→LB 0.3; R94 Kimi는 A 위 깨끗한 LB+ 없음'),
    ('K2 INT8 W8A8 S10 판독기(R2f-02)', 0.0030 * LB_RATIO, 0.3 * 0.25, 0.0, 0.0030 / 0.0070,
     'T4 _int_mm 1.6배 미확인 · 특징 정밀도 차(H74 57/111열) → p 0.25; 사는 것은 K1과 같음'),
    ('K3 fold 어댑터 줄이기 → Kimi full', 0.0030 * LB_RATIO, 0.3 * 0.9, 0.0010, 0.0030 / 0.0070,
     'q14v5 fold 5개 뺌이면 두 노드 모두 full(시간 확실 0.9); 빼는 손실(6개 평균 → 하나) 정직 OOF 없음, 기대 -0.001 LB(추정)'),
    ('K4 q38r 덮개 25 → 40 %(H1 판 상수)', q38[0.4]['nested'] * LB_RATIO, 0.45, 0.0, q38[0.4]['nested'] / q38[0.4]['sd2'],
     'q38b2 LB ≥ 0.736 갈래에서만(H83 카드 p 0.45); 대리 nested +0.0019 < 2SD 0.0065'),
]
for name, e, p, cost, power, why in cards:
    exp = e * p - cost * (0.9 if 'K3' in name else 1)
    print(f'  {name}: E {e:+.4f} x p {p:.2f} - 손실 {cost:.4f} = E x p {exp:+.4f} | 검정력 {power:.2f} | {"PASS" if exp >= 0.001 else "< +0.001"} | {why}')
