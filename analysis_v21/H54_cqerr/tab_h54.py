"""v21-H54 Cq 바탕 남은 오류 표 + q38r 덮개 넓히기 대리(정직 OOF q38r4, 전 행).
  OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H54_cqerr/tab_h54.py > analysis_v21/H54_cqerr/logs/tab_h54.log"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'analysis_v21/H24_colab'))
import atlas_base as AB  # noqa: E402
b = AB.base(); y, fold, G, B, wba, J, LABELS = b['y'], b['fold'], b['G'], b['B'], b['wba'], b['J'], b['LABELS']
N = len(y); L = len(LABELS)
Bn = J.lsm(B / 3.0)
z = np.load(ROOT / 'out/v21/H34/dl/code/oof__q38r4__oof.npz', allow_pickle=False); lab = [str(x) for x in z['labels']]
Q = J.lsm(z['lp'][:, [lab.index(l) for l in LABELS]].astype(np.float64))
srt = np.sort(Bn, 1); mg = srt[:, -1] - srt[:, -2]


def cq(s, w=1.2):
    sel = mg <= np.quantile(mg, s) if s < 1 else np.ones(N, bool)
    return Bn + w * Q * sel[:, None], sel


Cq, sel25 = cq(0.25)
p = Cq.argmax(1); rs = lambda: np.random.RandomState(0)
fam = np.array([l.split('-')[0] for l in LABELS]); F = {f: [i for i in range(L) if fam[i] == f] for f in dict.fromkeys(fam)}
print(dict(N=N, ba_Bn=round(wba(y, Bn.argmax(1)), 4), ba_Cq=round(wba(y, p), 4), ba_Q=round(wba(y, Q.argmax(1)), 4)))

# 1. 라벨별 재현율 · 빠진 몫(BA에서 그 라벨이 깎는 양 = (1 − recall)/L)
print('\n## 1. 라벨별 (Cq): n, recall, BA 손실 몫, 가장 많이 간 곳')
rec = {}
for i, l in enumerate(LABELS):
    m = y == i; r = (p[m] == i).mean(); rec[l] = r
    wr = np.bincount(p[m][p[m] != i], minlength=L); top = np.argsort(-wr)[:2]
    print(f'{l:24s} n={m.sum():4d} rec={r:.3f} loss={(1 - r) / L:.4f} → {LABELS[top[0]]}({wr[top[0]]}) {LABELS[top[1]]}({wr[top[1]]})')
# 2. 무리(가족) 단위
print('\n## 2. 무리 안 · 무리 밖 오류 (BA 손실 몫 = Σ_label (오류 비율)/L)')
fy, fp = fam[y], fam[p]
for f in F:
    m = fy == f; e_in = ((p != y) & (fp == f) & m); e_out = ((p != y) & (fp != f) & m)
    li = sum(e_in[y == i].mean() for i in F[f]) / L; lo = sum(e_out[y == i].mean() for i in F[f]) / L
    print(f'{f:8s} rows={m.sum():4d} 무리안 오류 {e_in.sum():4d} (BA 몫 {li:.4f}) | 무리밖 {e_out.sum():4d} ({lo:.4f})')
tot_loss = 1 - wba(y, p); print(f'전체 BA 손실 {tot_loss:.4f}')
# 3. 짝(참 → 예측) 상위 20, BA 몫
print('\n## 3. 짝 오류 상위 20 (참 → 예측, 개수, BA 몫, 짝 대칭 합)')
cnt = np.zeros((L, L), int); np.add.at(cnt, (y, p), 1); ny = np.bincount(y, minlength=L)
pairs = [(cnt[i, j] / ny[i] / L, i, j) for i in range(L) for j in range(L) if i != j and cnt[i, j]]
pairs.sort(reverse=True); cum = 0
for s, i, j in pairs[:20]:
    cum += s; print(f'{LABELS[i]:22s} → {LABELS[j]:22s} {cnt[i, j]:4d} {s:.4f} 대칭 {(cnt[i, j] + cnt[j, i]):4d} 누적 {cum:.4f}')
# 4. 확신 4분위(Bn 1·2위 차)별 오류
print('\n## 4. Bn 확신 4분위별 (Cq 정확도, 오류 수, Bn → Cq 바뀐 수)')
qs = np.quantile(mg, [0, .25, .5, .75, 1])
for k in range(4):
    m = (mg >= qs[k]) & (mg <= qs[k + 1]) if k == 0 else (mg > qs[k]) & (mg <= qs[k + 1])
    print(f'Q{k + 1} margin ({qs[k]:.2f},{qs[k + 1]:.2f}] n={m.sum()} acc_Cq={(p[m] == y[m]).mean():.3f} acc_Q={(Q.argmax(1)[m] == y[m]).mean():.3f} err={((p != y) & m).sum()} Bn≠Cq={(Bn.argmax(1)[m] != p[m]).sum()}')
# 5. 정답이 Cq 상위 2 · 3 · 5 안에 있는 오류 몫 (다시 고르기 천장)
rk = (-Cq).argsort(1); pos = np.array([np.flatnonzero(rk[n] == y[n])[0] for n in range(N)])
err = p != y
print('\n## 5. 오류 행에서 정답 순위: ' + ' '.join(f'≤{k}:{(pos[err] < k).mean():.3f}' for k in (2, 3, 5)) + f' | 오류 {err.sum()}')
print('   무리 안 오류 중 정답이 2위: ' + f'{((pos == 1) & err & (fy == fp)).sum()} / {(err & (fy == fp)).sum()}')
# 6. q38r 덮개 넓히기 (정직 OOF q38r4 전 행; 덮개 s, w 고정 1.2 · fold nested w)
print('\n## 6. q38r 덮개 넓히기: Cq(25 %) 대비 Δ, 고침/망침 (w 1.2 고정 · nested w 격자 0~2 / 0.1)')
grid = np.round(np.arange(0, 2.01, 0.1), 2); curve = []
for s in (0.25, 0.33, 0.4, 0.5, 0.6, 0.75, 1.0):
    C2, sel = cq(s); r = J.paired(y, p, C2.argmax(1), G, rs())
    out = Bn.copy(); ws = []
    for k in range(5):
        a = sel & (fold != k); bb = sel & (fold == k)
        w = max(grid, key=lambda w: (wba(y[a | (fold != k)], (Bn[a | (fold != k)] + w * Q[a | (fold != k)] * sel[a | (fold != k), None]).argmax(1)), -w)); ws.append(float(w))
        out[bb] = Bn[bb] + w * Q[bb]
    rn = J.paired(y, p, out.argmax(1), G, rs())
    curve.append(dict(s=s, fixed=r, nested=rn, ws=ws))
    print(f's={s:.2f} rows={sel.sum():4d} fixed Δ {r["delta"]:+.4f} {r["ci95"]} {r["fix"]}/{r["brk"]} 2SD {r["two_sd"]} | nested Δ {rn["delta"]:+.4f} {rn["ci95"]} {rn["fix"]}/{rn["brk"]} ws {ws}')
# 7. 다른 판독기가 Cq 오류에서 맞히는 몫(천장): 은행 10모형 + q38r4 stage1 등
print('\n## 7. Cq 오류 행에서 다른 OOF의 top1 정답 몫(망침 몫 = Cq 맞은 행에서 틀린 몫)')
bank = np.load(ROOT / 'out/v20/H9/dl/stage1_10model_oof_bank.npz', allow_pickle=True)
bl = [str(x) for x in bank['labels']]; perm = [bl.index(l) for l in LABELS]
posi = {s: i for i, s in enumerate(bank['ids'].astype(str))}; ix = np.array([posi[s] for s in b['ids']])
srcs = {k: bank[k][ix][:, perm] for k in bank.files if k.startswith('m_')}
for nm in ('q14_seth__stage1_on_train', 'q14_gfl__stage1_on_train', 'q25_v5e2__stage1_on_train', 'q38_mix__stage1_on_train', 'q8_mix__stage1_on_train', 'q38r4__stage1_on_train'):
    zz = np.load(ROOT / f'out/v21/H34/dl/code/oof__{nm}.npz', allow_pickle=False); lb = [str(x) for x in zz['labels']]
    assert (zz['ids'].astype(str) == b['ids']).all(); srcs[nm] = zz['lp'][:, [lb.index(l) for l in LABELS]]
pb = np.load(ROOT / 'out/v21/H5/dl/pb115_L160_max_diverse_oofs.npz', allow_pickle=True)
for k in pb.files:
    if k in ('y', 'groups'): continue
    srcs['pb_' + k] = pb[k][ix][:, perm]
srcs['Q_q38r4_oof'] = Q; srcs['Bn'] = Bn
rows = []
for k, a in srcs.items():
    if a.shape != (N, L): continue
    pa = a.argmax(1); fx = ((pa == y) & err).sum(); bk = ((pa != y) & ~err).sum()
    rows.append((fx / err.sum(), k, fx, bk, wba(y, pa)))
for fr, k, fx, bk, ba in sorted(rows, reverse=True)[:16]:
    print(f'{k:32s} 단독 BA {ba:.3f} | Cq 오류 {err.sum()} 중 맞힘 {fx} ({fr:.3f}) | Cq 맞은 {(~err).sum()} 중 틀림 {bk}')
json.dump(dict(ba_Cq=wba(y, p), curve=curve), open(HERE / 'tab_h54.json', 'w'), indent=1, default=str)
