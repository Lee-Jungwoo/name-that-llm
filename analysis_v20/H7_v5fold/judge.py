"""v20-H7 판정: 커널 출력 v5fold_lp.npz → 후보 분할(공식·B0·GK·복원 R)마다 M[k, j], 짝·차이·순도 → PASS / fold 다름 PASS / FAIL / 미결.

기준은 design.md(결과 전 커밋 4df8c40) 그대로. 사용:
  python judge.py <v5fold_lp.npz> <out_dir>
출력: judge.json, M_<분할>.csv, (PASS면) fold_<분할>.csv·q8v5_oof_<분할>.npz
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
GAP, PURITY, MIN_Q = 0.10, 0.95, 2
src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
d = np.load(src, allow_pickle=True)
lp, y, done, quarter = d['lp'], d['y'], d['done'], d['quarter']
ids = d['ids'].astype(str); pid = d['prompt_id'].astype(str)

tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv')
v4 = np.load(ROOT / 'analysis_v4/oof_v4.npz', allow_pickle=True)
v10 = np.load(ROOT / 'analysis_v10/oof_v10.npz', allow_pickle=True)
A_LABELS = ['claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5','gemini-3.1-pro-preview','gemini-3.6-flash',
 'gemini-3.7-flash','gemini-3.8-flash','glm-5.3','glm-5.3-flash','gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','kimi-k3','qwen3.8-max']
labels = [str(x) for x in d['labels']] if 'labels' in d.files else A_LABELS      # 커널 출력 열 순서 = A 순서
V4_LABELS = [str(x) for x in v4['labels']]                                        # ntl_eval 순서(다름!)
PERM = [labels.index(l) for l in V4_LABELS]                                       # A 열 → ntl_eval 열
assert (tr.id.astype(str).values == ids).all() and (v10['ids'].astype(str) == ids).all()
assert (np.array(labels)[y] == np.array(V4_LABELS)[v4['y']]).all() and (np.array(labels)[y] == tr.model.values).all(), '정답 라벨이 다름'
assert (tr.prompt_id.astype(str).values == pid).all()

q_ok = [q for q in range(done.shape[1]) if done[:, q].all()]
rows = np.isin(quarter, q_ok)
print(f'끝난 쿼터 {q_ok} (모든 어댑터), 판정 행 {rows.sum()} / {len(y)}; 단위 끝 {int(done.sum())}/{done.size}')
C = np.exp(lp[:, np.arange(len(y)), y])          # (5, N) 정답 확률
for k in range(5):
    if done[k].any():
        r = ~np.isnan(C[k]); print(f'  q8v5_f{k}: 행 {r.sum()}, 정답 확률 평균 {C[k][r].mean():.4f}, argmax 정확도 {(lp[k][r].argmax(1) == y[r]).mean():.4f}')

# 후보 분할
splits = {'official': v4['fold'].astype(int)}
P = np.array(sorted(tr.prompt_id.unique())); np.random.RandomState(0).shuffle(P)
m = {p: i % 5 for i, p in enumerate(P)}; splits['B0'] = tr.prompt_id.map(m).values.astype(int)
g = np.zeros(len(tr), int)
for k, (_, b) in enumerate(GroupKFold(5).split(tr, groups=tr.prompt_id)): g[b] = k
splits['GK'] = g

prompts = np.unique(pid[rows])
mp = np.stack([[C[k][rows & (pid == p)].mean() for p in prompts] for k in range(5)], 1) if rows.any() else np.zeros((0, 5))   # (프롬프트, 어댑터)
srt = np.sort(mp, 1)
h = mp.argmin(1); gp = srt[:, 1] - srt[:, 0] if len(mp) else np.zeros(0)
hmap = dict(zip(prompts, h))
R_fold = np.array([hmap.get(p, -1) for p in pid])
splits['R'] = R_fold
print(f'복원 R: 프롬프트 {len(prompts)}, 어댑터별 프롬프트 수 {np.bincount(h, minlength=5).tolist()}, 여유 g(p) ≥ {GAP} 비율 {(gp >= GAP).mean() if len(gp) else float("nan"):.3f}, '
      f'g 분위 10/50/90 {np.percentile(gp, [10, 50, 90]).round(3).tolist() if len(gp) else []}')

res = {'quarters_done': q_ok, 'rows': int(rows.sum()), 'units_done': int(done.sum()), 'gap_thr': GAP, 'purity_thr': PURITY, 'splits': {}}
for name, S in splits.items():
    M = np.array([[C[k][rows & (S == j)].mean() if (rows & (S == j)).any() else np.nan for j in range(5)] for k in range(5)])
    pd.DataFrame(M, index=[f'q8v5_f{k}' for k in range(5)], columns=[f'{name}_fold{j}' for j in range(5)]).round(4).to_csv(out / f'M_{name}.csv')
    pair = {j: int(np.nanargmin(M[:, j])) for j in range(5)}          # fold j → 어댑터
    a_ok = sorted(pair.values()) == list(range(5))
    gaps = {j: float(np.min([M[pair[j], jj] for jj in range(5) if jj != j]) - M[pair[j], j]) for j in range(5)}
    b_ok = a_ok and all(v >= GAP for v in gaps.values())
    if name == 'R':
        cnt = np.bincount(h, minlength=5)
        purity = float((gp >= GAP).mean()) if len(gp) else 0.0
        c_ok = purity >= PURITY and cnt.min() >= 20 and cnt.max() <= 40
    else:
        sfold = dict(zip(pid, S))
        inv = {v: j for j, v in pair.items()}
        purity = float(np.mean([inv.get(hmap[p], -1) == sfold[p] for p in prompts])) if a_ok and len(prompts) else 0.0
        c_ok = purity >= PURITY
    ok = bool(a_ok and b_ok and c_ok)
    res['splits'][name] = dict(M=M.round(4).tolist(), pair_fold_to_adapter=pair, one_to_one=a_ok, gaps={j: round(v, 4) for j, v in gaps.items()},
                               min_gap=round(min(gaps.values()), 4), purity=round(purity, 4), ok=ok)
    print(f'\n== 분할 {name}: 일대일 {a_ok}, 짝(fold→어댑터) {pair}, 차이 {[round(gaps[j], 4) for j in range(5)]} (≥ {GAP}: {b_ok}), 순도 {purity:.3f} (≥ {PURITY}: {c_ok}) → {"맞음" if ok else "아님"}')
    print(pd.DataFrame(M, index=[f'f{k}' for k in range(5)], columns=[f'{name}{j}' for j in range(5)]).round(4).to_string())

order = ['official', 'B0', 'GK', 'R']
hit = next((s for s in order if res['splits'][s]['ok']), None)
if len(q_ok) < MIN_Q:
    verdict = '미결(행 부족)'
elif hit == 'official':
    verdict = 'PASS(공식 fold)'
elif hit:
    verdict = f'fold 다름 PASS({hit})'
else:
    verdict = 'FAIL'
res['verdict'] = verdict; res['split_hit'] = hit
if hit:
    S = splits[hit]; pair = res['splits'][hit]['pair_fold_to_adapter']
    oof = np.full((len(y), 18), np.nan, np.float32)
    for j, k in pair.items():
        sel = S == j
        oof[sel] = lp[k][sel]
    have = ~np.isnan(oof).any(1)
    np.savez(out / f'q8v5_oof_{hit}.npz', logits=oof[:, PERM], ids=ids, y=v4['y'], labels=np.array(V4_LABELS), fold=S, pair_fold_to_adapter=np.array([pair[j] for j in range(5)]),
             note=f'열 = ntl_eval LABELS 순서(A 순서에서 바꿈). q8v5 공개 fold 어댑터 출력, 분할 {hit} 짝 fold 행만(정직 OOF). 행 {have.sum()}/{len(y)} (끝난 쿼터만)')
    pd.DataFrame({'id': ids, 'prompt_id': pid, 'fold': S}).to_csv(out / f'fold_{hit}.csv', index=False)
    res['oof_rows'] = int(have.sum())
    res['oof_plain_acc'] = float((oof[have].argmax(1) == y[have]).mean())
(out / 'judge.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(f'\n== H7 판정: {verdict}' + (f' (분할 {hit})' if hit else ''))
