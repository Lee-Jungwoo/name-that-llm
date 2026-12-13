"""v21-H81 judge (written before any result; design.md 3). The verdict is v21-H77 judge_h77.judge() unchanged (same rows, same fusion,
same thresholds: Bn fused pair BA >= 0.6867 ∧ Δ >= 2 SD ∧ 95 % low > 0 = PASS; not PASS and official zero-shot pair BA rise over the
last quarter of THIS stage's curve > 0.02 = undecided; else bundle (Δ > 0) / reject). Added (reported, not the verdict):
  R3f-05 second scale: lechmazur date-pure writing panel, story-level pair BA (mean of chunk scores per story, 800 stories)
    for the H77 weights (lm_s0, arm a) and this arm (lm_s1); 'same sign' flag = sign(Δ official reader-alone pair BA vs H77 0.630)
    == sign(Δ story pair BA vs H77).
  Arm b: comparison with arm a (judge_h81a.json): Bn fused pair BA b − a, Δ b − a (design 4 rule).
Branch rule for v2-B (design 4, fixed before the v2-A result) is printed from the arm-a numbers.
  .venv/bin/python -I -W ignore judge_h81.py out/v21/H81/pc_a --arm a [--dry]   -> out/v21/H81/judge/judge_h81a.json, logs/verdict_line_a.txt
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'analysis_v21/H77_gemini38')); import judge_h77 as J7  # noqa: E402
H77_READER = 0.63; H77_PAIR_BN = 0.66


def story_ba(L, s):
    g = pd.DataFrame(dict(g=L.group.values, y=L.y.values, s=s)).groupby('g').agg(y=('y', 'first'), s=('s', 'mean'))
    p = (g.s.values > 0).astype(int); return float(np.mean([np.mean(p[g.y.values == c] == c) for c in (0, 1)]))


def branch(a):
    """design 4: what to do with v2-B after v2-A (fixed before the v2-A result)."""
    pb = a['Bn']['pair_ba'][1]
    if a['Bn']['verdict'] == 'PASS': return 'v2-A PASS -> v2-B 띄움(덧붙임 판) + Kaggle 길 설계(design 6)'
    if pb >= 0.66: return f'v2-A 짝 {pb} >= 0.66 (PASS 아님) -> v2-B 띄움'
    if pb >= 0.65: return f'v2-A 짝 {pb} in [0.65, 0.66) -> v2-B 한 번(자료 원인 가름), 그 뒤 닫음 또는 S1'
    return f'v2-A 짝 {pb} < 0.65 (FAIL) -> v2-B 한 번만(자료 원인 가름) — design 4 조건(새 날짜 순수 3.7 >= 1,000행 또는 감사 의심 출처 >= 1)일 때만, 아니면 닫음'


def main():
    d = Path(sys.argv[1]); arm = sys.argv[sys.argv.index('--arm') + 1]; dry = '--dry' in sys.argv; tag = f'H81{arm}'
    c = J7.load(); z = np.load(d / f'{tag}_scores.npz', allow_pickle=False)
    pos = {s: i for i, s in enumerate(z['train_ids'].astype(str))}
    x = np.array([z['train_s'][pos[s]] if s in pos else np.nan for s in c['ids']], np.float64)
    assert int((~np.isfinite(x)).sum()) == 0
    curve = json.loads((d / 'curve.json').read_text()) if (d / 'curve.json').exists() else None
    res, line = J7.judge(c, x, 'R80 dry-run' if dry else 'PC', curve, J7.panel_read(z))
    name = {'a': 'v2-A 예산 팔(H77 가중치 + 1 epoch)', 'b': 'v2-B 자료 팔(H77 가중치 + 넓힌 자료 1 epoch)'}[arm]
    line = line.replace('판정 입력 v21-H77 Gemini 3.7↔3.8 2-way 판독기', f'판정 입력 v21-H81 {name}')
    lm = {}
    if 'lm_s1' in z.files:
        L = pd.read_parquet(ROOT / 'out/v21/H81/data/h81_lm.parquet'); lp = {s: i for i, s in enumerate(z['lm_ids'].astype(str))}
        ix = np.array([lp[s] for s in L.id]); lm['story_pair_ba_arm'] = round(story_ba(L, z['lm_s1'][ix]), 4)
        if 'lm_s0' in z.files: lm['story_pair_ba_h77'] = round(story_ba(L, z['lm_s0'][ix]), 4)
        else:
            pa = ROOT / 'out/v21/H81/judge/judge_h81a.json'
            if pa.exists(): lm['story_pair_ba_h77'] = json.loads(pa.read_text())['lm'].get('story_pair_ba_h77')
        if lm.get('story_pair_ba_h77') is not None:
            d_off = res['reader_alone_official_pair_ba'] - H77_READER; d_lm = lm['story_pair_ba_arm'] - lm['story_pair_ba_h77']
            lm['same_sign'] = bool(np.sign(d_off) == np.sign(d_lm)); lm['d_official_reader'] = round(d_off, 4); lm['d_story'] = round(d_lm, 4)
        line += f"; R3f-05 lechmazur 편 짝 BA H77 {lm.get('story_pair_ba_h77')} → {lm['story_pair_ba_arm']} (같은 부호 {lm.get('same_sign')})"
    res['lm'] = lm
    if arm == 'a':
        res['v2b_branch'] = branch(res); line += f"; v2-B 갈래: {res['v2b_branch']}"
    else:
        pa = ROOT / 'out/v21/H81/judge/judge_h81a.json'
        if pa.exists():
            a = json.loads(pa.read_text()); res['vs_a'] = dict(pair_ba_b_minus_a=round(res['Bn']['pair_ba'][1] - a['Bn']['pair_ba'][1], 4),
                                                              delta_b_minus_a=round(res['Bn']['all']['delta'] - a['Bn']['all']['delta'], 4))
            line += f"; v2-A 대비 짝 {res['vs_a']['pair_ba_b_minus_a']:+.4f} · Δ {res['vs_a']['delta_b_minus_a']:+.4f}"
    print(json.dumps(res, default=str)); print(line)
    if dry: return
    o = ROOT / 'out/v21/H81/judge'; o.mkdir(parents=True, exist_ok=True)
    (o / f'judge_h81{arm}.json').write_text(json.dumps(res, indent=1, default=str)); (HERE / f'logs/verdict_line_{arm}.txt').write_text(line + '\n')


if __name__ == '__main__':
    main()
