#!/usr/bin/env python3
"""v21-H31-B (R1 2차 카드 2): ATLAS 4B 쌍 결투를 A 근사 OOF(A_w, B0 fold) 위에서 CPU로 잽니다.

규칙(kirilltym atlas_rules.py 그대로, 상수 고정): A_w top-1 a · top-2 b가 GLM · GPT · Kimi 밖이고(--keep-kimi 꼴),
gap = logA[a] - logA[b] < 1.75, b가 can_write 통과면 결투. d = clip(r, -8, 8), r = 쌍 가우스 LLR
(sqrt(n) * (LL_b - LL_a), 짝 평균 · 분산은 B0 fold != j 행으로 맞춤). gap - 0.40 * d < 0 이면 b로 바꿈.

usage: duel_h31.py --repro   (kirilltym 숫자 재현: 471쌍 · 47 바뀜 · 25 / 10 · BA 0.66906 -> 0.67461)
       duel_h31.py           (A_w 위 판정)
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'ext_kt'))
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm'))
ATLAS_DIR = Path(sys.argv[sys.argv.index('--atlas') + 1]) if '--atlas' in sys.argv else ROOT / 'out/v21/H31/atlas4b'
TOK_DIR = Path('/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-8B-Base/snapshots/49e3418fbbbca6ecbdf9608b4d22e5a407081db4')
SIDD = ROOT / 'out/v21/H29/ext/sidd'


def repro():
    cmd = [sys.executable, str(HERE / 'ext_kt/check_duels.py'), '--competition', str(ROOT / 'data/name-that-llm'),
           '--features', str(SIDD), '--atlas', str(ATLAS_DIR), '--base', str(TOK_DIR), '--keep-kimi']
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=str(HERE / 'ext_kt'))
    print(out.stdout, out.stderr[-2000:])
    t = out.stdout
    ok = ('Read 471 pairs' in t) and ('Changed 47 corrected 25 lost 10' in t) and ('0.66906' in t) and ('0.67461' in t)
    print('REPRO', 'PASS' if ok else 'FAIL')
    return ok


def main():
    from atlas_rules import CLIP, MAX_GAP, WEIGHT, compare, fit_pairs, read_train
    from kimi_plan import can_write
    from tokenizers import Tokenizer
    import judge_h20 as J
    tr, logA, y, fold = J.load_base()
    LAB = list(J.LABELS)
    cfg = json.loads((ATLAS_DIR / 'atlas_config.json').read_text())
    labels = sorted(cfg['labels'])
    train, ll, ans = read_train(ROOT / 'data/name-that-llm/train.csv', ATLAS_DIR / 'oof_all.parquet', labels, cfg['labels'])
    assert (train.id.astype(str).values == tr.id.astype(str).values).all()
    perm = [labels.index(l) for l in LAB]          # ATLAS(알파벳) -> judge LABELS 순서
    ll = ll[:, perm]
    assert (np.array(perm)[y] == ans).all()
    tok = Tokenizer.from_file(str(TOK_DIR / 'tokenizer.json'))
    lengths = np.array([min(len(t.ids) + 1, cfg['max_len']) for t in tok.encode_batch(train.text.tolist(), add_special_tokens=False)])
    n = len(tr)
    old = logA.argmax(1)
    order = np.argsort(-logA, 1, kind='stable')[:, :2]
    a, b = order.T
    gap = logA[np.arange(n), a] - logA[np.arange(n), b]
    skip = np.array([c.startswith(('glm-', 'gpt-')) or c == 'kimi-k3' for c in LAB])
    use = ~skip[a] & ~skip[b] & (gap < MAX_GAP)
    rows = np.array([i for i in np.flatnonzero(use) if can_write(LAB[b[i]], train.text.iloc[i])], dtype=np.int64)
    pairs = order[rows]
    d = np.full(len(rows), np.nan)
    for j in range(5):
        fit = fold != j
        pos = fold[rows] == j
        ix = rows[pos]
        assert not np.intersect1d(tr.prompt_id.values[fit], tr.prompt_id.values[ix]).size
        prm = fit_pairs(ll[fit], y[fit], lengths[fit])
        d[pos] = compare(prm, pairs[pos], lengths[ix], ll[ix[:, None], pairs[pos]])
    assert np.isfinite(d).all()
    res = dict(rule=dict(weight=WEIGHT, max_gap=MAX_GAP, clip=CLIP, calib='B0 fold nested'), n_pairs=int(len(rows)))
    tgt = y[rows]
    has_w, has_r = tgt == pairs[:, 0], tgt == pairs[:, 1]
    res.update(winner_right=int(has_w.sum()), runner_right=int(has_r.sum()), neither=int((~has_w & ~has_r).sum()))
    res['runner_share_of_wrong'] = round(float(has_r.sum() / max(1, (~has_w).sum())), 4)
    rs = np.random.RandomState(0)
    curve = {}
    for w in (0.0, 0.2, 0.4, 0.6, 1.0):
        new = old.copy()
        ch = gap[rows] - w * d < 0
        new[rows[ch]] = pairs[ch, 1]
        curve[w] = J.paired(y, old, new, tr.prompt_id.values, np.random.RandomState(0))
    main_res = curve[WEIGHT]
    res['main_w040'] = main_res
    res['curve_ref'] = {str(k): {kk: v[kk] for kk in ('delta', 'fix', 'brk')} for k, v in curve.items()}
    new = old.copy(); ch = gap[rows] - WEIGHT * d < 0; new[rows[ch]] = pairs[ch, 1]
    res['per_fold_net'] = [int(((new == y) & (fold == j)).sum() - ((old == y) & (fold == j)).sum()) for j in range(5)]
    res['atlas_alone_BA'] = round(float(J.wba(y, ll.argmax(1))), 5)
    p = main_res
    gate = dict(delta_ge_2sd=p['delta'] >= p['two_sd'], ci_low_gt0=p['ci95'][0] > 0, fix_ge_1p5_brk=p['fix'] >= 1.5 * p['brk'],
                runner_share_ge_030=res['runner_share_of_wrong'] >= 0.30)
    res['gates'] = {k: bool(v) for k, v in gate.items()}
    res['verdict'] = 'PASS' if all(gate.values()) else ('묶음' if p['delta'] > 0 else 'FAIL')
    print(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    return res


if __name__ == '__main__':
    if '--repro' in sys.argv:
        sys.exit(0 if repro() else 1)
    main()
