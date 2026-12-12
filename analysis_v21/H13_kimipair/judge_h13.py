"""v21-H13 판정 (design.md 3장, 결과 전 커밋). PC 출력 train_feats.npz(train 2,699행 × 2태그 특징 25개) → P0 판정.

    .venv/bin/python analysis_v21/H13_kimipair/judge_h13.py <train_feats.npz> <out_dir>
    .venv/bin/python analysis_v21/H13_kimipair/judge_h13.py --selftest <out_dir>

A_w = log-softmax(3·q14v5 + 2·q8v5 + 1·ll8v5)(v20-H7 B0 정직 OOF, BA 0.6428). head = 공식 정답 {gpt-5.5, kimi-k3} 300행,
B0 fold 교차 맞춤(fold ≠ j로 맞춰 fold j에 적용, C 격자 안쪽 CV). 단계 = A_w 답이 둘 중 하나인 행만 argmax_2(log p_A + 0.5 log p_head),
fold마다 바뀜 > 25 %면 그 fold 건너뜀. LM은 공식 글을 안 봤으므로 2,699행 전체 Δ가 정직합니다.
PASS: 18-way Δ(단계 − A_w) ≥ 2√(f/2699) 그리고 고침 > 망침 × 1.5. FAIL: Δ ≤ 0. 그 사이 묶음.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H12_gptclm'))
import judge_h12 as H  # noqa: E402  (a_w · head_oof · stage, v20-H20 fit_head · decide · paired)
from judge_h12 import J, LABELS, wba  # noqa: E402

PAIR = ['gpt-5.5', 'kimi-k3']


def run(F, out):
    tr, _, y, fold = J.load_base(); logA = H.a_w(tr); pid = tr.prompt_id.values; fam = [LABELS.index(c) for c in PAIR]
    assert (F['ids'].astype(str) == tr.id.astype(str).values).all(), 'train_feats 행 순서'
    X, ok = F['feats'].astype(np.float64), F['ok'].astype(bool); rs = np.random.RandomState(0)
    hp, heads = H.head_oof(X, ok, y, fam, fold, pid)
    g = np.isin(y, fam) & ok & (hp >= 0); aw2 = np.asarray(fam)[logA[g][:, fam].argmax(1)]
    pred, infos = H.stage(logA, fam, fold, ok, X, heads); pA = logA.argmax(1)
    st = J.paired(y, pA, pred, pid, rs); st['per_fold'] = infos
    st['pass'] = bool(st['delta'] >= st['two_sd'] and st['fix'] > 1.5 * st['brk'] and st['delta'] > 0)
    st['verdict'] = 'PASS' if st['pass'] else ('FAIL' if st['delta'] <= 0 else '묶음')
    res = dict(ba_Aw=round(wba(y, pA), 4), ok_rows=int(ok.sum()), head_ba2=round(wba(y[g], hp[g]), 4), Aw_within_ba2=round(wba(y[g], aw2), 4),
               routed=int(np.isin(pA, fam).sum()), stage=st, C=[heads[j][1] for j in range(5)])
    out.mkdir(parents=True, exist_ok=True); (out / 'judge.json').write_text(json.dumps(res, indent=1, default=str))
    line = (f"== 판정 입력 (v21-H13 P0 gpt-5.5↔kimi-k3): 18-way Δ {st['delta']:+.4f} [{st['ci95'][0]:+.4f}, {st['ci95'][1]:+.4f}] (2 SD {st['two_sd']:.4f}, f {st['f']:.4f}), "
            f"고침 {st['fix']} / 망침 {st['brk']} | head 2-way {res['head_ba2']:.4f} vs A_w 짝 안 {res['Aw_within_ba2']:.4f} | {st['verdict']} ==")
    print(json.dumps(res, indent=1, default=str)); print(line); (out / 'verdict_line.txt').write_text(line + '\n')
    return res


if __name__ == '__main__':
    if sys.argv[1] == '--selftest':
        out = Path(sys.argv[2]); tr, _, y, fold = J.load_base(); n = len(y); rs = np.random.RandomState(1)
        base = dict(ids=tr.id.astype(str).values, ok=np.ones(n, bool), feats=rs.randn(n, 25))
        fam = [LABELS.index(c) for c in PAIR]
        J.W = 0.0; r0 = run(base, out / 'w0'); J.W = 0.5
        assert r0['stage']['delta'] == 0 and r0['stage']['fix'] == 0 and r0['stage']['brk'] == 0, 'w 0인데 Δ ≠ 0'
        Xl = base['feats'].copy()
        for i in range(n):
            if y[i] in fam: Xl[i, fam.index(y[i])] += 2.0
        r2 = run(dict(base, feats=Xl), out / 'leak')
        assert r2['stage']['delta'] > 0 and r2['stage']['fix'] > 0, '누설 특징인데 Δ ≤ 0'
        r1 = run(base, out / 'random')
        print(f"SELFTEST PASS: w 0 Δ 0, 무작위 Δ {r1['stage']['delta']:+.4f} ({r1['stage']['verdict']}), 누설 Δ {r2['stage']['delta']:+.4f} (고침 {r2['stage']['fix']} / 망침 {r2['stage']['brk']}, {r2['stage']['verdict']})")
    else:
        run(dict(np.load(sys.argv[1], allow_pickle=False)), Path(sys.argv[2]))
