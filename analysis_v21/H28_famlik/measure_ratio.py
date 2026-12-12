"""v21-H28 덧붙임 R1 ~ R4(design 7장). measure_h28 함수 재사용.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python analysis_v21/H28_famlik/measure_ratio.py <yuna_dir>
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_h28 import ROOT, OUT, LABELS, L, load_base, paired, wba, load_feats, partners, decide_set, head_alone, within_ba, log  # noqa: E402


def main(ydir):
    tr, logA, y, fold = load_base(); pid = tr.prompt_id.values; ids = tr.id.astype(str).values; predA = logA.argmax(1)
    rs = lambda: np.random.RandomState(0)
    F = {t: load_feats(ydir, t, ids) for t in ('gemma12b', 'q3_8b', 'q3_4b', 'q35_2b', 'llama8b', 'kimi_k3')}
    sets = dict(gem=[L[l] for l in LABELS if l.startswith('gemini')], gpt=[L[l] for l in LABELS if l.startswith('gpt')],
                qwn=[L['qwen3.8-max']] + partners(y, predA, L['qwen3.8-max']), kim=[L['kimi-k3']] + partners(y, predA, L['kimi-k3']))
    Ll, la = F['llama8b']; allX = np.hstack([F[t][0] for t in ('gemma12b', 'q3_8b', 'q3_4b', 'q35_2b', 'llama8b')])
    plan = [('gem_r', 'gem', np.c_[F['gemma12b'][0], F['gemma12b'][0] - Ll], la),
            ('qwn_r', 'qwn', np.c_[F['q3_8b'][0], F['q3_8b'][0] - Ll], la),
            ('kim_r', 'kim', np.c_[F['kimi_k3'][0], F['kimi_k3'][0] - Ll], F['kimi_k3'][1] & la)]
    plan += [(f'allref_{s}', s, allX, la) for s in ('gem', 'qwn', 'kim', 'gpt')]
    res = {}
    for name, s, X, av in plan:
        cols = sets[s]
        p, info = decide_set(logA, y, fold, pid, cols, X, av); r = paired(y, predA, p, pid, rs())
        psh, _ = decide_set(logA, y, fold, pid, cols, X, av, shuffle_seed=7); rsh = paired(y, predA, psh, pid, rs())
        pc, _ = decide_set(logA, y, fold, pid, cols, Ll, av); rc = paired(y, predA, pc, pid, rs())
        ha = head_alone(y, fold, pid, cols, X, av)
        d, sd2 = r['delta'], r['two_sd']
        ok = d >= sd2 and r['ci95'][0] > 0 and r['fix'] > 1.3 * r['brk'] and (d - rsh['delta']) >= sd2 and d > rc['delta']
        v = 'PASS' if ok else ('FAIL' if (d <= 0 or d <= rc['delta']) else '묶음')
        line = (f"판정 입력 {name}: {v} — Δ {d:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (2 SD {sd2:.4f}), 고침 {r['fix']} / 망침 {r['brk']}; "
                f"뒤섞음 Δ {rsh['delta']:+.4f}; Llama 단독 Δ {rc['delta']:+.4f}; head 단독 {ha} vs A 무리 안 {within_ba(y, predA, cols, av)}; 바뀐 행 {int((p != predA).sum())}")
        res[name] = dict(main=r, shuf=rsh['delta'], ctrl=rc['delta'], head_alone=ha, info=info, verdict=v, line=line); log(line)
    (OUT / 'res_ratio.json').write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False)); log('done')


if __name__ == '__main__':
    main(sys.argv[1])
