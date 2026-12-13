"""v21-H65 card 2 (design 4e13274, 결과 전): H56 R78 대리(Cq 바탕)의 INT4 · Kimi KN 몫을 q38r sel 행(Bn 1 · 2위 차 낮은 25 %) 안 / 밖으로 가름.
proxy_h56.main의 Cq 팔과 같은 함수 · 같은 입력 · 같은 fold(새 맞춤 없음). 몫 = 한쪽 행만 새 예측으로 바꾼 섞음 판의 J.paired Δ.
    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python analysis_v21/H65_kimint4pc/card2_h65.py   (log: logs/card2_h65.log, json: logs/card2_h65.json)
문턱(design 카드 2): Kimi KN 몫(바탕 INT4만 pI → 합친 kC) 중 sel 밖 ≥ +0.0040 → 카드 2b 시간 나눔 판 설계, < +0.0020 → A안이 Kimi 몫을 이미 가짐, 사이 묶음.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'analysis_v21/H56_kimint4'))
import proxy_h56 as P  # noqa: E402  (its own sys.path inserts: cq_base, p0_int4, judge_h35, kimi_plan)

OUT_PASS, OUT_NONE = 0.0040, 0.0020


def main():
    b = P.cq_base.load(); J, y, fold, tr, labels = b['J'], b['y'], b['fold'], b['tr'], b['LABELS']
    pid = tr.prompt_id.values; n = len(y)
    c_kim = json.load(open(ROOT / 'analysis_v21/H56_kimint4/ledger_h56.json'))['c_kim']
    L = np.load(ROOT / 'out/v21/H36/p0_ll18.npz', allow_pickle=True)
    assert [str(x) for x in L['labels']] == labels and (L['ids'].astype(str) == b['ids']).all() and (L['fold'] == fold).all()
    ids584 = json.load(open(ROOT / 'analysis_v21/H35_kimi/ids.json'))['ids']
    K0, P0 = P.H35.read_kernel(P.KDIR, ids584); pos = {s: i for i, s in enumerate(b['ids'])}
    Kf = np.full((n, 8), np.nan); Pz = np.full((n, P0.shape[1]), np.nan)
    for j, i in enumerate(ids584):
        Kf[pos[i]] = K0[j]; Pz[pos[i]] = P0[j]
    G = P.H35.glm_ref(tr); F1 = np.c_[Kf[:, 0], Kf[:, 1], G[:, 0], G[:, 1]]; read = np.isfinite(F1).all(1) & np.isfinite(Pz).all(1)
    ntok = pd.read_parquet(ROOT / 'out/v21/H29/ext/sidd/pb_train_int4_d9.parquet').set_index('id').loc[b['ids'], 'glm53:n_tok'].to_numpy(int)
    g = [labels.index('glm-5.3'), labels.index('glm-5.3-flash')]
    Bn = b['Bn']; s = np.sort(Bn, 1); mg = s[:, -1] - s[:, -2]; sel = mg <= np.quantile(mg, 0.25)
    X = b['Cq']; order = np.argsort(-np.exp(X[:, g]).sum(1), kind='stable')
    XA, _ = P.H36.v1_update(X, L['iq3_A'], order, P.COVER_A); XI, _ = P.H36.v1_update(X, L['int4'], order, c_kim)
    sA, lA, pA = P.decide(X, XA, labels); sI, lI, pI = P.decide(X, XI, labels)
    kC, iC = P.kimi_arm(y, fold, tr, labels, sI, lI, pI, F1, Pz, read, ntok)
    res = dict(design='4e13274', base='Cq', c_kim=c_kim, sel=int(sel.sum()), read=int(read.sum()), read_in_sel=int((read & sel).sum()), combined_info=iC)
    mix = lambda new, old, m: np.where(m, new, old)
    for name, (old, new) in dict(int4=(pA, pI), kimi=(pI, kC), combined=(pA, kC)).items():
        rs = np.random.RandomState(0); r = dict(all=J.paired(y, old, new, pid, rs))
        r['in_sel'] = J.paired(y, old, mix(new, old, sel), pid, np.random.RandomState(0))
        r['out_sel'] = J.paired(y, old, mix(new, old, ~sel), pid, np.random.RandomState(0))
        r['changed'] = dict(all=int((new != old).sum()), in_sel=int(((new != old) & sel).sum()), out_sel=int(((new != old) & ~sel).sum()))
        res[name] = r
        print(name, json.dumps({k: (v if k == 'changed' else {kk: v[kk] for kk in ('delta', 'ci95', 'two_sd', 'fix', 'brk')}) for k, v in r.items()}), flush=True)
    ko = res['kimi']['out_sel']['delta']
    res['verdict'] = '카드 2b 설계(sel 밖 Kimi 몫 ≥ 0.004)' if ko >= OUT_PASS else ('A안이 Kimi 몫을 이미 가짐(sel 밖 < 0.002)' if ko < OUT_NONE else '묶음')
    (HERE / 'logs/card2_h65.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    k, i4 = res['kimi'], res['int4']
    print(f"판정 입력: v21-H65 카드 2 (Cq, H56 팔 그대로) Kimi KN 몫 전체 {k['all']['delta']:+.4f} = sel 안 {k['in_sel']['delta']:+.4f} · sel 밖 {ko:+.4f} "
          f"[{k['out_sel']['ci95'][0]:+.4f}, {k['out_sel']['ci95'][1]:+.4f}] (바뀐 행 {k['changed']}) | INT4 몫 전체 {i4['all']['delta']:+.4f} = sel 안 {i4['in_sel']['delta']:+.4f} · "
          f"밖 {i4['out_sel']['delta']:+.4f} | 문턱 sel 밖 ≥ +0.0040 · < +0.0020 | {res['verdict']} | design 4e13274", flush=True)


if __name__ == '__main__':
    main()
