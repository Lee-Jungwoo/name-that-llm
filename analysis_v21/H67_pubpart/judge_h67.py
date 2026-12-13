"""v21-H67 K1 판정(design.md, 결과 전 커밋). PC 출력 train_feats.npz(train 2,699행 × Claude 5태그 특징 70열) → Cq 위 판정.
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I analysis_v21/H67_pubpart/judge_h67.py <train_feats.npz> <out_dir> [<curve.json>]
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I analysis_v21/H67_pubpart/judge_h67.py --selftest <out_dir>
규칙은 v20-H20 judge_h20.py(sanpier CLM 결정 꼴: Cq argmax가 Claude인 행만 argmax_k(Cq[Claude 열] + W · log p_head), 바뀐 비율 > 0.25면 그 fold 건너뜀,
head = StandardScaler + 다항 LR, C 격자는 맞춤 행 안 prompt 묶음 CV logloss)를 그대로 부르고 바탕만 R78 Cq(cq_base.load, BA 0.7302)로 바꿉니다.
주 판정 = 5 fold 교차 맞춤 2,699행(judge_h20 'ref_5fold' 줄), W 0.5 고정(공개 CLM 값, R52).
  PASS   = Δ ≥ 2SD ∧ 95 % 아래 끝 > 0 ∧ 고침 > 1.3 × 망침
  BUNDLE = Δ > 0 ∧ 95 % 아래 끝 > −0.002
  FAIL   = 그 밖
  GATE-FAIL = head 단독 Claude 5-way BA(정답 Claude 행, fold 밖 맞춤) < 0.40 (판독기가 Claude 태그를 못 배움)
  UNDECIDED(budget) = curve 마지막 1/4 dev 5-way BA 오름 ≥ 0.03 ∧ 판정 FAIL/BUNDLE (더 배우면 바뀔 수 있음)
참고(판정 안 씀): W 1.0 줄, fold 0 P0 줄(judge_h20 p0_fold0).
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr')); sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm'))
import cq_base  # noqa: E402
import judge_h20 as J20  # noqa: E402

CLA = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5']
_b = cq_base.load()
assert list(_b['LABELS']) == list(J20.LABELS), 'Cq 라벨 순서 ≠ ntl_eval 순서'
_tr0, _A0, _y0, _f0 = J20.load_base()
assert (_y0 == _b['y']).all() and (_f0 == _b['fold']).all(), 'Cq y · B0 fold 불일치'
J20.load_base = lambda: (_tr0, _b['Cq'], _y0, _f0)          # 바탕만 바꿈: judge_h20 A 근사 OOF → Cq
J20.REF_BA = 0.7302


def verdict(res, curve):
    p = res['ref_5fold']; hb = res.get('head_alone_ba_k') or 0.0
    v = ('GATE-FAIL' if hb < 0.40 else
         'PASS' if p['delta'] >= p['two_sd'] and p['ci95'][0] > 0 and p['fix'] > 1.3 * p['brk'] else
         'BUNDLE' if p['delta'] > 0 and p['ci95'][0] > -0.002 else 'FAIL')
    rise = None
    if curve:
        pts = [c.get('dev_ba4') for c in curve if c.get('dev_ba4') is not None]
        if len(pts) >= 2: rise = round(pts[-1] - pts[-2], 4)
        if rise is not None and rise >= 0.03 and v in ('FAIL', 'BUNDLE'): v = 'UNDECIDED(budget)'
    return v, rise


def main():
    F = dict(np.load(sys.argv[1], allow_pickle=False)); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    classes = [str(c) for c in F['classes']]; assert classes == CLA, classes
    curve = json.load(open(sys.argv[3])) if len(sys.argv) > 3 and Path(sys.argv[3]).exists() else None
    if isinstance(curve, dict): curve = curve.get('points') or curve.get('curve') or list(curve.values())
    res = J20.run(F, out / 'w05', CLA, w_override=0.5)
    ref = J20.run(F, out / 'w10', CLA, w_override=1.0)
    v, rise = verdict(res, curve)
    p, r1, p0 = res['ref_5fold'], ref['ref_5fold'], res['p0_fold0']
    line = (f"판정 입력: H67 K1 Claude 5태그 CLM {v} | Cq 위 5 fold Δ {p['delta']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] "
            f"고침 {p['fix']} / 망침 {p['brk']} (2SD {p['two_sd']:.4f}, f {p['f']:.4f}) | head 단독 5-way {res.get('head_alone_ba_k')} vs Cq Claude 안 {res.get('A_within_ba_k')} "
            f"| 참고 W1.0 Δ {r1['delta']:+.4f} ({r1['fix']}/{r1['brk']}) · fold0 Δ {p0['delta']:+.4f} | 곡선 끝 오름 {rise}")
    json.dump(dict(verdict=v, rise=rise, w05=res, w10=ref), open(out / 'judge_h67.json', 'w'), indent=1, default=str)
    (out / 'verdict_line.txt').write_text(line + '\n'); print(line)


def selftest(out):
    out = Path(out); n = len(_y0); rs = np.random.RandomState(1); ids = _tr0.id.astype(str).values
    nf = 12 * 5 + 10
    Fz = dict(ids=ids, ok=np.ones(n, bool), feats=rs.randn(n, nf), classes=np.array(CLA))
    r0 = J20.run(Fz, out / 'w0', CLA, w_override=0.0)
    assert r0['ref_5fold']['delta'] == 0 and r0['ref_5fold']['fix'] == 0, 'w 0인데 Δ ≠ 0'
    r1 = J20.run(Fz, out / 'uniform', CLA, w_override=0.5, uniform=True)
    assert r1['ref_5fold']['delta'] == 0, '균등 head인데 Δ ≠ 0'
    Xl = rs.randn(n, nf) * 0.1; fam = [J20.LABELS.index(c) for c in CLA]
    for i in range(n):
        if _y0[i] in fam: Xl[i, fam.index(_y0[i])] += 3.0
    r2 = J20.run(dict(Fz, feats=Xl), out / 'leak', CLA, w_override=0.5)
    v, _ = verdict(r2, None)
    assert r2['ref_5fold']['delta'] > 0 and r2['ref_5fold']['fix'] > 0, '누설 head인데 Δ ≤ 0'
    ba = J20.wba(_y0, _b['Cq'].argmax(1))
    print(f"SELFTEST PASS: Cq BA {ba:.4f}, w0 Δ 0, 균등 Δ 0, 누설 Δ {r2['ref_5fold']['delta']:+.4f} (고침 {r2['ref_5fold']['fix']} / 망침 {r2['ref_5fold']['brk']}, "
          f"head 5-way {r2.get('head_alone_ba_k')}, Cq Claude 안 {r2.get('A_within_ba_k')}, 판정 {v})")


if __name__ == '__main__':
    selftest(sys.argv[2]) if sys.argv[1] == '--selftest' else main()
