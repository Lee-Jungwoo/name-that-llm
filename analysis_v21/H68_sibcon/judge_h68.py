"""v21-H68 판정 (design.md, 결과 전 커밋). PC h68_scores.npz → 판정 입력 줄.

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python analysis_v21/H68_sibcon/judge_h68.py out/v21/H68/pc/h68_scores.npz out/v21/H68/judge
    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python analysis_v21/H68_sibcon/judge_h68.py --selftest <scratch dir>

주 입력: HB(정직 OOF, 5 fold 모두 있을 때) — 없으면 HA(train 글 안 씀, 모든 행 정직). 다른 하나는 참고 줄.
융합(Claude 5열만): sel = Cq argmax ∈ Claude 열인 행. Cq′[:, C] = Cq[:, C] + w · (lsm(H) − 행 평균) · sel,
  w ∈ {0.25, 0.5, 1.0, 1.5, 2.0}을 바깥 fold j마다 fold ≠ j 행의 BA로 고름(nested). 비교 = Cq argmax. J.paired(프롬프트 묶음).
채택 후보: Δ ≥ max(2SD, 0.006) ∧ 아래 끝 > 0 ∧ 고침 > 1.3 × 망침. 묶음: 0 < Δ < 그. 기각: Δ ≤ 0 ∨ 머리 Claude 5-way BA < 0.50.
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr'))
import cq_base  # noqa: E402

LAB = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5']
WS = (0.25, 0.5, 1.0, 1.5, 2.0); D_MIN, FIXR, HEAD_KILL = 0.006, 1.3, 0.50; DESIGN = 'see design.md'


def lsm(x):
    x = x - x.max(1, keepdims=True); return x - np.log(np.exp(x).sum(1, keepdims=True))


def fuse(Cq, H, cl, sel, w):
    out = Cq.copy(); h = lsm(H); out[:, cl] += w * (h - h.mean(1, keepdims=True)) * sel[:, None]; return out


def one(b, H, name):
    J, y, fold, wba = b['J'], b['y'], b['fold'], b['wba']; L = b['LABELS']; cl = [L.index(l) for l in LAB]
    Cq = b['Cq']; pid = b['tr'].prompt_id.values; n = len(y)
    assert np.isfinite(H).all(), f'{name}: nan rows {int((~np.isfinite(H)).any(1).sum())}'
    sel = np.isin(Cq.argmax(1), cl); isc = np.isin(y, cl); yc = np.searchsorted(cl, y[isc])
    ba_h = round(float(np.mean([np.mean(H[isc].argmax(1)[yc == c] == c) for c in range(5)])), 4)
    ba_cq = round(float(np.mean([np.mean(Cq[isc][:, cl].argmax(1)[yc == c] == c) for c in range(5)])), 4)
    pred = Cq.argmax(1).copy(); ws = []
    for j in range(5):
        tr_ = fold != j; app = fold == j
        bw = max(WS, key=lambda w: wba(y[tr_], fuse(Cq[tr_], H[tr_], cl, sel[tr_], w).argmax(1)))
        pred[app] = fuse(Cq[app], H[app], cl, sel[app], bw).argmax(1); ws.append(bw)
    pC = Cq.argmax(1); st = J.paired(y, pC, pred, pid, np.random.RandomState(0)); st['changed'] = int((pred != pC).sum())
    thr = max(st['two_sd'], D_MIN)
    # 보완성: Cq 무리 안이 틀린 Claude 행에서 머리가 맞힌 몫
    wrong = Cq[isc][:, cl].argmax(1) != yc; comp = round(float((H[isc][wrong].argmax(1) == yc[wrong]).mean()), 4) if wrong.any() else None
    if st['delta'] <= 0 or ba_h < HEAD_KILL:
        v = '기각'
    elif st['delta'] >= thr and st['ci95'][0] > 0 and st['fix'] > FIXR * st['brk']:
        v = '채택 후보'
    else:
        v = '묶음'
    return dict(name=name, fused=st, thr=round(thr, 4), w_per_fold=ws, ba_head_claude5=ba_h, ba_cq_claude5=ba_cq, n_sel=int(sel.sum()),
                cq_inclaude_wrong=int(wrong.sum()), head_right_where_cq_wrong=comp, verdict=v)


def run(npz, outdir, b=None):
    b = b or cq_base.load(); z = np.load(npz, allow_pickle=True); ids = [str(s) for s in z['ids']]   # R55 고침(18:2x): PC pandas 문자열 ids가 object 배열로 저장됨, 우리 PC 산출(md5 d7c6adbb)만 읽음
    assert [str(x) for x in z['labels']] == LAB and sorted(ids) == sorted(b['ids']), 'ids/labels mismatch'
    pos = {s: i for i, s in enumerate(ids)}; perm = np.array([pos[s] for s in b['ids']])
    HA, HB = z['HA'][perm].astype(np.float64), z['HB'][perm].astype(np.float64)
    hb_ok = bool(np.isfinite(HB).all())
    res = dict(design=DESIGN, primary='HB' if hb_ok else 'HA', HA=one(b, HA, 'HA'))
    if hb_ok:
        res['HB'] = one(b, HB, 'HB')
    P = res[res['primary']]; st = P['fused']
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True); (out / 'judge_h68.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    ref = res['HA'] if res['primary'] == 'HB' else None
    line = (f"판정 입력: v21-H68 K1 (Cq 바탕, DeBERTa 형제 대조 Claude 5-way 머리 {res['primary']}) Δ {st['delta']:+.4f} [{st['ci95'][0]:+.4f}, {st['ci95'][1]:+.4f}] "
            f"(2SD {st['two_sd']}, 문턱 {P['thr']:.4f}, 고침 {st['fix']} 망침 {st['brk']}, f {st['f']}, 바뀐 행 {st['changed']}, w {P['w_per_fold']}) | "
            f"머리 Claude BA {P['ba_head_claude5']} vs Cq 무리 안 {P['ba_cq_claude5']} (Cq 틀린 {P['cq_inclaude_wrong']}행 중 머리 맞힘 {P['head_right_where_cq_wrong']}) | {P['verdict']}"
            + (f" | 참고 HA Δ {ref['fused']['delta']:+.4f} [{ref['fused']['ci95'][0]:+.4f}, {ref['fused']['ci95'][1]:+.4f}] 머리 BA {ref['ba_head_claude5']} {ref['verdict']}" if ref else ''))
    (out / 'verdict_line.txt').write_text(line + '\n'); print(line, flush=True)
    return res


def selftest(outdir):
    """무작위 머리 → 기각, 정답 누설 머리(+잡음) → 채택 후보."""
    b = cq_base.load(); y = b['y']; L = b['LABELS']; cl = [L.index(l) for l in LAB]; n = len(y); rng = np.random.default_rng(0)
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True); ok = True
    for name in ('random', 'leak'):
        H = rng.normal(size=(n, 5))
        if name == 'leak':
            isc = np.isin(y, cl); H[isc, np.searchsorted(cl, y[isc])] += 3.0
        idx = rng.permutation(n); f = out / f'{name}.npz'
        np.savez(f, ids=np.array([str(s) for s in b['ids']])[idx], HA=H[idx], HB=(H + 0.1 * rng.normal(size=H.shape))[idx], labels=np.array(LAB))
        r = run(f, out / name, b); v = r[r['primary']]['verdict']
        c = (v == '기각') if name == 'random' else (v == '채택 후보')
        print(('PASS ' if c else 'FAIL ') + f'selftest {name}: {v}', flush=True); ok &= c
    print('== SELFTEST H68', 'PASS' if ok else 'FAIL', '==', flush=True)
    return ok


if __name__ == '__main__':
    if sys.argv[1] == '--selftest':
        sys.exit(0 if selftest(sys.argv[2]) else 1)
    run(sys.argv[1], sys.argv[2])
