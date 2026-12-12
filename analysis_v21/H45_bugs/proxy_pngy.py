"""v21-H45 (ii) pngy_residual "" 마커 대리 (design 5797755 1.2). A 원문 pngy_residual.py를 읽어 MARKERS만 바꿔 씀.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python analysis_v21/H45_bugs/proxy_pngy.py > analysis_v21/H45_bugs/logs/pngy.log
"""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'tools/eval'))
from judge_h20 import load_base  # noqa: E402
from ntl_eval import LABELS, wba  # noqa: E402
SRC = ROOT / 'out/v20/H19/kernel_out_Av734p20/pngy_residual.py'
OUT = ROOT / 'out/v21/H45'; OUT.mkdir(parents=True, exist_ok=True)
NBOOT = 2000
T0 = time.time()


def log(*x):
    print(f'[{time.time() - T0:6.1f}s]', *x, flush=True)


def load_mod(name):
    spec = importlib.util.spec_from_file_location(name, SRC); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def variant(tag):
    m = load_mod('pngy_' + tag); orig = tuple(m.MARKERS); assert '' in orig and orig.count('') == 1
    if tag == 'P1':
        m.MARKERS = tuple('`' if x == '' else x for x in orig)
    elif tag == 'P2':
        m.MARKERS = tuple(x for x in orig if x != '')
    return m


def paired(y, old, new, groups, seed=0):
    rs = np.random.RandomState(seed)
    d = wba(y, new) - wba(y, old); fix = int(((new == y) & (old != y)).sum()); brk = int(((new != y) & (old == y)).sum())
    ug = np.unique(groups); gi = {g: np.flatnonzero(groups == g) for g in ug}; bs = []
    for _ in range(NBOOT):
        ix = np.concatenate([gi[g] for g in rs.choice(ug, len(ug))]); bs.append(wba(y[ix], new[ix]) - wba(y[ix], old[ix]))
    n = len(y); f = (fix + brk) / n; sd = float(np.sqrt(f / n)); bsd = float(np.std(bs))
    return dict(delta=round(d, 4), ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                fix=fix, brk=brk, two_sd=round(max(2 * sd, 2 * bsd), 4))


def main():
    tr, LA, y, fold = load_base(); texts = tr.text.fillna('').astype(str); target = tr.model.values
    pid = tr.prompt_id.astype(str).values
    assert [LABELS[i] for i in y] == list(target)
    m0 = load_mod('pngy_chk')
    # 가짜 입력 재현
    t = 'ab cd'; fx = m0.features([t])[0]; j = 10 + list(m0.MARKERS).index('')
    n_words = 2; fake = dict(text=t, empty_marker_col=float(fx[j]), expected_len_plus1_over_n=(len(t) + 1) / n_words, chars_over_n=float(fx[2]))
    F = m0.features(texts.tolist()); corr = float(np.corrcoef(F[:, j], F[:, 2])[0, 1])
    fake['corr_with_chars_over_n_train'] = round(corr, 6); fake['reproduced'] = bool(abs(fake['empty_marker_col'] - fake['expected_len_plus1_over_n']) < 1e-12)
    log('fake', json.dumps(fake))
    labels = sorted(set(target)); assert labels == sorted(LABELS)
    perm = [LABELS.index(l) for l in labels]   # Residual은 sorted 라벨 순서(셀 34) → LA 열을 그 순서로
    base_lp = LA[:, perm]; base_pred = np.array([LABELS.index(labels[i]) for i in base_lp.argmax(1)])
    preds = {}
    for tag in ('P0', 'P1', 'P2'):
        mod = variant(tag); ref = np.zeros_like(base_lp)
        for k in range(5):
            tr_m, te_m = fold != k, fold == k
            R = mod.Residual(labels).fit(texts[tr_m], target[tr_m])
            ref[te_m] = R.predict_log_probability(base_lp[te_m], texts[te_m])
        preds[tag] = np.array([LABELS.index(labels[i]) for i in ref.argmax(1)])
        log(tag, 'markers', len(mod.MARKERS), 'wBA', round(wba(y, preds[tag]), 4), 'vs base', round(wba(y, base_pred), 4))
    res = dict(design='5797755', fake=fake, ba_base=round(wba(y, base_pred), 4), ba={k: round(wba(y, v), 4) for k, v in preds.items()},
               vs_base={k: paired(y, base_pred, v, pid) for k, v in preds.items()},
               P1_vs_P0=paired(y, preds['P0'], preds['P1'], pid), P2_vs_P0=paired(y, preds['P0'], preds['P2'], pid),
               diff_rows=dict(P1=int((preds['P1'] != preds['P0']).sum()), P2=int((preds['P2'] != preds['P0']).sum())),
               changed_by_refine=dict({k: int((v != base_pred).sum()) for k, v in preds.items()}))
    c = res['P1_vs_P0']
    verdict = ('효과 없음(위생 고침만)' if res['diff_rows']['P1'] == 0 else ('고침 카드' if c['delta'] >= 0 else '고치지 않음')) if fake['reproduced'] else '재현 안 됨'
    res['judge'] = dict(reproduced=fake['reproduced'], P1_delta=c['delta'], ci95=c['ci95'], two_sd=c['two_sd'], fix=c['fix'], brk=c['brk'],
                        diff_rows=res['diff_rows']['P1'], verdict=verdict)
    log('result', json.dumps(res, ensure_ascii=False))
    log('== H45 PNGY JUDGE', json.dumps(res['judge'], ensure_ascii=False))
    (OUT / 'pngy.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
