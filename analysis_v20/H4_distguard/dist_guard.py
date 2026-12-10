"""v20-H4 (R54): AN8 native Q8 칸의 확신도 분포 가드 + calibration 온도 하나 규칙. CPU, 몇 초.

우리 fold k 검증 logit(nq8train.py fold 모드 출력 `oof_fold{k}.npz`: rows, plain, centered, centered_bias)과
공개 `oof_reference.npz`의 같은 행을, A와 같은 식(`native_q8.calibrate`)으로 확률로 바꿔 견줌:
  plain    P = softmax(plain × plain_scale_k)
  centered Q = softmax((centered − prompt 묶음 평균 + bias_k) × centered_scale_k)
통계: 최대 확률 평균 m, top1−top2 차 25·50·75 분위, 클래스 평균 확률 18개. 문턱은 design.md 3장(결과 전 커밋 763cbc3).

    # 한 fold
    .venv/bin/python analysis_v20/H4_distguard/dist_guard.py --fold 0 --ours out/v20/H2/nq8f0_out/nq8/oof_fold0.npz [--write-calib DIR]
    # 자기 대조 (design 4장)
    .venv/bin/python analysis_v20/H4_distguard/dist_guard.py --selftest
build_an8_ds.py는 `an8_hook(PUB, tgt, src, simulate)`를 부름(check_swap 다음, fold 0~4).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tools/eval'))
from ntl_eval import lsm, wba  # noqa: E402

PUB = ROOT / 'out/v20/H3/pub/ntl-native-q8-multidepth-fivefold-0679'
PUB_BIAS = HERE / 'pub_centered_bias.npz'
TRAIN = ROOT / 'data/name-that-llm/train.csv'
MODEL = 'qwen8'
# ---- 문턱 (design.md 3장, 결과 뒤 고치지 않음; 12-10 17시 결과 전 S1 고침: g25 0.80~1.25, 클래스 ≤ 0.025, noise_ref 근거) ----
MAX_DM = 0.03            # |최대 확률 평균 차|
GAP_RATIO = ((0.80, 1.25), (0.85, 1.18), (0.85, 1.18))  # top1−top2 차 25·50·75 분위 비(분위마다 범위)
MAX_DC = 0.025           # 클래스 평균 확률 최대 차
QS = (25, 50, 75)
T_RANGE = (0.5, 2.0)     # 온도 탐색 범위


def prompt_ids():
    import pandas as pd
    return pd.read_csv(TRAIN, dtype={'id': str}, usecols=['id', 'prompt_id']).prompt_id.values


def relative(centered, bias, groups):
    """native_q8.calibrate의 relative(묶음 평균 빼고 bias 더함). 묶음 크기 2~18 밖 행은 A에서 centered를 안 쓰므로 표시만 돌려줌."""
    _, inv = np.unique(groups, return_inverse=True)
    cnt = np.bincount(inv)
    means = np.zeros((len(cnt), centered.shape[1]))
    np.add.at(means, inv, centered)
    means /= cnt[:, None]
    eligible = (cnt[inv] >= 2) & (cnt[inv] <= 18)
    return centered - means[inv] + bias, eligible


def probs(z, scale):
    return np.exp(lsm(z * scale))


def stats(p):
    s = np.sort(p, 1)
    gap = s[:, -1] - s[:, -2]
    return dict(m=float(s[:, -1].mean()), g=np.percentile(gap, QS), c=p.mean(0))


def compare(so, sp):
    dm = so['m'] - sp['m']
    ratio = so['g'] / sp['g']
    dc = np.abs(so['c'] - sp['c'])
    ok = dict(m=abs(dm) <= MAX_DM, g=all(lo <= r <= hi for r, (lo, hi) in zip(ratio, GAP_RATIO)), c=float(dc.max()) <= MAX_DC)
    return dict(dm=dm, ratio=ratio, dc_max=float(dc.max()), dc_arg=int(dc.argmax()), ok=ok, all=all(ok.values()))


def fit_t(z, scale, target):
    """m(t) = 최대 확률 평균(softmax(z·scale·t))이 target이 되는 t를 T_RANGE에서 이분 탐색. m은 t에 단조 증가."""
    f = lambda t: stats(probs(z, scale * t))['m'] - target  # noqa: E731
    lo, hi = T_RANGE
    flo, fhi = f(lo), f(hi)
    if flo > 0 or fhi < 0:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def load_calib(pub, k):
    return json.loads((Path(pub) / 'calibration' / f'fold{k}.json').read_text())


def guard(k, ours, pub=PUB, pub_bias=None, groups_all=None, quiet=False):
    """ours: dict(rows, plain, centered, centered_bias). 돌려줌: dict(verdict PASS/TEMP/FAIL, t_plain, t_centered, lines)."""
    pub = Path(pub)
    split = json.loads((pub / f'fold{k}' / 'split.json').read_text())
    va = np.asarray(split['validation_rows'])
    rows = np.asarray(ours['rows'])
    lines = []
    out = lambda *a: lines.append(' '.join(map(str, a)))  # noqa: E731
    if sorted(rows.tolist()) != sorted(va.tolist()) or len(rows) != len(va):
        out(f'fold{k}: ERROR rows differ from public split ({len(rows)} vs {len(va)} rows)')
        return dict(verdict='FAIL', t_plain=None, t_centered=None, lines=lines)
    ref = np.load(pub / 'oof_reference.npz', allow_pickle=False)
    pb = np.load(pub_bias or PUB_BIAS)['centered_bias'][k]
    st = load_calib(pub, k)['models'][MODEL]
    groups_all = prompt_ids() if groups_all is None else groups_all
    g = groups_all[rows]
    zo_p, zo_c = np.asarray(ours['plain'], np.float64), np.asarray(ours['centered'], np.float64)
    zp_p, zp_c = ref['plain'][rows].astype(np.float64), ref['centered'][rows].astype(np.float64)
    ro, el = relative(zo_c, np.asarray(ours['centered_bias'], np.float64), g)
    rp, _ = relative(zp_c, pb, g)
    heads = {'plain': (zo_p, zp_p, st['plain_scale']), 'centered': (ro[el], rp[el], st['centered_scale'])}
    y = None
    try:
        import pandas as pd
        man = json.loads((pub / 'manifest.json').read_text())
        lab = pd.read_csv(TRAIN, dtype={'id': str}, usecols=['model']).model.values[rows]
        y = np.array([man['classes'].index(m) for m in lab])
    except Exception:  # noqa: BLE001  (BA는 참고 열)
        pass
    res, t = {}, {}
    out(f'fold{k}: rows {len(rows)} (centered eligible {int(el.sum())}), plain_scale {st["plain_scale"]:.4f}, centered_scale {st["centered_scale"]:.4f}')
    hdr = f'{"head":9s} {"stage":6s} {"t":>6s} | {"m ours":>7s} {"m pub":>7s} {"Δm":>7s} | {"g25/50/75 ratio":>20s} | {"max|Δc|":>8s} (cls) | {"BA ours":>7s} {"BA pub":>7s} | ok(m,g,c)'
    out(hdr)

    def row(name, stage, tt):
        zo, zp, sc = heads[name]
        so, sp = stats(probs(zo, sc * tt)), stats(probs(zp, sc))
        c = compare(so, sp)
        ba = ''
        if y is not None:
            yy = y if name == 'plain' else y[el]
            ba = f'{wba(yy, zo.argmax(1)):7.4f} {wba(yy, zp.argmax(1)):7.4f}'
        out(f'{name:9s} {stage:6s} {tt:6.4f} | {so["m"]:7.4f} {sp["m"]:7.4f} {c["dm"]:+7.4f} | {" ".join(f"{r:6.3f}" for r in c["ratio"])} | '
            f'{c["dc_max"]:8.4f} ({c["dc_arg"]:2d}) | {ba} | {"".join("o" if c["ok"][x] else "x" for x in "mgc")}')
        return c, sp

    for name in heads:
        res[name], _ = row(name, 'raw', 1.0)
        t[name] = 1.0
    if all(r['all'] for r in res.values()):
        verdict = 'PASS'
    else:
        verdict = 'TEMP'
        for name in heads:
            if res[name]['all']:
                continue
            zo, zp, sc = heads[name]
            tt = fit_t(zo, sc, stats(probs(zp, sc))['m'])
            if tt is None:
                out(f'{name}: no t in {T_RANGE} matches public mean max prob')
                verdict = 'FAIL'
                t[name] = None
                continue
            t[name] = tt
            c, _ = row(name, 'temp', tt)
            if not c['all']:
                verdict = 'FAIL'
    tp, tc = t['plain'], t['centered']
    if verdict == 'PASS':
        line = f'== DIST_GUARD fold{k} PASS (public calibration as is) =='
    elif verdict == 'TEMP':
        line = (f'== DIST_GUARD fold{k} TEMP t_plain {tp:.4f} t_centered {tc:.4f} → plain_scale {st["plain_scale"] * tp:.4f}, '
                f'centered_scale {st["centered_scale"] * tc:.4f} ==')
    else:
        line = f'== DIST_GUARD fold{k} FAIL (AN8 내지 않음, S1에 올림) t_plain {tp} t_centered {tc} =='
    out(line)
    if not quiet:
        print('\n'.join(lines), flush=True)
    return dict(verdict=verdict, t_plain=tp, t_centered=tc, lines=lines)


def temp_calib(pub, k, tp, tc):
    """공개 calibration/fold{k}.json 사본에서 qwen8 plain_scale·centered_scale만 × t. 꼴(키·indent 2) 그대로."""
    d = load_calib(pub, k)
    s = d['models'][MODEL]
    s['plain_scale'] = s['plain_scale'] * tp
    s['centered_scale'] = s['centered_scale'] * tc
    return json.dumps(d, indent=2)


def load_ours(path):
    z = np.load(path, allow_pickle=False)
    return dict(rows=z['rows'], plain=z['plain'], centered=z['centered'], centered_bias=z['centered_bias'])


def public_as_ours(k, pub=PUB, mul=1.0, shift=None):
    pub = Path(pub)
    va = np.asarray(json.loads((pub / f'fold{k}' / 'split.json').read_text())['validation_rows'])
    ref = np.load(pub / 'oof_reference.npz', allow_pickle=False)
    pl, ce = ref['plain'][va] * mul, ref['centered'][va] * mul
    if shift is not None:
        pl, ce = pl + shift, ce + shift
    return dict(rows=va, plain=pl, centered=ce, centered_bias=np.load(PUB_BIAS)['centered_bias'][k] * mul)


def an8_hook(pub, tgt, src, simulate=False):
    """build_an8_ds.py: check_swap PASS 뒤 부름. fold 0~4 가드, TEMP fold는 tgt/calibration/fold{k}.json을 사본으로 바꾸고 check_swap 다시.
    돌려줌: True(모두 PASS/TEMP, 올려도 됨) / False(FAIL 또는 OOF 없음)."""
    pub, tgt = Path(pub), Path(tgt)
    groups_all = prompt_ids()
    verdicts = {}
    for k in range(5):
        if simulate:
            ours = public_as_ours(k, pub)
        else:
            f = Path(src[k]).parent.parent / f'oof_fold{k}.npz'
            if not f.is_file():
                print(f'== DIST_GUARD fold{k} FAIL: {f} missing (nq8train fold output) ==', flush=True)
                verdicts[k] = 'FAIL'
                continue
            ours = load_ours(f)
        r = guard(k, ours, pub, groups_all=groups_all)
        verdicts[k] = r['verdict']
        if r['verdict'] == 'TEMP':
            cj = tgt / 'calibration' / f'fold{k}.json'
            cj.unlink()  # 하드 링크를 먼저 끊음(공개 파일 보호)
            cj.write_text(temp_calib(pub, k, r['t_plain'], r['t_centered']))
            print(f'fold{k}: wrote TEMP calibration copy {cj}', flush=True)
    print(f'dist_guard verdicts: {verdicts}', flush=True)
    if any(v == 'FAIL' for v in verdicts.values()):
        print('== DIST_GUARD FAIL: AN8 내지 않음, S1에 올림 ==', flush=True)
        return False
    if any(v == 'TEMP' for v in verdicts.values()):
        sys.path.insert(0, str(ROOT / 'analysis_v20/H3_prep'))
        import check_swap as C
        fails, warns, same = C.check(pub, tgt)
        if C.report(fails, warns, same) != 'PASS':
            print('== DIST_GUARD: check_swap after TEMP calibration FAIL ==', flush=True)
            return False
    print(f'== DIST_GUARD OK ({"all PASS" if all(v == "PASS" for v in verdicts.values()) else "TEMP calibration written"}) ==', flush=True)
    return True


def selftest():
    groups_all = prompt_ids()
    got = {}

    def run(name, ours, k=0, **kw):
        print(f'\n--- {name}')
        r = guard(k, ours, groups_all=groups_all, **kw)
        got[name] = r
        return r

    for k in range(5):
        run(f'(a) public fold{k} as ours', public_as_ours(k), k)
    rb = run('(b) public fold0 × 0.7', public_as_ours(0, mul=0.7))
    rc = run('(c) public fold0 × 1.4', public_as_ours(0, mul=1.4))
    sh = np.zeros(18)
    sh[0] = 1.0
    rd = run('(d) public fold0 class0 +1.0', public_as_ours(0, shift=sh))
    # (e) 꼴 점검: 공개 fold0 numeric_probes 24행 plain(K0 parity 기준값) → plain만(centered는 공개 OOF 값 그대로 = 꼴만)
    pr = np.load(PUB / 'fold0' / 'numeric_probes.npz')
    ref = np.load(PUB / 'oof_reference.npz')
    print('\n--- (e) form check: 24 rows of fold0/numeric_probes (not a verdict)')
    rows = pr['rows']
    va = np.asarray(json.loads((PUB / 'fold0' / 'split.json').read_text())['validation_rows'])
    print(f'probe rows in fold0 validation: {np.isin(rows, va).sum()}/{len(rows)}; plain maxabs vs oof_reference {np.abs(pr["plain"] - ref["plain"][rows]).max():.4f}')
    st = load_calib(PUB, 0)['models'][MODEL]
    so, sp = stats(probs(pr['plain'].astype(np.float64), st['plain_scale'])), stats(probs(ref['plain'][rows], st['plain_scale']))
    c = compare(so, sp)
    print(f'plain 24 rows: m {so["m"]:.4f} vs {sp["m"]:.4f}, gap ratio {np.round(c["ratio"], 3).tolist()}, max|Δc| {c["dc_max"]:.4f}, ok {c["ok"]}')
    # (b)·(c) FAIL→TEMP: 맞춤 전 FAIL은 raw 줄의 ok에 x가 있는지로 봄
    raw_fail = lambda r: any(l.split('|')[-1].strip() != 'ooo' for l in r['lines'] if ' raw ' in l)  # noqa: E731
    temp_ok = lambda r: all(l.split('|')[-1].strip() == 'ooo' for l in r['lines'] if ' temp ' in l)  # noqa: E731
    checks = {
        '(a) public fold0..4 PASS': all(got[f'(a) public fold{k} as ours']['verdict'] == 'PASS' for k in range(5)),
        '(b) ×0.7 raw FAIL → TEMP': raw_fail(rb) and rb['verdict'] == 'TEMP' and temp_ok(rb),
        '(c) ×1.4 raw FAIL → TEMP': raw_fail(rc) and rc['verdict'] == 'TEMP' and temp_ok(rc),
        '(d) class shift → FAIL (reference)': rd['verdict'] == 'FAIL',
    }
    print()
    for kx, v in checks.items():
        print(f'{kx}: {"OK" if v else "NOT OK"}')
    print(f'(b) t_plain {rb["t_plain"]} t_centered {rb["t_centered"]} (1/0.7 = {1 / 0.7:.4f}); (c) t_plain {rc["t_plain"]} t_centered {rc["t_centered"]} (1/1.4 = {1 / 1.4:.4f})')
    # TEMP json 꼴: 공개와 키 구조 같고 두 값만 다름
    d0, d1 = load_calib(PUB, 0), json.loads(temp_calib(PUB, 0, rb['t_plain'], rb['t_centered']))
    diff = [kk for kk in d0['models'][MODEL] if d0['models'][MODEL][kk] != d1['models'][MODEL][kk]]
    same_rest = {kk: v for kk, v in d0.items() if kk != 'models'} == {kk: v for kk, v in d1.items() if kk != 'models'} and \
        all(d0['models'][m] == d1['models'][m] for m in d0['models'] if m != MODEL)
    print(f'TEMP json: changed keys {diff}, rest identical {same_rest}')
    core = all(v for kx, v in checks.items() if not kx.startswith('(d)'))
    print(f'== SELFTEST {"PASS" if core and same_rest and diff == ["plain_scale", "centered_scale"] else "FAIL"} '
          f'((a)(b)(c) {"ok" if core else "not ok"}, (d) {"FAIL as expected" if checks["(d) class shift → FAIL (reference)"] else "not FAIL"}) ==')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fold', type=int)
    p.add_argument('--ours', help='oof_fold{k}.npz (nq8train fold output)')
    p.add_argument('--pub', default=str(PUB))
    p.add_argument('--write-calib', help='TEMP일 때 calibration/fold{k}.json 사본을 쓸 폴더')
    p.add_argument('--selftest', action='store_true')
    a = p.parse_args()
    if a.selftest:
        return selftest()
    r = guard(a.fold, load_ours(a.ours), a.pub)
    if r['verdict'] == 'TEMP' and a.write_calib:
        d = Path(a.write_calib)
        d.mkdir(parents=True, exist_ok=True)
        (d / f'fold{a.fold}.json').write_text(temp_calib(a.pub, a.fold, r['t_plain'], r['t_centered']))
        print('wrote', d / f'fold{a.fold}.json')
    sys.exit(0 if r['verdict'] in ('PASS', 'TEMP') else 1)


if __name__ == '__main__':
    main()
