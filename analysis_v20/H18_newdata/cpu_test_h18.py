"""v20-H18 CPU 시험 길(design 9ce1e92 5장): H16 cpu_test.py 함수를 import해서 그대로 돌리되,
  src = H18 빌드가 바꾼 src(build_kernel.py --stage), 입력 = 커널과 같은 꼴로 두 데이터셋(ntl-v20h16-data: H16 파일 3개 그대로(rows_nq8_p0 포함) +
  ntl-v20h18-data: rows_h18_adisak.parquet 실물), runs = q8v5, 음성 대조 포함. 덧붙인 확인 (d): 추가 행이 H18 파일에서 왔음.
    out/venv_torch/venv/bin/python analysis_v20/H18_newdata/cpu_test_h18.py --tok <dir> --scratch <빈 폴더>
"""
import argparse, json, os, re, shutil as _sh, subprocess, sys, types
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[1]
ap = argparse.ArgumentParser(); ap.add_argument('--tok', required=True); ap.add_argument('--scratch', required=True); a = ap.parse_args()
S = Path(a.scratch); S.mkdir(parents=True, exist_ok=True); STAGE = S / 'stage'
subprocess.run([sys.executable, str(H / 'build_kernel.py'), '--stage', str(STAGE)], check=True)
os.environ['H16_HERE'] = str(STAGE)                      # cpu_test reads HERE/src -> the H18 src
sys.path.insert(0, str(ROOT / 'analysis_v20/H16_tpuws'))
import cpu_test as CT                                    # noqa: E402  (H16 file, not copied)
assert CT.HERE == STAGE
H18_ROWS = ROOT / 'out/v20/H18/ds/rows_h18_adisak.parquet'
def _copy(src, dst, *k, **kw):
    r = _sh.copy(src, dst, *k, **kw)
    if str(dst).endswith('rows_nq8_p0.parquet'):         # the H16 dataset keeps its file (decoy); the H18 dataset sits next to it, as in the kernel
        d18 = Path(dst).parent.parent / 'ntl-v20h18-data'; d18.mkdir(exist_ok=True); _sh.copy(H18_ROWS, d18 / 'rows_h18_adisak.parquet')
    return r
CT.shutil = types.SimpleNamespace(**{n: getattr(_sh, n) for n in dir(_sh) if not n.startswith('__')}); CT.shutil.copy = _copy
sys.argv = ['cpu_test.py', '--tok', a.tok, '--scratch', str(S), '--neg', '--runs', 'q8v5', '--time-limit-h', '12.0']   # 12 h: q8v5 est 4.77 x 1.2 + 0.1 must fit (queue rule)
CT.main()
res = json.load(open(S / 'cpu_test_result.json'))
# (d) the extra rows came from the H18 file: the logged count = the QUICK subset of the H18 parquet (main_prep code), != that of rows_nq8_p0
import pandas as pd
def quick(p):
    EX = pd.read_parquet(p, columns=['text', 'model', 'prompt_group'])
    EX = EX[EX.prompt_group.isin(EX.groupby('model').prompt_group.first())].groupby('model', group_keys=False).head(max(1, 90 // 18)).reset_index(drop=True)
    return 'extra rows %d | prompt groups %d | per class min %d max %d' % (len(EX), EX.prompt_group.nunique(), EX.model.value_counts().min(), EX.model.value_counts().max())
log = (S / 'main_pos.log').read_text(); got = re.search(r'extra rows \d+ \| prompt groups \d+ \| per class min \d+ max \d+', log).group(0)
want, decoy = quick(H18_ROWS), quick(ROOT / 'out/v20/H2/rows_nq8_p0.parquet')
both = (S / 'input/ntl-v20h16-data/rows_nq8_p0.parquet').exists() and (S / 'input/ntl-v20h18-data/rows_h18_adisak.parquet').exists()
ok_d = got == want and got != decoy and both and 'est 4.77 h' in log
print('(d) log: %s | H18 file: %s | rows_nq8_p0 would give: %s | both datasets present %s | est 4.77 in log %s -> %s' % (got, want, decoy, both, 'est 4.77 h' in log, 'PASS' if ok_d else 'FAIL'))
res['d_rows_from_h18'] = dict(ok=ok_d, logged=got, h18=want, decoy=decoy)
passed = all(v for r_ in res.values() if isinstance(r_, dict) for kk, v in r_.items() if not kk.startswith('_') and isinstance(v, bool)) and ok_d
json.dump(res, open(S / 'cpu_test_result.json', 'w'), indent=1, default=float)
print('H18 CPU TEST', 'PASS' if passed else 'FAIL')
