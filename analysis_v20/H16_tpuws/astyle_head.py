"""v20-H16 A 꼴 fp16 확인 커널(ntl-v20-h16-astyle, design 6장 주 입력, R61): TPU 커널 ntl-v20-h16-tpuws 출력의 A 꼴 폴더를 A Av20c 셀 23
`l24_predict`와 같은 길(H7 probe_v5 · H15 probe_q14의 l24_probe 몸통 그대로: fp16 베이스에 LoRA 합침 → fp16 forward → CPU LayerNorm · heads.pt)로
B0 fold k 행에 돌린다. 어댑터 <cell>_fk는 fold k 행만(정직 OOF). 칸마다 공개 <cell>_f0도 fold 0 행에 한 번(기준 fp16 재현, 참고).
스펙 = A 셀 26 칸 줄(adapters만 바꿈). 출력 astyle_<run>.npz(ids, labels = A LABELS, lp[N,18] NaN = 안 한 칸, have), pub_f0_<cell>.npz.
"""
import os, sys, time, gc, argparse, json, re, glob, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from pipe import pipelined, spans_devices

LABELS = ['claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5',
 'gemini-3.1-pro-preview','gemini-3.6-flash','gemini-3.7-flash','gemini-3.8-flash','glm-5.3','glm-5.3-flash',
 'gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','kimi-k3','qwen3.8-max']
L2I = {l: i for i, l in enumerate(LABELS)}
p = argparse.ArgumentParser()
p.add_argument('--data', required=True); p.add_argument('--out', required=True); p.add_argument('--t0', type=float, required=True)
p.add_argument('--stop_h', type=float, default=1.5); p.add_argument('--runs', default='q8v5,ll8v5,q14v5,q8v5x2,ll8v5x2,q14v5x2')
p.add_argument('--weights', default=''); p.add_argument('--max_len', type=int, default=384); p.add_argument('--n_rows', type=int, default=0)
p.add_argument('--model_q8', default=''); p.add_argument('--model_ll8', default=''); p.add_argument('--model_q14', default=''); p.add_argument('--pub', default='')
a = p.parse_args()
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
T0 = time.time(); STOP_AT = a.t0 + a.stop_h * 3600
def log(*x): print(f'[{time.time()-T0:7.0f}s]', *x, flush=True)
train = pd.read_csv(os.path.join(a.data, 'train.csv')); train['text'] = train.text.fillna('')
if a.n_rows: train = train.iloc[:a.n_rows].reset_index(drop=True)
y = train.model.map(L2I).values; N = len(train)
prompts = np.array(sorted(train.prompt_id.unique())); np.random.RandomState(0).shuffle(prompts)   # B0 rule
FOLD = train.prompt_id.map({p_: i % 5 for i, p_ in enumerate(prompts)}).values
configs = sorted(glob.glob('/kaggle/input/**/config.json', recursive=True))
def model_dir(*parts):
    hits = [os.path.dirname(c) for c in configs if all(p_ in c.lower() for p_ in parts)]; assert hits, parts; return hits[0]
WROOT = a.weights or os.path.dirname(sorted(glob.glob('/kaggle/input/**/ntl_h16_weights', recursive=True))[0] + '/x')
PUBROOT = a.pub
def pub_dir(name):
    if PUBROOT: return os.path.join(PUBROOT, name)
    hits = [h for h in glob.glob(f'/kaggle/input/**/{name}/heads.pt', recursive=True) if 'ntl_h16_weights' not in h]; assert hits, name; return os.path.dirname(hits[0])
CELL = {'q8v5': (a.model_q8 or model_dir('/qwen-3/', '/8b-base/'), 24, 16, True), 'll8v5': (a.model_ll8 or model_dir('/llama-3-1-8b-base/'), 24, 16, True),
        'q14v5': (a.model_q14 or model_dir('/qwen-3/', '/14b-base/'), 27, 8, False)}   # A cell 26 lines: keep, bs, dp (q14v5: no dp, device_map auto over both T4)
log('train', N, '| weights', WROOT, '| stop at T0+', round(STOP_AT - a.t0), 's')
os.makedirs(a.out, exist_ok=True)
STATE = {'stopped': '', 'load_s': 0.0}
RES = {}
_save_lock = threading.Lock()
def save():
    with _save_lock:
        for key, (lp, done, adapters) in RES.items():
            tmp = os.path.join(a.out, f'{key}.tmp.npz')
            np.savez(tmp, ids=np.array([str(x) for x in train.id.values], dtype='U'), y=y, fold=FOLD, labels=np.array(LABELS), lp=lp, have=np.isfinite(lp).all(1), done=done, adapters=np.array(adapters), stopped=STATE['stopped'])
            os.replace(tmp, os.path.join(a.out, f'{key}.npz'))
def _watchdog():
    while time.time() < STOP_AT: time.sleep(5)
    STATE['stopped'] = 'watchdog'
    try: save()
    finally:
        print('== ASTYLE DONE (time stop, watchdog)', flush=True); os._exit(0)
threading.Thread(target=_watchdog, daemon=True).start()
