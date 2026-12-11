import os, sys, re, time, glob, json, gc, math, shutil, subprocess, pathlib
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'   # a preinstalled torch_tpu plugin must not load next to torch_xla (inherited by the workers)
T0 = time.time()
def hours(): return (time.time() - T0) / 3600
def stage(msg): print('[%.2f h] %s' % (hours(), msg), flush=True)
try:
    import transformers, huggingface_hub, sklearn
    import transformers.models.qwen3                          # Qwen3 needs transformers >= 4.51
except Exception:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.51', 'huggingface_hub', 'scikit-learn', 'pyarrow', 'safetensors'], check=False)
import numpy as np, pandas as pd
import torch, transformers                 # the CPU side only: the main process never touches the TPU (the workers own the chips)

# ---- knobs (v20-H16: warm start of A's L24 cells q8v5 / ll8v5 / q14v5 from the public v5 adapters, the #4 recipe of v20-H10:
#      public <cell>_fk -> extra rows (5,004, Open Pool v20) x 1 -> competition rows of B0 folds != k x 1; full: public <cell> -> extra -> all rows.
#      8B cells: one process per TPU chip (ntl_ws.py xla1); q14v5: one SPMD process over the 8 chips, mesh 4 data x 2 model (ntl_ws.py spmd).
#      Then the same cells with the extra rows x 2 (R58 filling). Design analysis_v20/H16_tpuws/design.md (c0f05d1); base code v20-H12 / H13) ----
ENV = os.environ.get
QUICK = ENV('H12_QUICK', '0') == '1'   # True = a few minutes on tiny models, only to check that everything runs
MODELS = {'qwen3_8b': dict(repos=['Qwen/Qwen3-8B-Base'], kaggle_parts=('/qwen-3/', '/8b-base/'), keep=24, final_norm=True, a_keep=24),
          'llama31_8b': dict(repos=['unsloth/Meta-Llama-3.1-8B'], kaggle_parts=('/llama-3-1-8b-base/',), keep=24, final_norm=True, a_keep=24),
          'qwen3_14b': dict(repos=['Qwen/Qwen3-14B-Base'], kaggle_parts=('/qwen-3/', '/14b-base/'), keep=24, final_norm=False, a_keep=27)}
# A's lines (Av20c cell 26): q8v5 / ll8v5 = keep 24, LAYERS, max_len 384, no eos_id, no no_final_norm (hs[24] after the final norm);
# q14v5 = keep 27 -> hs[2..24] never see the final norm = our END 24 + final norm off (v20-H13 / H15). Llama: BOS = token 0 (excluded, as A).
K0_DEFAULT = (0.999, 0.98)     # design 3.2: per fold job, before any update: centred cos median >= 0.999 and argmax agreement >= 0.98 vs the public OOF
def _k0(cell):
    v = ENV('H16_K0_' + cell, '')
    return tuple(float(x) for x in v.split(',')) if v else K0_DEFAULT
RUNS = [  # priority order (design 4.1); est_h = one item (8B: one job on one chip; SPMD: all 6 jobs), before the measured scale
    dict(name='q8v5', cell='q8v5', model='qwen3_8b', a_name='q8v5', extra_epochs=1, mode='xla1', est_h=0.60),
    dict(name='ll8v5', cell='ll8v5', model='llama31_8b', a_name='ll8v5', extra_epochs=1, mode='xla1', est_h=0.65),
    dict(name='q14v5', cell='q14v5', model='qwen3_14b', a_name='q14v5', extra_epochs=1, mode='spmd', est_h=1.50),
    dict(name='q8v5x2', cell='q8v5', model='qwen3_8b', a_name='q8v5', extra_epochs=2, mode='xla1', est_h=0.89),
    dict(name='ll8v5x2', cell='ll8v5', model='llama31_8b', a_name='ll8v5', extra_epochs=2, mode='xla1', est_h=0.98),
    dict(name='q14v5x2', cell='q14v5', model='qwen3_14b', a_name='q14v5', extra_epochs=2, mode='spmd', est_h=1.90)]
if ENV('H16_RUNS'): RUNS = [r for r in RUNS if r['name'] in ENV('H16_RUNS').split(',')]
BASE_DEPTHS = [2, 4, 6, 8, 12, 16, 20, 24]
SEED = 20261211                # v20-H10 CFG seed
MAXTOK = 384                   # A max_len (no EOS appended)
BUCKETS = [int(x) for x in ENV('H16_BUCKETS', '64,96,128,160,192,256,320,384').split(',')]   # padded lengths (fixed shapes for XLA)
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32.0, 0.05
LR_LORA, LR_HEAD, WD = 5e-5, 5e-4, 0.01      # v20-H10 recipe
HEAD_DROP = 0.1
ACCUM = 6                      # micros per update (H10 accum 6, micro 3)
CHUNK_8B, CHUNK_8B_RETRY = 3, 2               # micros per forward chunk on one chip: 9 rows (H11: 15 rows did not fit, 9 rows peak 12.09 GB) / retry 6 rows
CHUNK_SP, CHUNK_SP_RETRY = 6, 3               # SPMD: 18 rows + 2 pad = 20 (5 per data group) / retry 9 rows + 3 pad, 2 chunks
TP = int(ENV('H13_TP', '2')); PAD_MULT_SP = 4
EVAL_BS = 16
TIME_LIMIT_H = float(ENV('H12_TIME_LIMIT_H', '8.3'))   # safety stop (min(8.3, TPU left - 0.3) at push time)
MAX_TRIES = 2
RAM_MIN_FREE_GB = float(ENV('H12_RAM_MIN_FREE_GB', '30'))
START_GAP_S = float(ENV('H12_START_GAP_S', '40'))
DISK_SPARE_GB = 8
RESULTS_H = 0.15
BACKFILL_H = 0.35              # design 4.1: a later one-chip job may fill idle chips while an SPMD item waits, if it ends <= latest running end + 0.35 h
FULL_K0_WAIT_S = 1200
FOLDS = ['f0', 'f1', 'f2', 'f3', 'f4', 'full']
INPUT = ENV('H12_INPUT', '/kaggle/input')
REQUIRE_XLA = ENV('H12_REQUIRE_XLA', '1') == '1'
MAX_MICROS = int(ENV('H16_MAX_MICROS', '0'))   # CPU test only: cut every phase to this many micros
N_TRAIN_ROWS = int(ENV('H12_QUICK_TRAIN', '0')) if QUICK else 0
N_EXTRA_ROWS = int(ENV('H16_QUICK_EXTRA', '0')) if QUICK else 0
assert BUCKETS[-1] >= MAXTOK
KW = ENV('H12_WORKING', '/kaggle/working')
OUT = KW + '/ntl_h16_tpu'; os.makedirs(OUT, exist_ok=True)               # per job: job_<f>.json / .npz, k0_*.json; per run oof.npz; logs
WSTAGE = KW + '/ntl_h16_weights'; os.makedirs(WSTAGE, exist_ok=True)     # A format (= the public file set) <run>/<cell>_f0..f4, <cell>
WORK = ENV('H12_WORK', '') or (next(p for p in ('/kaggle/temp', '/tmp') if os.path.isdir(p)) + '/ntl_h16_tpu'); os.makedirs(WORK, exist_ok=True)
CHIPS = sorted(glob.glob('/dev/accel[0-9]*')) or sorted(p for p in glob.glob('/dev/vfio/[0-9]*'))
print('transformers', transformers.__version__, '| torch', torch.__version__, '| TPU chips seen:', len(CHIPS), CHIPS, '| TPU type env:', os.environ.get('TPU_ACCELERATOR_TYPE', '?'),
      '| QUICK', QUICK, '| TIME_LIMIT_H', TIME_LIMIT_H, '| runs', [r['name'] for r in RUNS], '| K0', {c: _k0(c) for c in ('q8v5', 'll8v5', 'q14v5')})
def du_gb(p): return sum(os.path.getsize(f) for f in glob.glob(p + '/**/*', recursive=True) if os.path.isfile(f)) / 1e9

# ---- data: competition (B0 folds) + the extra rows (5,004, = v20-H10 / H14 / H15) + the public honest B0 OOF of each cell ----
CANDIDATES = [pathlib.Path(INPUT + '/competitions/name-that-llm'), pathlib.Path(INPUT + '/name-that-llm'), pathlib.Path('.')]
DATA_DIR = next(p for p in CANDIDATES if (p / 'train.csv').exists())
train = pd.read_csv(DATA_DIR / 'train.csv', dtype={'id': str})
train['text'] = train.text.fillna('')                     # no text cleaning: A tokenizes the raw text
CLASSES = sorted(train.model.unique()); C2I = {c: i for i, c in enumerate(CLASSES)}; NC = len(CLASSES)
A_LABELS = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash',
            'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max']
assert CLASSES == A_LABELS, 'class order != A LABELS (the heads would be permuted)'
def one(pattern, what):
    hits = sorted(glob.glob(INPUT + '/**/' + pattern, recursive=True)); assert hits, 'attach %s (%s)' % (what, pattern); return hits[0]
FB = pd.read_csv(one('fold_B0.csv', 'blkbeansoymilk/ntl-v20h16-data'), dtype={'id': str}); _fmap = dict(zip(FB.id, FB.fold))
assert set(_fmap) == set(train.id), 'fold_B0.csv ids != train ids'
if N_TRAIN_ROWS: train = train.groupby(train.id.map(_fmap), group_keys=False).head(max(1, N_TRAIN_ROWS // 5)).reset_index(drop=True)
y = train.model.map(C2I).values; n_tr = len(train); FOLD = train.id.map(_fmap).values.astype(int)
print('B0 folds:', np.bincount(FOLD).tolist())
EX = pd.read_parquet(one('rows_nq8_p0.parquet', 'blkbeansoymilk/ntl-v20h16-data'), columns=['text', 'model', 'prompt_group'])
assert EX.model.isin(set(CLASSES)).all() and len(set(EX.text) & set(train.text)) == 0
if N_EXTRA_ROWS: EX = EX[EX.prompt_group.isin(EX.groupby('model').prompt_group.first())].groupby('model', group_keys=False).head(max(1, N_EXTRA_ROWS // 18)).reset_index(drop=True)   # CPU test: a few multi-row groups per class
print('extra rows %d | prompt groups %d | per class min %d max %d' % (len(EX), EX.prompt_group.nunique(), EX.model.value_counts().min(), EX.model.value_counts().max()))
PO = np.load(one('pub_oof_B0.npz', 'blkbeansoymilk/ntl-v20h16-data'))
assert list(PO['labels']) == A_LABELS
_pos = {s: i for i, s in enumerate(PO['ids'].astype(str))}; _ix = np.array([_pos[s] for s in train.id.values])
for cell in ('q8v5', 'll8v5', 'q14v5'):
    lp = PO['lp_' + cell][_ix].astype(np.float32); np.save(WORK + '/pub_%s.npy' % cell, lp)
    bap = float(np.mean([np.mean(lp[y == q].argmax(1) == q) for q in np.unique(y)]))
    print('public %s B0 OOF: plain BA %.4f on %d rows (fold 0 %.4f)' % (cell, bap, n_tr, float(np.mean([np.mean(lp[(y == q) & (FOLD == 0)].argmax(1) == q) for q in np.unique(y[FOLD == 0])]))))
# public adapters (dhruvtibarewal/nlm-l24-adapters-v5): <cell>_f0..f4 and <cell>
PUBDIR = {}
for cell in ('q8v5', 'll8v5', 'q14v5'):
    for f in FOLDS:
        nm = cell if f == 'full' else cell + '_' + f
        ov = ENV('H16_PUB_' + nm, '')
        PUBDIR[(cell, f)] = ov or os.path.dirname(one(nm + '/heads.pt', 'dhruvtibarewal/nlm-l24-adapters-v5'))
print('public adapters:', {('%s:%s' % k): v for k, v in PUBDIR.items() if k[1] in ('f0', 'full')})

# ---- groups: competition by prompt_id; extra by prompt_group (H10 micro_batches) ----
TEXTS = train.text.tolist() + EX.text.astype(str).tolist()
YALL = np.concatenate([y, EX.model.map(C2I).values]).astype(np.int64)
FOLD_ALL = np.concatenate([FOLD, -np.ones(len(EX), dtype=int)])
_keys = ['c' + str(v) for v in train.prompt_id.values] + ['p' + str(v) for v in EX.prompt_group.values]
_codes = {k_: i for i, k_ in enumerate(pd.unique(np.array(_keys)))}
GRP_ALL = np.array([_codes[k_] for k_ in _keys], dtype=np.int64)
os.makedirs(WORK + '/models', exist_ok=True); os.makedirs(WORK + '/logs', exist_ok=True); os.makedirs(WORK + '/runs', exist_ok=True)
CFG = dict(WORK=WORK, NC=NC, BUCKETS=BUCKETS, LORA_R=LORA_R, LORA_ALPHA=LORA_ALPHA, LORA_DROPOUT=LORA_DROPOUT, LR_LORA=LR_LORA, LR_HEAD=LR_HEAD, WD=WD,
           HEAD_DROP=HEAD_DROP, ACCUM=ACCUM, EVAL_BS=EVAL_BS, SEED=SEED, DEADLINE=T0 + TIME_LIMIT_H * 3600, REQUIRE_XLA=REQUIRE_XLA, WSTAGE=WSTAGE,
           CLASSES=CLASSES, OUT=OUT, QUICK=QUICK, MAX_MICROS=MAX_MICROS, FULL_K0_WAIT_S=FULL_K0_WAIT_S if not QUICK else 60)
if ENV('H12_LORA_DROPOUT'): CFG['LORA_DROPOUT'] = float(ENV('H12_LORA_DROPOUT'))   # CPU equivalence test only
if ENV('H16_HEAD_DROP'): CFG['HEAD_DROP'] = float(ENV('H16_HEAD_DROP'))
json.dump(CFG, open(WORK + '/cfg.json', 'w'))
for rd in RUNS:
    sp = rd['mode'] == 'spmd'; k0 = _k0(rd['cell'])
    json.dump(dict(MODEL=rd['model'], CELL=rd['cell'], A_NAME=rd['a_name'], EXTRA_EPOCHS=rd['extra_epochs'], TP=TP if sp else 1, PAD_MULT=PAD_MULT_SP if sp else 1,
                   CHUNK_MICROS=CHUNK_SP if sp else CHUNK_8B, CHUNK_MICROS_RETRY=CHUNK_SP_RETRY if sp else CHUNK_8B_RETRY, K0_COS=k0[0], K0_ARG=k0[1],
                   SEED_ADD=0 if rd['extra_epochs'] == 1 else 100, PUB={f: PUBDIR[(rd['cell'], f)] for f in FOLDS}), open('%s/runs/%s.json' % (WORK, rd['name']), 'w'))

# ---- model preparation (v20-H13 way): only the shards with layers 0..keep-1 + embeddings (+ final norm if used) to the temp disk, index pruned ----
from transformers import AutoTokenizer, AutoConfig
sys.path.insert(0, os.getcwd())
def find_kaggle_model(parts):
    hits = [os.path.dirname(c) for c in sorted(glob.glob(INPUT + '/**/config.json', recursive=True)) if all(p_ in c.lower() for p_ in parts)]
    return hits[0] if hits else None

def prep_model(name):
    spec = MODELS[name]; dl = WORK + '/hf_' + name; path = None; repo = None; END = int(spec['keep'])
    def needed(k):
        m_ = re.search(r'layers\.(\d+)\.', k)
        if m_: return int(m_.group(1)) < END
        return ('embed_tokens' in k) or (spec['final_norm'] and re.search(r'(^|\.)norm\.weight$', k) is not None)
    src = ENV('H12_MODEL_PATH_' + name, '') or find_kaggle_model(spec['kaggle_parts'])
    if src:
        t_ = time.time(); ixp = os.path.join(src, 'model.safetensors.index.json')
        if os.path.exists(ixp):
            ix = json.load(open(ixp)); wm = {k: v for k, v in ix['weight_map'].items() if needed(k)}; files = sorted(set(wm.values()))
        else:
            wm = None; files = [f for f in os.listdir(src) if f.endswith('.safetensors')]
        need_gb = sum(os.path.getsize(os.path.join(src, f)) for f in files) / 1e9
        free_gb = shutil.disk_usage(WORK).free / 1e9
        if src.startswith(INPUT) and free_gb > need_gb + DISK_SPARE_GB:     # R30': one sequential copy to the temp disk
            os.makedirs(dl, exist_ok=True)
            for f in os.listdir(src):
                if os.path.isfile(os.path.join(src, f)) and not f.endswith('.safetensors') and f != 'model.safetensors.index.json': shutil.copy(os.path.join(src, f), dl)
            for f in files: shutil.copy(os.path.join(src, f), os.path.join(dl, f))
            if wm is not None: json.dump(dict(metadata=ix.get('metadata', {}), weight_map=wm), open(os.path.join(dl, 'model.safetensors.index.json'), 'w'))
            path = dl
        else:
            path = src; print('!!! %s: disk free %.1f GB < %.1f + %d GB -> read from the input mount (slower start)' % (name, free_gb, need_gb, DISK_SPARE_GB), flush=True)
        repo = 'kaggle:' + src
        print('base %s from %s -> %s: %d shard(s), %.1f GB (%.0f s)' % (name, src, path, len(files), need_gb, time.time() - t_), flush=True)
    else:
        from huggingface_hub import snapshot_download, hf_hub_download
        for r in spec['repos']:
            try:
                ixf = hf_hub_download(r, 'model.safetensors.index.json', local_dir=dl); ix = json.load(open(ixf)); wm = {k: v for k, v in ix['weight_map'].items() if needed(k)}
                path = snapshot_download(r, local_dir=dl, allow_patterns=['*.json', '*.model', '*.txt', '*.py', '*.jinja', '*.tiktoken'] + sorted(set(wm.values())))
                json.dump(dict(metadata=ix.get('metadata', {}), weight_map=wm), open(os.path.join(dl, 'model.safetensors.index.json'), 'w')); repo = r; break
            except Exception as e: print('HF', r, str(e)[:150], flush=True)
    if path is None or not glob.glob(path + '/*.safetensors'): raise RuntimeError('no weights')
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True); tc = cfg.text_config if hasattr(cfg, 'text_config') else cfg
    EOS = tok.eos_token_id
    PAD = tok.pad_token_id if tok.pad_token_id is not None else EOS     # A: pad_token or eos
    L_ALL = int(tc.num_hidden_layers); D = int(tc.hidden_size); START = END
    if BASE_DEPTHS[-1] != END: raise RuntimeError('%s: depths %s for END %d' % (name, BASE_DEPTHS, END))
    if spec['a_keep'] != END: assert not spec['final_norm'] and spec['a_keep'] > max(BASE_DEPTHS)
    ids = []
    for s0 in range(0, len(TEXTS), 20000):   # = A l24_predict: tok(list(tx), truncation=True, max_length=max_len) (add_special_tokens default, no EOS)
        ids += tok(TEXTS[s0:s0 + 20000], truncation=True, max_length=MAXTOK)['input_ids']
    LEN = np.array([max(1, len(x)) for x in ids], dtype=np.int64); OFF = np.concatenate([[0], np.cumsum(LEN)[:-1]]).astype(np.int64)
    ids = [x if len(x) else [PAD] for x in ids]
    np.savez(WORK + '/meta_%s.npz' % name, ids=np.concatenate([np.asarray(x, dtype=np.int32) for x in ids]), LEN=LEN, OFF=OFF, YALL=YALL, FOLD=FOLD_ALL, GRP=GRP_ALL)
    mc = dict(NAME=name, MODEL_PATH=path, REPO=repo, D=D, START=START, END=END, L_ALL=L_ALL, PAD=int(PAD), EOS=None if EOS is None else int(EOS),
              BOS=None if tok.bos_token_id is None else int(tok.bos_token_id), DEPTHS=BASE_DEPTHS, DROP_FIRST=True, FINAL_NORM=bool(spec['final_norm']),
              A_KEEP=int(spec['a_keep']), FIRST_TOKEN_IS_BOS=bool(tok.bos_token_id is not None and all(x[0] == tok.bos_token_id for x in ids[:50])))
    json.dump(mc, open(WORK + '/models/%s.json' % name, 'w'))
    stage('READY %s %s | layers %d (keep %d, A keep %d) | hidden %d | depths %s | final norm %s | first token BOS %s | tokens %.2fM (max %d) | at the limit %.2f %% | weights %.1f GB' % (
        name, repo, L_ALL, END, mc['A_KEEP'], D, BASE_DEPTHS, mc['FINAL_NORM'], mc['FIRST_TOKEN_IS_BOS'], LEN.sum() / 1e6, MAXTOK, 100.0 * (LEN >= MAXTOK).mean(), du_gb(path) if path == dl else 0.0))
    return mc
print('competition %d + extra %d passages | runs %s | jobs per run %s' % (n_tr, len(EX), [r['name'] for r in RUNS], FOLDS))
