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
from sklearn.metrics import balanced_accuracy_score
import torch, transformers                 # the CPU side only: the main process never touches the TPU (the workers own the chips)

# ---- knobs (v20-H13 TPU3: the q14v5 cell = Qwen3-14B-Base first 24 / 40 layers, from the base. The model does not fit one chip (bf16 17.4 GB):
#      ONE process, torch_xla SPMD mesh (4 data x 2 model) over the 8 chips (ntl_spmd.py). Stage 1 once (TPU2 math: 8 slices x 15 rows), then the
#      6 stage-2 jobs one after the other. Runs: q14v5 -> q14v5e2 (q14v5 stage 1 continued, if >= 2 h left). Data = TPU2 (Open Pool v20, 155,836 rows).
#      A's l24 format (A q14v5 line: keep 27 -> the depths 2..24 never see the final norm = our END 24 + final norm off).
#      Design analysis_v20/H13_tpu3/design.md; base code v20-H12 TPU2) ----
ENV = os.environ.get
QUICK = ENV('H12_QUICK', '0') == '1'   # True = a few minutes on a small pool, only to check that everything runs
MODELS = {'qwen3_14b': dict(repos=['Qwen/Qwen3-14B-Base'], kaggle_parts=('/qwen-3/', '/14b-base/'), keep=24, n_train=0, final_norm=False, eos=False, drop_first=True, a_keep=27)}
# A's line (Av20c cell 26): q14v5 = keep 27, LAYERS, max_len 384, no eos_id, no no_final_norm -> hs[2..24] are raw layer outputs (the norm only touches hs[27])
RUNS = [dict(name='q14v5', model='qwen3_14b', a_name='q14v5', init='', epochs=1.0, lr_mult=2.0, min_left_h=0.0, max_epochs=1.0, min_epochs=0.0, seed_add=0),
        dict(name='q14v5e2', model='qwen3_14b', a_name='q14v5e2', init='q14v5', epochs=None, lr_mult=1.0, min_left_h=2.0, max_epochs=2.0, min_epochs=0.3, seed_add=100)]
# lr_mult: global batch 8 slices x 15 = 120 (= TPU2) -> stage-1 lr x 2 (q14v5e2: a continuation, x 1). Stage 2 = the recipe x LR2_SCALE (= TPU2)
BASE_DEPTHS = [2, 4, 6, 8, 12, 16, 20, 24]   # A q14v5 LAYERS (= q8v5)
SEED = 42
MAXTOK = int(ENV('H13_MAXTOK', '384'))   # A q14v5 max_len (no EOS appended: A's q14v5 spec has no eos_id)
BUCKETS = [int(x) for x in ENV('H13_BUCKETS', '64,96,128,160,192,256,320,384').split(',')]   # padded lengths (fixed shapes for XLA); the last one must be >= MAXTOK
POOL_PER_CLASS = None          # None = every row of pool_h12.parquet (the cl6 recipe: the whole pool_sample); a number = closest-first cap per class
BS = 15                        # passages per slice (stage 1: 8 slices = global 120 as TPU2) / per stage-2 step = 5 same-prompt groups of 3
S1_SLICES = 8                  # = TPU2's 8 ranks
TP = int(ENV('H13_TP', '2'))   # model axis of the SPMD mesh (q14v5: 2 chips per copy)
PAD_MULT = 4                   # every batch padded (weight-0 rows) to a multiple of the data axis (8 chips / 2 = 4); same on every backend
EVAL_BS = 16
BS_RETRY = 9                   # the second try (stage 1 slices of 9 = global 72, 18 rows per data group) after a crash, e.g. out of chip memory
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32.0, 0.05
LR_LORA, LR_TOP, LR_HEAD = 1e-4, 5e-5, 1e-3      # stage 1; stage 2 = x LR2_SCALE (LR_TOP unused: no fully trained layer)
LR2_SCALE = 0.5
WD = 0.01                      # heads; LoRA: 0
WARMUP, MIN_LR_RATIO, GRAD_CLIP = 0.10, 0.10, 1.0
EPOCHS1, EPOCHS2 = 1.0, 2.0    # stage 1 = the pool only; stage 2 = the competition passages of the training folds only
CENTRED_W = 1.0
CW_CAP = 5.0
N_EVAL1 = 4                    # stage-1 evaluations on every competition row (stage 2: at its end, held-out fold)
GUARD_FROM, GUARD_TO = 600, 1200  # (stage 2 jobs never reach it: stage 1 is not run in ntl_tpu.py)
DP_GUARD_FROM, DP_GUARD_TO = 120, 300   # data-parallel stage 1: >= 5 new compilations (max over ranks) between these steps stop the run
TIME_LIMIT_H = float(ENV('H12_TIME_LIMIT_H', '8.3'))   # safety stop (min(8.3, TPU left - 0.3) at push time)
MAX_TRIES = 2
RAM_MIN_FREE_GB = float(ENV('H12_RAM_MIN_FREE_GB', '45'))
START_GAP_S = float(ENV('H12_START_GAP_S', '45'))
DISK_MIN_FREE_GB = 10
DISK_WAIT_MIN = 20
FOLDS = ['f0', 'f1', 'f2', 'f3', 'f4', 'full']
RESULTS_H = 0.15               # kept free at the end for the results cell
SPMD_BACKEND = ENV('H13_BACKEND', 'spmd')   # spmd (TPU) | cpu (CPU test: plain torch, no split) | xla1
if ENV('H12_QUICK_RUNS'): RUNS = [r for r in RUNS if r['name'] in ENV('H12_QUICK_RUNS').split(',')]   # CPU checks only
N_WORKERS = None               # None = all TPU chips found
INPUT = ENV('H12_INPUT', '/kaggle/input')
POOL_GLOB = INPUT + '/**/pool_h12.parquet'
FOLD_GLOB = INPUT + '/**/fold_B0.csv'
REQUIRE_XLA = ENV('H12_REQUIRE_XLA', '1') == '1'
if QUICK:
    POOL_PER_CLASS = int(ENV('H12_QUICK_POOL', '60')); EPOCHS2 = float(ENV('H12_QUICK_EP2', '0.3')); GUARD_FROM, GUARD_TO = 10 ** 9, 10 ** 9
    DP_GUARD_FROM, DP_GUARD_TO = 10 ** 9, 10 ** 9
    N_TRAIN_ROWS = int(ENV('H12_QUICK_TRAIN', '0'))
else:
    N_TRAIN_ROWS = 0
assert BUCKETS[-1] >= MAXTOK
HOUSES = {'h_gemini': ['gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash'],
          'h_claude_glm': ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'glm-5.3', 'glm-5.3-flash'],
          'h_gpt_cn': ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max']}
KW = ENV('H12_WORKING', '/kaggle/working')
OUT = KW + '/ntl_h13_tpu'; os.makedirs(OUT, exist_ok=True)               # per-job results job_<f>.npz, oof.npz, logs
WSTAGE = KW + '/ntl_h13_weights'; os.makedirs(WSTAGE, exist_ok=True)     # A format folders q14v5_f0..f4, q14v5 (stage 2 only)
WORK = ENV('H12_WORK', '') or (next(p for p in ('/kaggle/temp', '/tmp') if os.path.isdir(p)) + '/ntl_h13_tpu'); os.makedirs(WORK, exist_ok=True)
BASES = WORK + '/base'; os.makedirs(BASES, exist_ok=True)                 # the cut base (temp disk only: A reads the full Kaggle model)
CHIPS = sorted(glob.glob('/dev/accel[0-9]*')) or sorted(p for p in glob.glob('/dev/vfio/[0-9]*'))
print('transformers', transformers.__version__, '| torch', torch.__version__, '| TPU chips seen:', len(CHIPS), CHIPS, '| TPU type env:', os.environ.get('TPU_ACCELERATOR_TYPE', '?'),
      '| QUICK', QUICK, '| TIME_LIMIT_H', TIME_LIMIT_H)

# ---- data: competition (B0 folds) + the H12 pool (Open Pool v20: every row without kb_proxy / train-prompt-regen / train-test text) ----
CANDIDATES = [pathlib.Path(INPUT + '/competitions/name-that-llm'), pathlib.Path(INPUT + '/name-that-llm'), pathlib.Path('.')]
DATA_DIR = next(p for p in CANDIDATES if (p / 'train.csv').exists())
train = pd.read_csv(DATA_DIR / 'train.csv', dtype={'id': str}); test = pd.read_csv(DATA_DIR / 'test.csv', dtype={'id': str})
train['text'] = train.text.fillna(''); test['text'] = test.text.fillna('')   # no text cleaning: A tokenizes the raw text
CLASSES = sorted(train.model.unique()); C2I = {c: i for i, c in enumerate(CLASSES)}; CSET = set(CLASSES); NC = len(CLASSES)
_fb = sorted(glob.glob(FOLD_GLOB, recursive=True)); assert _fb, 'attach blkbeansoymilk/ntl-v20h12-data (fold_B0.csv)'
FB = pd.read_csv(_fb[0], dtype={'id': str}); _fmap = dict(zip(FB.id, FB.fold))
assert set(_fmap) == set(train.id), 'fold_B0.csv ids != train ids'
if N_TRAIN_ROWS: train = train.groupby(train.id.map(_fmap), group_keys=False).head(max(1, N_TRAIN_ROWS // 5)).reset_index(drop=True)
y = train.model.map(C2I).values; n_tr = len(train)
FOLD = train.id.map(_fmap).values.astype(int)
print('B0 folds:', np.bincount(FOLD).tolist(), '| fold file', _fb[0])
H_NAMES = list(HOUSES); H_IDX = [[C2I[c] for c in HOUSES[h]] for h in H_NAMES]
assert sorted(i for ix in H_IDX for i in ix) == list(range(NC))
_cand = sorted(glob.glob(POOL_GLOB, recursive=True)); assert _cand, 'attach blkbeansoymilk/ntl-v20h12-data (pool_h12.parquet)'
P = pd.read_parquet(_cand[0], columns=['text', 'model', 'prompt_group', 'max_sim_train_prompt'])
n0 = len(P)
P = P[P.model.isin(CSET) & (P.text.astype(str).str.strip().str.len() > 0)]
P = P[~P.text.isin(set(train.text) | set(test.text))]
if POOL_PER_CLASS: P = P.sort_values('max_sim_train_prompt', ascending=False, kind='stable').groupby('model', group_keys=False).head(POOL_PER_CLASS)
P = P.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
print('pool:', _cand[0], '| rows %d -> used %d' % (n0, len(P)))
print(P.model.value_counts().reindex(CLASSES).to_string())

# ---- groups for the same-prompt batches: competition by prompt_id; pool by prompt_group ('solo:<key>' = its own group) ----
_pkey = 'p' + P.prompt_group.astype(str).values
_ckey = 'c' + train.prompt_id.astype(str).values
_codes = {k_: i for i, k_ in enumerate(pd.unique(np.concatenate([_ckey, _pkey])))}
GRP_ALL = np.array([_codes[k_] for k_ in np.concatenate([_ckey, _pkey])], dtype=np.int64)
_gs = pd.Series(_pkey).value_counts()
print('pool groups: %d for %d rows | groups of 1: %d (%.0f %%) | rows in groups of >= 2: %.0f %% | largest group %d' % (
    len(_gs), len(P), int((_gs == 1).sum()), 100.0 * (_gs == 1).mean(), 100.0 * _gs[_gs >= 2].sum() / len(P), int(_gs.max())))

# ---- model preparation: Kaggle model (= A's base bytes) copied to the temp disk -> tokenizer -> token ids -> the cut model (layers 0..23, bf16) ----
from transformers import AutoTokenizer, AutoConfig
sys.path.insert(0, os.getcwd())
TEXTS = train.text.tolist() + P.text.tolist()
YALL = np.concatenate([y, P.model.map(C2I).values]).astype(np.int64)
FOLD_ALL = np.concatenate([FOLD, -np.ones(len(P), dtype=int)])
NCOMP = n_tr; NPOOL = len(P)
os.makedirs(WORK + '/models', exist_ok=True); os.makedirs(WORK + '/logs', exist_ok=True)
CFG = dict(WORK=WORK, NC=NC, NCOMP=NCOMP, BUCKETS=BUCKETS, BS=BS, BS_RETRY=BS_RETRY, LORA_R=LORA_R, LORA_ALPHA=LORA_ALPHA, LORA_DROPOUT=LORA_DROPOUT,
           LR_LORA=LR_LORA, LR_TOP=LR_TOP, LR_HEAD=LR_HEAD, LR2_SCALE=LR2_SCALE, WD=WD, WARMUP=WARMUP, MIN_LR_RATIO=MIN_LR_RATIO, GRAD_CLIP=GRAD_CLIP,
           EPOCHS1=EPOCHS1, EPOCHS2=EPOCHS2, CENTRED_W=CENTRED_W, CW_CAP=CW_CAP, N_EVAL1=N_EVAL1, GUARD_FROM=GUARD_FROM, GUARD_TO=GUARD_TO,
           SEED=SEED, DEADLINE=T0 + TIME_LIMIT_H * 3600, REQUIRE_XLA=REQUIRE_XLA, H_IDX=H_IDX, WSTAGE=WSTAGE, CLASSES=CLASSES,
           OUT=OUT, QUICK=QUICK, DP_GUARD_FROM=DP_GUARD_FROM, DP_GUARD_TO=DP_GUARD_TO, S1_SLICES=S1_SLICES, TP=TP, PAD_MULT=PAD_MULT, EVAL_BS=EVAL_BS, FOLDS=FOLDS)
if ENV('H12_LORA_DROPOUT'): CFG['LORA_DROPOUT'] = float(ENV('H12_LORA_DROPOUT'))   # CPU equivalence test only (0: no dropout noise)
_first_eval = int(round(math.ceil(NPOOL / (S1_SLICES * BS)) * EPOCHS1 / N_EVAL1))
assert QUICK or DP_GUARD_TO < _first_eval, 'the recompilation guard window must end before the first stage-1 evaluation (%d)' % _first_eval
os.makedirs(WORK + '/runs', exist_ok=True); os.makedirs(WORK + '/stage1', exist_ok=True)
json.dump(CFG, open(WORK + '/cfg.json', 'w'))

def find_kaggle_model(parts):
    hits = [os.path.dirname(c) for c in sorted(glob.glob(INPUT + '/**/config.json', recursive=True)) if all(p_ in c.lower() for p_ in parts)]
    return hits[0] if hits else None

def prep_model(name):
    """Kaggle model (= A's base bytes): only the shards holding layers 0..keep-1 + the embeddings are copied to the temp disk (R30'), with an index
    pruned to those tensors -> load_base(path, keep) reads them directly (no cut copy). Then tokenizer -> token ids."""
    spec = MODELS[name]; dl = WORK + '/hf_' + name; path = None; repo = None; END = int(spec['keep'])
    src = ENV('H12_MODEL_PATH_' + name, '') or find_kaggle_model(spec['kaggle_parts'])
    def needed(k):
        m_ = re.search(r'layers\.(\d+)\.', k)
        return (int(m_.group(1)) < END) if m_ else ('embed_tokens' in k)
    if src:
        t_ = time.time(); os.makedirs(dl, exist_ok=True); ixp = os.path.join(src, 'model.safetensors.index.json')
        for f in os.listdir(src):
            if os.path.isfile(os.path.join(src, f)) and not f.endswith('.safetensors') and f != 'model.safetensors.index.json': shutil.copy(os.path.join(src, f), dl)
        if os.path.exists(ixp):
            ix = json.load(open(ixp)); wm = {k: v for k, v in ix['weight_map'].items() if needed(k)}
            files = sorted(set(wm.values()))
            for f in files: shutil.copy(os.path.join(src, f), os.path.join(dl, f))
            json.dump(dict(metadata=ix.get('metadata', {}), weight_map=wm), open(os.path.join(dl, 'model.safetensors.index.json'), 'w'))
        else:
            files = [f for f in os.listdir(src) if f.endswith('.safetensors')]
            for f in files: shutil.copy(os.path.join(src, f), os.path.join(dl, f))
        path = dl; repo = 'kaggle:' + src
        print('base from %s -> %s: %d shard(s) %s, %.1f GB (%.0f s)' % (src, path, len(files), files, du_gb(dl), time.time() - t_), flush=True)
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
    L_ALL = int(tc.num_hidden_layers); D = int(tc.hidden_size)
    START = END - spec['n_train']; assert 1 <= END <= L_ALL and START >= 1, (name, START, END)
    DEPTHS = list(BASE_DEPTHS)
    if DEPTHS[-1] != END: raise RuntimeError('%s: depths %s for END %d' % (name, DEPTHS, END))
    if spec.get('a_keep', END) != END: assert not spec['final_norm'] and spec['a_keep'] > max(DEPTHS), 'A keep %s: the depths must not see the final norm' % spec.get('a_keep')
    ids = []
    for s0 in range(0, len(TEXTS), 20000):   # = A l24_predict: tok(list(tx), truncation=True, max_length=max_len) (add_special_tokens default)
        ids += tok(TEXTS[s0:s0 + 20000], truncation=True, max_length=MAXTOK - (1 if spec['eos'] else 0))['input_ids']
    if spec['eos']: ids = [list(x) + [EOS] for x in ids]
    BOS = tok.bos_token_id
    DROP_FIRST = bool(spec['drop_first'])   # A: mask[:, 0] = 0 for every passage
    LEN = np.array([max(1, len(x)) for x in ids], dtype=np.int64); OFF = np.concatenate([[0], np.cumsum(LEN)[:-1]]).astype(np.int64)
    ids = [x if len(x) else [PAD] for x in ids]
    np.savez(WORK + '/meta_%s.npz' % name, ids=np.concatenate([np.asarray(x, dtype=np.int32) for x in ids]), LEN=LEN, OFF=OFF, YALL=YALL, FOLD=FOLD_ALL, GRP=GRP_ALL)
    del ids; gc.collect()
    mc = dict(NAME=name, MODEL_PATH=path, REPO=repo, D=D, START=START, END=END, L_ALL=L_ALL, PAD=int(PAD), EOS=None if EOS is None else int(EOS),
              BOS=None if BOS is None else int(BOS), DEPTHS=DEPTHS, DROP_FIRST=DROP_FIRST, FINAL_NORM=bool(spec['final_norm']), APPEND_EOS=bool(spec['eos']), OUT=OUT + '/' + name,
              A_KEEP=int(spec.get('a_keep', END)))
    os.makedirs(mc['OUT'], exist_ok=True)
    json.dump(mc, open(WORK + '/models/%s.json' % name, 'w'))
    stage('READY %s %s | layers %d | hidden %d | LoRA 0..%d | trained %d..%d | dropped %d..%d | depths %s | first token excluded %s | final norm %s (A keep %d) | tokens %.1fM (EOS %s, max %d) | passages at the limit %.2f %% | weights on disk %.1f GB' % (
        name, repo, L_ALL, D, START - 1, START, END - 1, END, L_ALL - 1, DEPTHS, DROP_FIRST, mc['FINAL_NORM'], mc['A_KEEP'], LEN.sum() / 1e6, spec['eos'], MAXTOK, 100.0 * (LEN >= MAXTOK).mean(),
        du_gb(path)))
    return mc
def du_gb(p): return sum(os.path.getsize(f) for f in glob.glob(p + '/**/*', recursive=True) if os.path.isfile(f)) / 1e9
print('pool %d + competition %d passages | models %s | runs %s | jobs per run %s' % (NPOOL, NCOMP, list(MODELS), [r['name'] for r in RUNS], FOLDS))

def ba(yt, yp): return float(balanced_accuracy_score(yt, yp)) if len(yt) else float('nan')
def decide(G, zero=False):
    pred = G.argmax(1)
    if not zero: return pred
    pg = np.exp(G - G.max(1, keepdims=True)); ph = np.stack([pg[:, ix].sum(1) for ix in H_IDX], 1); hp = ph.argmax(1); pred = pred.copy()
    for h, ix in enumerate(H_IDX):
        r = hp == h; ix = np.array(ix)
        if r.any(): pred[r] = ix[G[r][:, ix].argmax(1)]
    return pred
