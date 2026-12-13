"""v21-H66 R80 CPU dry-run of probe_cardia.py (no GPU, no real CARDIA files):
tiny random Qwen3 (36 layers, hidden 32) + Qwen tokenizer, 5 fake fold adapters in PEFT naming (q/k/v/o/gate/up/down, r 4, alpha 8),
fake head_fold{k}.pt (norm_abs/head_abs/norm_rel/head_rel), label_classes.json in a shuffled order, and fake PUBLIC oof_features
made with the MERGED-weight reference path (W + scale*B@A) by the row's true fold adapter, variant mean_nobos_post. Checks:
  T1 probe_cardia.py exit 0 + '== H66 PROBE DONE 20/20'; T2 G1 picks mean_nobos_post, cos >= 0.999 (hook path == merged path);
  T3 fold rule 'cos' recovers the true folds 100 %, prompt-disjoint; T4 oof_abs == merged-path head(abs) of the true fold (|d| < 1e-3);
  T5 label permutation applied (oof_abs column order = LABELS).
    out/venv_torch/venv/bin/python -I analysis_v21/H66_cardiaabs/dryrun_h66.py > analysis_v21/H66_cardiaabs/logs/dryrun_h66.log 2>&1
"""
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from safetensors.torch import save_file
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0]]
torch.manual_seed(0); np.random.seed(0)
TMP = Path(tempfile.mkdtemp(prefix='h66dry_', dir=os.environ.get('H66_TMP', None)))
LABELS = ['claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5',
 'gemini-3.1-pro-preview','gemini-3.6-flash','gemini-3.7-flash','gemini-3.8-flash','glm-5.3','glm-5.3-flash',
 'gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','kimi-k3','qwen3.8-max']
from transformers import Qwen3Config, AutoModel, AutoTokenizer
tokdir = ROOT / 'out/v12/H4/cpu_check/tiny_qwen3'
tok = AutoTokenizer.from_pretrained(tokdir)
cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=36, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=8, max_position_embeddings=1024, tie_word_embeddings=False)
M = TMP / 'base'; base = AutoModel.from_config(cfg).eval(); base.save_pretrained(M); tok.save_pretrained(M)
# data: 90 rows = 5 prompts x 18 labels (one row per label per prompt), fold = prompt index
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv').head(400)
rows = []
for pi in range(5):
    for li, l in enumerate(LABELS):
        rows.append(dict(id=f'r{pi}_{li}', prompt_id=f'p{pi}', text=str(tr.text.iloc[pi * 18 + li])[:300], model=l))
D = TMP / 'data'; D.mkdir(); pd.DataFrame(rows).to_csv(D / 'train.csv', index=False)
N = len(rows); true_fold = np.repeat(np.arange(5), 18)
SRC = TMP / 'src' / 'cardia_qwen3_lora_out'; SRC.mkdir(parents=True)
lab_c = list(np.random.RandomState(1).permutation(LABELS)); json.dump(lab_c, open(SRC / 'label_classes.json', 'w'))
tg = ['q_proj', 'k_proj', 'v_proj', 'o_proj']; tm = ['gate_proj', 'up_proj', 'down_proj']
ADS = []
for k in range(5):
    d = SRC / f'fold_{k}' / 'adapter'; d.mkdir(parents=True); sd = {}
    for li in range(36):
        for nm in tg + tm:
            mod = base.layers[li].self_attn if nm in tg else base.layers[li].mlp; W = getattr(mod, nm).weight
            pre = f'base_model.model.model.layers.{li}.{"self_attn" if nm in tg else "mlp"}.{nm}'
            sd[pre + '.lora_A.weight'] = torch.randn(4, W.shape[1]) * 0.3; sd[pre + '.lora_B.weight'] = torch.randn(W.shape[0], 4) * 0.3
    save_file(sd, d / 'adapter_model.safetensors')
    json.dump({'r': 4, 'lora_alpha': 8, 'peft_type': 'LORA', 'base_model_name_or_path': 'Qwen/Qwen3-8B'}, open(d / 'adapter_config.json', 'w')); ADS.append(sd)
    hd = 32 * 3
    torch.save({'norm_abs': {'weight': torch.rand(hd) + 0.5, 'bias': torch.randn(hd) * 0.1}, 'head_abs': {'weight': torch.randn(18, hd), 'bias': torch.randn(18)},
                'norm_rel': {'weight': torch.rand(hd) + 0.5, 'bias': torch.randn(hd) * 0.1}, 'head_rel': {'weight': torch.randn(18, hd), 'bias': torch.randn(18)}},
               SRC / f'head_fold{k}.pt')
# reference: merged weights, mean_nobos pooling, depth 36 = final normed hidden state
enc = [tok(t, add_special_tokens=True, truncation=True, max_length=512)['input_ids'] for t in pd.DataFrame(rows).text]
def ref_feat(k, j):
    m = AutoModel.from_pretrained(M, dtype=torch.float32).eval(); mods = dict(m.named_modules())
    for key, A_ in ADS[k].items():
        if '.lora_A.' not in key: continue
        nm = key.replace('base_model.model.', '', 1).split('.lora_A.')[0][6:]
        mods[nm].weight.data += 2.0 * ADS[k][key.replace('.lora_A.', '.lora_B.')] @ A_
    return m
PUB = np.zeros((N, 96), np.float32); REFABS = np.zeros((N, 18), np.float32)
with torch.no_grad():
    for k in range(5):
        m = ref_feat(k, None); H = torch.load(SRC / f'head_fold{k}.pt', weights_only=True)
        for j in np.where(true_fold == k)[0]:
            ids = torch.tensor([enc[j]]); hs = m(input_ids=ids, output_hidden_states=True).hidden_states
            f = torch.cat([hs[d][0, 1:].mean(0) for d in (18, 27, 36)]); PUB[j] = f.numpy(); f = f.half().float()   # probe stores features fp16 (by design)
            z = torch.nn.functional.layer_norm(f, (96,), H['norm_abs']['weight'], H['norm_abs']['bias']) @ H['head_abs']['weight'].T + H['head_abs']['bias']
            REFABS[j] = torch.log_softmax(z, -1).numpy()[[lab_c.index(l) for l in LABELS]]
np.save(SRC / 'oof_features.npy', PUB)
OUT = TMP / 'out'
t = time.time()
r = subprocess.run([sys.executable, '-I', '-u', str(HERE / 'probe_cardia.py'), '--src', str(TMP / 'src'), '--model_path', str(M), '--data', str(D),
                    '--out', str(OUT), '--t0', str(time.time()), '--stop_h', '1', '--bs', '4', '--device', 'cpu', '--load', 'fp32'],
                   capture_output=True, text=True)
print(r.stdout[-4000:]); print(r.stderr[-3000:])
ok = {}
ok['T1 exit0+20/20'] = r.returncode == 0 and '== H66 PROBE DONE 20/20' in r.stdout
z = np.load(OUT / 'cardia_oof_lp.npz'); st = json.loads(str(z['stats']))
ok['T2 G1 variant mean_nobos_post cos>=0.999'] = st['variant'] == 'mean_nobos_post' and st['G1_median_cos'] >= 0.999
ok['T3 folds recovered, prompt-disjoint'] = st['fold_rule'] == 'cos' and bool((z['fold'] == true_fold[z['rows']]).all()) and st['prompt_disjoint']
dmax = float(np.abs(z['oof_abs'] - REFABS[z['rows']]).max()); sc = float(np.abs(REFABS).max())
ok[f'T4 oof_abs == merged ref (max |d| {dmax:.2e}, scale {sc:.1f}, rel {dmax/sc:.1e} < 1e-3; fp16 feature storage ulp)'] = dmax / sc < 1e-3 and (z['oof_abs'].argmax(1) == REFABS[z['rows']].argmax(1)).all()
ok['T5 labels order'] = list(z['labels']) == LABELS and lab_c != LABELS
print('stats', json.dumps({k: v for k, v in st.items() if k != 'mid_checks'}))
for k, v in ok.items(): print(('PASS ' if v else 'FAIL ') + k)
print(f'== H66 DRYRUN {"PASS" if all(ok.values()) else "FAIL"} ({time.time() - t:.0f}s probe, tmp {TMP})')
import shutil; shutil.rmtree(TMP, ignore_errors=True)
sys.exit(0 if all(ok.values()) else 1)
