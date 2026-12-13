"""v21-H61 R80 CPU dry run of the built notebook (kernel_p0/*.ipynb), end to end, on the server:
fake /kaggle (scratch root) with the REAL competition train.csv, the REAL siddhant code bytes (atlas_member2.py, atl_ref16_14g.npz)
and the REAL atl14_stage1.safetensors (all sha256 checked by the notebook as on Kaggle), and a tiny random Qwen3 (hidden 64, 4 layers,
untied head, real Qwen3 tokenizer) under .../qwen-3/transformers/14b-base/1. Replacements (only these):
  /kaggle/ → root; EXPECT_CFG → tiny cfg; NGPU_MIN → 0; STATE_RUN → a tiny state with the real key names/shapes for the tiny model;
  SCRIPT_RUN → a copy of atlas_member2.py with `.pin_memory()` removed (CPU torch has no pinned memory); time.sleep(15) → 1;
  ARGS + '--dtype bf16 --max_len 48' and in the CPU copy 'bf16' → float32 (this ARM CPU has no fp16/bf16 GEMM: fp16 > 3 min for 64 passes; speed only).
mode gatefail: real reference → gate FAIL → kill path.  mode pass: GATE_TOL → 1e9 → full scoring path.
  PYTHONPATH=<scratch>/pylib out/venv_torch/venv/bin/python analysis_v21/H61_atlas14/dryrun_h61.py <ipynb> <root> gatefail|pass"""
import json, os, shutil, sys
from pathlib import Path
import numpy as np

nbp, root, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
ROOT = Path(__file__).resolve().parents[2]
SIDD = ROOT / 'out/v21/H35/ext/sidd_code'
if root.exists(): shutil.rmtree(root)
inp = root / 'input'; (inp / 'competitions/name-that-llm').mkdir(parents=True)
(inp / 'competitions/name-that-llm/train.csv').symlink_to(ROOT / 'data/name-that-llm/train.csv')
cd = inp / 'datasets/siddhantrajhans/name-that-llm-pipeline-code'; cd.mkdir(parents=True)
for f in ('atlas_member2.py', 'atl_ref16_14g.npz', 'atl_fusion_avg14g_s1set4_t4.json'):
    shutil.copy(SIDD / f, cd / f)
wd = inp / 'datasets/siddhantrajhans/name-that-llm-pipeline-weights'; wd.mkdir(parents=True)
(wd / 'atl14_stage1.safetensors').symlink_to(ROOT / 'out/v21/H61/dl/atl14_stage1.safetensors')
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from safetensors.torch import save_file
md = inp / 'models/qwen-lm/qwen-3/transformers/14b-base/1'; md.mkdir(parents=True)
cfg = Qwen3Config(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16, intermediate_size=128,
                  vocab_size=151936, tie_word_embeddings=False, max_position_embeddings=1024)
torch.manual_seed(0); Qwen3ForCausalLM(cfg).to(torch.float16).save_pretrained(md)
for f in ('tokenizer.json', 'tokenizer_config.json'):
    shutil.copy(ROOT / 'out/v12/H4/cpu_check/tiny_qwen3' / f, md / f)
g = torch.Generator().manual_seed(1); sd = {'control': torch.randn(18, 1, 64, generator=g) * 0.02}
kv = 2 * 16
for i in range(4):
    for p, o in (('q_proj', 64), ('k_proj', kv), ('v_proj', kv), ('o_proj', 64)):
        sd[f'lm.model.layers.{i}.self_attn.{p}.a'] = torch.randn(16, 64, generator=g) * 0.05
        sd[f'lm.model.layers.{i}.self_attn.{p}.b'] = torch.randn(18, o, 16, generator=g) * 0.05
TS = root / 'tiny_state.safetensors'; save_file(sd, str(TS))
PS = root / 'atlas_member2_cpu.py'
s = (SIDD / 'atlas_member2.py').read_text(); n = s.count('.pin_memory()'); assert s.count("'bf16': torch.bfloat16}") == 1
PS.write_text(s.replace('.pin_memory()', '').replace("'bf16': torch.bfloat16}", "'bf16': torch.float32}"))
print('fake input ready; pin_memory removed', n)
nb = json.loads(nbp.read_text()); src = ''.join(nb['cells'][0]['source'])
assert nb['metadata']['kaggle'] == {'accelerator': 'nvidiaTeslaT4', 'isInternetEnabled': False, 'language': 'python', 'sourceType': 'notebook', 'isGpuEnabled': True}
rep = [('/kaggle/', str(root) + '/'),
       ("EXPECT_CFG = dict(hidden_size=5120, num_hidden_layers=40, num_key_value_heads=8, tie_word_embeddings=False)",
        "EXPECT_CFG = dict(hidden_size=64, num_hidden_layers=4, num_key_value_heads=2, tie_word_embeddings=False)"),
       ('NGPU_MIN = 2', 'NGPU_MIN = 0'),
       ('SCRIPT_RUN, STATE_RUN = SCRIPT, STATE', f'SCRIPT_RUN, STATE_RUN = {str(PS)!r}, {str(TS)!r}'),
       ('time.sleep(15)', 'time.sleep(1)'),
       ("ARGS = '--emb_cpu --bs 8 --lchunk 16'.split()", "ARGS = '--emb_cpu --bs 8 --lchunk 16 --dtype bf16 --max_len 48'.split()")]
if mode == 'pass':
    rep.append(('GATE_TOL, GATE_TOL_AUTHOR = 0.01, 0.05', 'GATE_TOL, GATE_TOL_AUTHOR = 1e9, 1e9'))
for a, b in rep:
    assert src.count(a) >= 1, a; src = src.replace(a, b)
gl = {'__name__': '__main__'}
exec(compile(src, 'h61', 'exec'), gl)
outd = root / 'working/h61'
S = json.loads((outd / 'summary.json').read_text()); print('summary', json.dumps({k: v for k, v in S.items() if k != 'atlas_tail'}))
log = (outd / 'notebook.log').read_text()
if mode == 'gatefail':
    assert 'H61 P0 FAIL gate FAIL' in log and S['killed'] == 'gate' and S['gate']['verdict'] == 'FAIL', log[-800:]
else:
    assert '== H61 P0 DONE gate PASS rc 0' in log and S['scored_gem'] == [624, 624] and 'error' not in S, log[-800:]
    v = np.load(outd / 'gem.npy'); assert v.shape == (624, 4) and np.isfinite(v).all()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import judge_h61  # noqa: E402
    X = judge_h61.read_kernel(outd); print('read_kernel', X.shape, int(np.isfinite(X).all(1).sum()))
print('DRYRUN OK', mode)
