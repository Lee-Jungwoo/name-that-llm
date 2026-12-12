"""v21-H35 R76: Kimi-K3 INT3 저장소 머리 ↔ siddhantrajhans kimi_reader.py 대조 (CPU, 가중치 본문 0바이트).

    .venv/bin/python -I analysis_v21/H35_kimi/r76_check.py out/v21/H35/ext/kimi_meta out/v21/H35/ext/sidd_code > analysis_v21/H35_kimi/logs/r76_check.log

보는 것(결과 전 문턱: 아래 A1 ~ A8이 모두 OK면 'R76 PASS', 하나라도 아니면 'R76 FAIL <항목>'):
 A1 조각 94개(model-000NN-of-00094.safetensors)가 8 instance에 빠짐없이, 겹침 없이 있음
 A2 머리 텐서 열쇠 합집합 == model.safetensors.index.json weight_map 열쇠, 파일 배정도 같음
 A3 텐서 dtype ⊂ kimi_reader DT {BF16, F16, F32, I32} (v21-H2 i32 · u32 교훈: 로더가 모르는 형이 있으면 KeyError)
 A4 config.json text_config에 Cfg가 읽는 열쇠가 모두 있음
 A5 kimi_reader가 W[pre + '...']로 부르는 이름이 저장소에 있음(층 종류별), 그리고 emb · norm · lm_head · 마지막 attn_res 이름
 A6 routed expert INT3 텐서 6종의 꼴이 unpack_int3 · dequant 식과 맞음(E, K/16·N/64·96 바이트 등), 모든 MoE 층에 있음
 A7 kimi_prefix.txt 특수 토큰 id(kimi_reader SPECIAL)가 tokenizer_config.json added_tokens와 같음
 A8 총 바이트 ≈ 1.19 TB(공개 설명), 판 기록(manifest sha256 · instance 판)
"""
import glob, json, os, re, sys
from collections import Counter, defaultdict

meta, code = sys.argv[1], sys.argv[2]
res, notes = {}, []
DT_OK = {'BF16', 'F16', 'F32', 'I32'}
PFX = 'language_model.model.'

# ---- A1 / A2 / A3
shards, keys, dtypes, shape = {}, {}, Counter(), {}
for d in sorted(glob.glob(os.path.join(meta, 'int3-t4-p*'))):
    for h in sorted(glob.glob(os.path.join(d, 'headers', '*.safetensors.json'))):
        fn = os.path.basename(h)[:-5]
        assert fn not in shards, ('dup', fn)
        shards[fn] = os.path.basename(d)
        H = json.load(open(h))
        for k, v in H.items():
            if k == '__metadata__': continue
            assert k not in keys, ('dup key', k)
            keys[k] = fn; dtypes[v['dtype']] += 1; shape[k] = (v['dtype'], v['shape'], v['data_offsets'][1] - v['data_offsets'][0])
want = {f'model-{i:05d}-of-00094.safetensors' for i in range(1, 95)}
res['A1'] = set(shards) == want
print(f'A1 shards: {len(shards)} (missing {sorted(want - set(shards))[:3]}, extra {sorted(set(shards) - want)[:3]}) per instance {dict(Counter(shards.values()))}')
idx = json.load(open(os.path.join(meta, 'int3-t4-p0', 'model.safetensors.index.json')))
wm = idx['weight_map']
res['A2'] = set(wm) == set(keys) and all(wm[k] == keys[k] for k in keys)
print(f'A2 index keys {len(wm)} vs header keys {len(keys)}; same set {set(wm) == set(keys)}; same file {all(wm.get(k) == keys[k] for k in keys)}; index total_size {idx.get("metadata", {}).get("total_size")}')
res['A3'] = set(dtypes) <= DT_OK
print(f'A3 dtypes {dict(dtypes)}; outside DT {sorted(set(dtypes) - DT_OK)}')

# ---- A4
cfg_all = json.load(open(os.path.join(meta, 'int3-t4-p0', 'config.json')))
t = cfg_all['text_config']
need = ['hidden_size', 'num_hidden_layers', 'vocab_size', 'linear_attn_config', 'num_attention_heads', 'q_lora_rank', 'kv_lora_rank',
        'qk_nope_head_dim', 'qk_rope_head_dim', 'v_head_dim', 'num_experts', 'num_experts_per_token', 'moe_intermediate_size',
        'num_shared_experts', 'intermediate_size', 'first_k_dense_replace', 'rms_norm_eps']
la_need = ['num_heads', 'head_dim', 'short_conv_kernel_size', 'kda_layers']
miss = [k for k in need if k not in t] + [f'linear_attn_config.{k}' for k in la_need if k not in t.get('linear_attn_config', {})]
res['A4'] = not miss
L, E = t['num_hidden_layers'], t['num_experts']
kda = set(t['linear_attn_config']['kda_layers']); fkd = t['first_k_dense_replace']
opt = {k: t.get(k) for k in ('routed_expert_hidden_size', 'activation_situ_beta', 'activation_situ_linear_beta', 'attn_res_block_size', 'routed_scaling_factor', 'moe_renormalize', 'mla_use_output_gate', 'latent_moe_use_norm')}
print(f'A4 missing {miss}; L {L}, H {t["hidden_size"]}, V {t["vocab_size"]}, E {E}, topk {t["num_experts_per_token"]}, mi {t["moe_intermediate_size"]}, '
      f'shared {t["num_shared_experts"]}, first_dense {fkd}, kda layers {len(kda)} (MLA {L - len(kda)}), optional {opt}')

# ---- A5
src = open(os.path.join(code, 'kimi_reader.py')).read()
suf = sorted(set(re.findall(r"W\[pre \+ '([A-Za-z_.0-9]+)'\]", src)))
# run 1 (logs/r76_check_run1.log) flagged g_a_proj · g_b_proj: kimi_reader line 355 reads them only when
# use_full_rank_gate is False; this store's config has it True, so the reader takes g_proj (present). Code-match fix (R55).
if t['linear_attn_config'].get('use_full_rank_gate', False):
    suf = [s for s in suf if s not in ('g_a_proj.weight', 'g_b_proj.weight')]
by_layer = defaultdict(set)
for k in keys:
    m = re.match(re.escape(PFX) + r'layers\.(\d+)\.(.*)$', k)
    if m: by_layer[int(m.group(1))].add(m.group(2))
allsuf = set(s for v in by_layer.values() for s in v)
absent = [s for s in suf if not any(x.endswith(s) for x in allsuf)]
top = [PFX + 'embed_tokens.weight', PFX + 'norm.weight', 'language_model.lm_head.weight']
top_abs = [k for k in top if k not in keys]
ores = [PFX + 'output_attn_res_norm.weight', PFX + 'output_attn_res_proj.weight']
print(f'A5 kimi_reader W[pre+...] names {len(suf)}; absent in store {absent}; top-level absent {top_abs}; output_attn_res present {[k in keys for k in ores]}')
print(f'A5 layers with tensors {len(by_layer)} (0..{max(by_layer)}); non-layer keys {sorted(k for k in keys if ".layers." not in k)[:12]}')
kinds = Counter()
for i in range(L):
    s = by_layer[i]; is_k = (i + 1) in kda
    has_kda = any('f_a_proj' in x for x in s); has_mla = any('kv_a_proj_with_mqa' in x for x in s)
    kinds[(is_k, has_kda, has_mla, i >= fkd, any('experts.int3.' in x for x in s))] += 1
print(f'A5 layer kinds (cfg kda?, has KDA tensors, has MLA tensors, cfg MoE?, has int3 experts): {dict(kinds)}')
mism = [k for k in kinds if k[0] != k[1] or k[0] == k[2] or k[3] != k[4]]
used = set()
for x in allsuf:
    for s in suf:
        if x.endswith(s): used.add(x)
unused = sorted(x for x in allsuf - used if '.experts.int3.' not in x)
print(f'A5 store layer suffixes not named by W[pre+...] (read through other paths or unused): {unused[:20]} (+{max(0, len(unused) - 20)})')
res['A5'] = not absent and not top_abs and not mism

# ---- A6
lat = t.get('routed_expert_hidden_size') or t['hidden_size']; mi = t['moe_intermediate_size']
bad = []
nmoe = 0
for i in range(fkd, L):
    ex = f'{PFX}layers.{i}.block_sparse_moe.experts.int3.'
    names = ['w13_weight', 'w13_weight_scale', 'w13_zero_point', 'w2_weight', 'w2_weight_scale', 'w2_zero_point']
    if not all(ex + n in keys for n in names):
        bad.append((i, 'missing')); continue
    nmoe += 1
    for w, K, N in (('w13', lat, 2 * mi), ('w2', mi, lat)):
        dt, sh, nb = shape[ex + w + '_weight']
        # unpack_int3: qw.reshape(E, K/16, N/64, 8, 4, 3) words -> 16x64 block = 32 triples of 32-bit words = 384 bytes
        ok_w = sh[0] == E and nb == E * (K // 16) * (N // 64) * 8 * 4 * 3 * 4
        dts, shs, nbs = shape[ex + w + '_weight_scale']
        ok_s = shs[0] == E and nbs // E // {'F16': 2, 'BF16': 2, 'F32': 4}.get(dts, 99) == (K // 128) * N
        dtz, shz, nbz = shape[ex + w + '_zero_point']
        ok_z = shz[0] == E and nbz // E // 4 * 8 == (K // 128) * N   # 4-bit zeros, 8 per int32 word
        if not (ok_w and ok_s and ok_z):
            bad.append((i, w, sh, dt, shs, dts, shz, dtz))
res['A6'] = not bad and nmoe == L - fkd
ex1 = f'{PFX}layers.{fkd}.block_sparse_moe.experts.int3.'
print(f'A6 MoE layers with all 6 int3 tensors {nmoe}/{L - fkd}; shape mismatches {bad[:3]}; layer {fkd} example ' +
      str({n: shape[ex1 + n][:2] for n in ['w13_weight', 'w13_weight_scale', 'w13_zero_point', 'w2_weight', 'w2_weight_scale', 'w2_zero_point'] if ex1 + n in shape}))

# ---- A7
special = dict(re.findall(r"'(\[BOS\]|\[EOS\]|<\|[a-z_]+\|>)': (\d+)", src.split('SPECIAL =', 1)[1].split('\n', 1)[0]))
tc = json.load(open(os.path.join(meta, 'int3-t4-p0', 'tokenizer_config.json')))
dec = tc.get('added_tokens_decoder', {})
inv = {v['content']: int(k) for k, v in dec.items()} if dec else {}
cmp = {s: (int(i), inv.get(s)) for s, i in special.items()}
pre_sp = [l[2:].rstrip('\n') for l in open(os.path.join(code, 'kimi_prefix.txt'), encoding='utf-8') if l.startswith('C ')]
res['A7'] = all(a == b for a, b in cmp.values()) and all(s in special for s in pre_sp)
print(f'A7 SPECIAL (reader id, tokenizer_config id): {cmp}; prefix specials {pre_sp}; bos/eos in config {cfg_all.get("bos_token_id")}/{cfg_all.get("eos_token_id")}; tiktoken.model present {os.path.exists(os.path.join(meta, "int3-t4-p0", "tiktoken.model"))}')

# ---- A8
tot = sum(s[2] for s in shape.values())
res['A8'] = 1.1e12 < tot < 1.3e12
man = {}
for d in sorted(glob.glob(os.path.join(meta, 'int3-t4-p*'))):
    p = os.path.join(d, 'manifest.json')
    if os.path.exists(p):
        import hashlib
        man[os.path.basename(d)] = hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]
per_layer = defaultdict(int)
for k, (dt, sh, nb) in shape.items():
    m = re.match(re.escape(PFX) + r'layers\.(\d+)\.', k); per_layer[int(m.group(1)) if m else -1] += nb
print(f'A8 tensor bytes {tot / 1e12:.3f} TB (needs 1.1 ~ 1.3); per MoE layer {per_layer[fkd + 1] / 1e9:.2f} GB, dense layer 0 {per_layer[0] / 1e9:.2f} GB, non-layer {per_layer[-1] / 1e9:.2f} GB; '
      f'read rate for a 1,800 s pass {tot / 1800 / 1e6:.0f} MB/s; manifest sha256[:16] {man}')
fails = [k for k in sorted(res) if not res[k]]
print('R76 ' + ('PASS' if not fails else 'FAIL ' + ','.join(fails)) + f' {res}')
