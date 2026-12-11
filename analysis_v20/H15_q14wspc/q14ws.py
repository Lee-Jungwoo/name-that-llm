"""v20-H15: A의 q14v5 칸(L24 LoRA, Qwen3-14B-Base, A 줄 keep 27 · 층 [2..24])을 공개 q14v5_f0에서 이어 학습(warm-start)한다.
PC 3060에서 베이스를 nf4로 적재해 학습(R61)하고, 판정 출력은 fp16 A 꼴(LoRA를 fp16 가중치에 합침)로 낸다.

설계: analysis_v20/H15_q14wspc/design.md (결과 전 커밋 a70da26). H10 `q8ws.py`를 복사해 아래만 더함(학습 루프 · 손실 · 저장 꼴 그대로):
  --quant nf4|fp16   학습 몸통 적재 정밀도(nf4 = bitsandbytes NF4, compute fp16, double quant 끔; LoRA 래퍼 fp32 그대로)
  --keep / --no_final_norm   q14v5 = keep 24 + final norm 끔(= A keep 27의 hs[2..24], 24 ~ 26층 LoRA는 특징에 영향 없음 → 바이트 그대로 저장)
  --embed_cpu        (fp16 판, 부록 B ll8v5) 임베딩만 CPU에 둠
  --astyle_chunk N   fp16 A 꼴 예측을 층 N개 묶음 스트리밍으로(14B fp16이 12GB에 안 들 때). 0 = H10처럼 학습 몸통에 제자리 합침(fp16 판만)
  --name             출력 이름(q14v5 → q14v5ws_f{k}/, q14v5ws_f{k}_oof.npz)
  --fold -1          full 어댑터(모든 대회 행 학습, 점검 없음; 나머지 단계용)
fold = B0(sorted prompt_id → RandomState(0).shuffle → i % 5; q14v5_fk가 B0 fold k를 뺐음, H7 kaushik_ref judge_q14v5).

모드
  probe  K0-PC(≤ 0.3h): (a′) 업데이트 전 nf4 학습 꼴 128행, (a) 4업데이트 peak, (c) 변화 · 저장 → 다시 읽기,
         그 뒤 학습 몸통을 내리고 fp16 A 꼴로 (b) 공개 f0 128행 + 탐침 어댑터 32행. 판정은 judge_k0.py.
  fold   P0: 공개 f{fold} → 추가 행 1 epoch → B0 fold ≠ k 대회 행 1 epoch, 점검 6점(nf4 학습 꼴), 저장,
         fold k 행 fp16 A 꼴(우리 + 공개 f{fold}) + nf4 학습 꼴. 판정은 judge_p0.py.
  smoke  CPU: 작은 무작위 Qwen3 + 가짜 어댑터로 코드 길 확인(smoke_make.py 재료).
외부 자료: 베이스 Qwen/Qwen3-14B-Base(Apache 2.0, PC 사본 rev 0b0bd373), 시작 가중치 dhruvtibarewal/nlm-l24-adapters-v5
q14v5_f0..f4 · q14v5(MIT, 10-25 판), 추가 행 out/v20/H2/rows_nq8_p0.parquet(Open Pool 판 20, crtproduction, CC BY-SA 4.0).
"""
import argparse
import copy
import gc
import json
import math
import os
import re
import shutil
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

LABELS = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
          'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash',
          'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max']   # A 셀 23 LABELS
L2I = {l: i for i, l in enumerate(LABELS)}
LAYERS, MAX_LEN = [2, 4, 6, 8, 12, 16, 20, 24], 384
TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
CFG = dict(adapter_lr=5e-5, head_lr=5e-4, micro=3, accum=6, init_scale=256.0, extra_epochs=1, official_epochs=1,
           checks_extra=2, checks_official=3, seed=20261211, eval_bs=16, stop_h=0.0, hard_h=0.0, skip_stop=0.02,
           probe_updates=4, probe_rows=128, astyle_rows=32, head_drop=0.1, reserve_s=420, astyle_bs=8)
T_START = time.time()
STATE = {'t0': T_START}
OPT = dict(quant='nf4', keep=24, no_final_norm=1, embed_cpu=0, astyle_chunk=6, name='q14v5')   # main()이 인자로 채움


def log(*x):
    print(f'[{time.time() - STATE["t0"]:7.0f}s]', *x, flush=True)


def wba(y, pred, k=18):
    sup = np.bincount(y, minlength=k)
    hit = np.bincount(y, weights=(pred == y).astype(float), minlength=k)
    m = sup > 0
    return float(np.mean(hit[m] / sup[m]))


def lsm(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def b0_folds(train):
    prompts = np.array(sorted(train.prompt_id.unique()))
    np.random.RandomState(0).shuffle(prompts)
    return train.prompt_id.map({p: i % 5 for i, p in enumerate(prompts)}).values


# ----------------------------------------------------------------------------------------------- base staging
def stage_base(src, dst, keep=None):
    keep = keep or OPT['keep']
    """R30′: 베이스를 로컬 디스크로 순차 복사하되 앞 keep층 + 임베딩·norm이 든 샤드만. index.json은 그 키만 남김."""
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    t = time.time()
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith('.safetensors') and f.name != 'model.safetensors.index.json':
            shutil.copyfile(f, dst / f.name)
    idx_p = src / 'model.safetensors.index.json'
    if idx_p.exists():
        idx = json.loads(idx_p.read_text())

        def need(k):
            if 'lm_head' in k:
                return False
            m = re.search(r'layers\.(\d+)\.', k)
            return m is None or int(m.group(1)) < keep
        wm = {k: v for k, v in idx['weight_map'].items() if need(k)}
        shards = sorted(set(wm.values()))
        for s in shards:
            shutil.copyfile(src / s, dst / s)
        (dst / 'model.safetensors.index.json').write_text(json.dumps({'metadata': idx.get('metadata', {}), 'weight_map': wm}))
        n_all = len(set(idx['weight_map'].values()))
    else:
        shards = [f.name for f in src.glob('*.safetensors')]
        for s in shards:
            shutil.copyfile(src / s, dst / s)
        n_all = len(shards)
    gb = sum((dst / s).stat().st_size for s in shards) / 1e9
    log(f'base staged {dst}: {len(shards)}/{n_all} shards, {gb:.2f} GB, {time.time() - t:.0f} s')
    return str(dst)


# ----------------------------------------------------------------------------------------------- network
class Net:
    def __init__(self, base_dir, adapter_dir, device, train=True):
        import torch
        from torch import nn
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        self.torch, self.nn, self.device = torch, nn, device
        self.cuda = str(device).startswith('cuda')
        self.quant, self.keep = OPT['quant'], OPT['keep']
        self.embed_cpu = bool(OPT['embed_cpu']) and self.cuda
        for key in ('allow_tf32', 'allow_fp16_reduced_precision_reduction'):
            setattr(torch.backends.cuda.matmul, key, False)   # A 셀 23과 같음(fp16 reduced precision 끔)
        tok = AutoTokenizer.from_pretrained(base_dir)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        self.tok = tok
        cfg = AutoConfig.from_pretrained(base_dir)
        tc = cfg.text_config if hasattr(cfg, 'text_config') else cfg
        tc.num_hidden_layers = self.keep
        tc.use_cache = False
        if getattr(tc, 'layer_types', None) is not None:
            tc.layer_types = tc.layer_types[:self.keep]
        kw = dict(config=cfg, dtype=torch.float16)
        if self.quant == 'nf4':
            from transformers import BitsAndBytesConfig
            kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16,
                                                           bnb_4bit_use_double_quant=False)
            kw['device_map'] = {'': device}
        elif self.cuda and not self.embed_cpu:
            kw['device_map'] = {'': device}
        model = AutoModel.from_pretrained(base_dir, **kw)
        if self.quant != 'nf4':
            if self.embed_cpu:   # 부록 B: 임베딩만 CPU, 나머지 GPU
                for n_, ch in model.named_children():
                    if n_ != 'embed_tokens':
                        ch.to(device)
            elif not self.cuda:
                model = model.to(device)
        for n in ('vision_tower', 'multi_modal_projector'):
            if getattr(model, n, None) is not None:
                setattr(model, n, None)
        if OPT['no_final_norm']:
            model.norm = nn.Identity()   # A keep 27의 hs[24] = 층 출력 그대로(final norm은 hs[27]에만)
        model.requires_grad_(False)
        self.model = model
        # adapter
        self.adapter_dir = Path(adapter_dir)
        acfg = json.loads((self.adapter_dir / 'adapter_config.json').read_text())
        self.r, self.alpha = int(acfg['r']), float(acfg['lora_alpha'])
        self.scale = self.alpha / self.r
        self.ldrop = float(acfg.get('lora_dropout', 0.05))
        from safetensors.torch import load_file
        sd = load_file(str(self.adapter_dir / 'adapter_model.safetensors'))
        self.sd_keys = list(sd.keys())
        self.sd_dtype = {k: v.dtype for k, v in sd.items()}
        self.passive = OrderedDict()   # keep 밖 층(q14v5 24 ~ 26층) LoRA: 특징에 영향 없음 → 읽은 값 그대로 저장
        mods = dict(model.named_modules())
        self.loras = OrderedDict()   # adapter key prefix -> wrapper
        for k in self.sd_keys:
            if layer_of(k) >= self.keep:
                self.passive[k] = sd[k].clone()
                continue
            if '.lora_A.' not in k:
                continue
            name = k.replace('base_model.model.', '', 1).split('.lora_A.')[0]   # A 셀 23과 같은 이름 규칙
            if name not in mods and ('model.' + name) in mods:
                name = 'model.' + name
            parent, attr = name.rsplit('.', 1)
            base = mods[name]
            assert isinstance(base, nn.Linear) and attr in TARGETS, name   # bnb Linear4bit도 nn.Linear 하위
            w = self._lora(base)
            setattr(model.get_submodule(parent), attr, w)
            A, B = sd[k], sd[k.replace('.lora_A.', '.lora_B.')]
            assert A.shape == w.a.weight.shape and B.shape == w.b.weight.shape, (k, A.shape, B.shape)
            with torch.no_grad():
                w.a.weight.copy_(A.float())
                w.b.weight.copy_(B.float())
            self.loras[k.split('.lora_A.')[0]] = w
        assert 2 * len(self.loras) + len(self.passive) == len(self.sd_keys), (len(self.loras), len(self.passive), len(self.sd_keys))
        assert len(self.loras) == self.keep * len(TARGETS), (len(self.loras), self.keep)
        # heads
        H = torch.load(str(self.adapter_dir / 'heads.pt'), map_location='cpu')
        assert not (self.adapter_dir / 'meta.json').exists(), 'v5 heads have no label meta (A LABELS order)'
        self.head_keys = list(H.keys())
        self.head_dtype = {k: v.dtype for k, v in H.items()}
        hid = H['norms.0.weight'].shape[0]
        self.hid = hid
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in LAYERS]).to(device).float()
        self.plain = nn.Linear(hid * len(LAYERS), 18).to(device).float()
        self.centered = nn.Linear(hid * len(LAYERS), 18).to(device).float()
        with torch.no_grad():
            for i, nm in enumerate(self.norms):
                nm.weight.copy_(H[f'norms.{i}.weight'].float())
                nm.bias.copy_(H[f'norms.{i}.bias'].float())
            for p, lin in (('plain', self.plain), ('centered', self.centered)):
                lin.weight.copy_(H[f'{p}.weight'].float())
                lin.bias.copy_(H[f'{p}.bias'].float())
        assert set(self.head_state()) == set(self.head_keys)
        self.drop = nn.Dropout(CFG['head_drop'])
        if train:
            for p in self.trainables():
                p.requires_grad_(True)
            model.config.use_cache = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            model.train()   # HF checkpointing only in training mode; Qwen3 attention dropout 0
        else:
            model.eval()

    def _lora(self, base):
        torch, nn = self.torch, self.nn
        r, scale, ldrop = self.r, self.scale, self.ldrop

        class LoRALinear(nn.Module):   # PEFT LoRA와 같은 식: base(x) + B(A(dropout(x))) * α/r
            def __init__(self, layer):
                super().__init__()
                self.base_layer = layer
                dev = layer.weight.device
                self.a = nn.Linear(layer.in_features, r, bias=False, device=dev, dtype=torch.float32)
                self.b = nn.Linear(r, layer.out_features, bias=False, device=dev, dtype=torch.float32)
                self.drop = nn.Dropout(ldrop)
                self.enabled = True

            def forward(self, x):
                out = self.base_layer(x)
                if not self.enabled:
                    return out
                return out + (self.b(self.a(self.drop(x).to(self.a.weight.dtype))) * scale).to(out.dtype)

        return LoRALinear(base)

    # --- parameters / state
    def lora_params(self):
        return [p for w in self.loras.values() for p in (w.a.weight, w.b.weight)]

    def head_params(self):
        return list(self.norms.parameters()) + list(self.plain.parameters()) + list(self.centered.parameters())

    def trainables(self):
        return self.lora_params() + self.head_params()

    def lora_state(self):
        out = OrderedDict()
        for k in self.sd_keys:
            if k in self.passive:
                out[k] = self.passive[k].to(self.sd_dtype[k]).contiguous()
                continue
            pre, ab = (k.split('.lora_A.')[0], 'a') if '.lora_A.' in k else (k.split('.lora_B.')[0], 'b')
            w = self.loras[pre]
            out[k] = (w.a.weight if ab == 'a' else w.b.weight).detach().to('cpu', self.sd_dtype[k]).contiguous()
        return out

    def head_state(self):
        H = OrderedDict()
        for i, nm in enumerate(self.norms):
            H[f'norms.{i}.weight'] = nm.weight.detach().cpu().float().clone()
            H[f'norms.{i}.bias'] = nm.bias.detach().cpu().float().clone()
        for p, lin in (('plain', self.plain), ('centered', self.centered)):
            H[f'{p}.weight'] = lin.weight.detach().cpu().float().clone()
            H[f'{p}.bias'] = lin.bias.detach().cpu().float().clone()
        if hasattr(self, 'head_keys'):
            H = OrderedDict((k, H[k].to(self.head_dtype[k])) for k in self.head_keys)
        return H

    def save(self, out_dir):
        """공개 폴더와 같은 파일 셋: adapter_config.json(바이트 그대로), adapter_model.safetensors(같은 키 순서), heads.pt."""
        from safetensors.torch import save_file
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.adapter_dir / 'adapter_config.json', out_dir / 'adapter_config.json')
        save_file(self.lora_state(), str(out_dir / 'adapter_model.safetensors'), metadata={'format': 'pt'})
        self.torch.save(self.head_state(), str(out_dir / 'heads.pt'))
        return out_dir

    # --- forward
    def tokenize(self, texts):
        return tokenize(self.tok, texts)

    def _batch(self, seqs):
        ids, att = pad_batch(seqs, self.tok.pad_token_id, self.torch)
        return (ids if self.embed_cpu else ids.to(self.device)), att.to(self.device)

    def _hs(self, ids, att):
        if self.embed_cpu:
            emb = self.model.embed_tokens(ids).to(self.device)
            return self.model(inputs_embeds=emb, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states
        return self.model(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states

    def features(self, seqs):
        torch = self.torch
        ids, att = self._batch(seqs)
        with torch.autocast('cuda', dtype=torch.float16, enabled=self.cuda):
            hs = self._hs(ids, att)
        m = att.unsqueeze(-1).float()
        m[:, 0] = 0
        den = m.sum(1).clamp(min=1.0)
        return torch.cat([nm((hs[l].float() * m).sum(1) / den) for l, nm in zip(LAYERS, self.norms)], -1)

    def predict_lp(self, seqs, bs):
        """학습 꼴(LoRA 안 합침, autocast; nf4면 nf4 몸통) plain 로그 확률 (n, 18), A LABELS 순서."""
        torch = self.torch
        order = np.argsort([len(s) for s in seqs], kind='stable')
        out = np.zeros((len(seqs), 18), np.float64)
        was = self.model.training
        self.model.eval()
        self.norms.eval()
        with torch.inference_mode():
            for s in range(0, len(order), bs):
                b = order[s:s + bs]
                z = self.features([seqs[i] for i in b])
                out[b] = self.plain(z).float().cpu().numpy()
        if was:
            self.model.train()
            self.norms.train()
        return lsm(out)

    def astyle_lp(self, adapter_dir, seqs, bs):
        """(fp16 판만) A 셀 23 l24_predict와 같은 길: 저장한 어댑터를 fp16 가중치에 합침 → fp16 forward(autocast 없음) → CPU LayerNorm·heads.pt.
        끝나면 빼고(unmerge) LoRA 래퍼를 다시 켬. (fp16 합치기·빼기 반올림이 몸통에 남으므로 학습 끝 뒤에만 부름)"""
        torch, nn = self.torch, self.nn
        assert self.quant == 'fp16', 'in-place A-style needs an fp16 body; use astyle_stream for nf4'
        from safetensors.torch import load_file
        adapter_dir = Path(adapter_dir)
        acfg = json.loads((adapter_dir / 'adapter_config.json').read_text())
        scale = acfg['lora_alpha'] / acfg['r']
        sd = load_file(str(adapter_dir / 'adapter_model.safetensors'))
        deltas = []
        with torch.no_grad():
            for k, v in sd.items():
                if '.lora_A.' not in k or layer_of(k) >= self.keep:
                    continue
                w = self.loras[k.split('.lora_A.')[0]]
                W = w.base_layer.weight
                B = sd[k.replace('.lora_A.', '.lora_B.')]
                W += ((B.to(W.device, torch.float32) @ v.to(W.device, torch.float32)) * scale).to(W.dtype)
                deltas.append((W, B, v))
                w.enabled = False
        H = torch.load(str(adapter_dir / 'heads.pt'), map_location='cpu')
        norms = [nn.LayerNorm(self.hid) for _ in LAYERS]
        for i, nm in enumerate(norms):
            nm.load_state_dict({'weight': H[f'norms.{i}.weight'], 'bias': H[f'norms.{i}.bias']})
        was = self.model.training
        self.model.eval()
        order = np.argsort([len(s) for s in seqs])   # A: np.argsort 기본
        Z = np.zeros((len(seqs), self.hid * len(LAYERS)), np.float32)
        try:
            with torch.no_grad():
                for s in range(0, len(order), bs):
                    b = order[s:s + bs]
                    ids, att = self._batch([seqs[i] for i in b])
                    hs = self._hs(ids, att)
                    mask = att.unsqueeze(-1).float()
                    mask[:, 0] = 0
                    Z[b] = torch.cat([nm(((hs[l].float() * mask).sum(1) / mask.sum(1).clamp(min=1.0)).cpu())
                                      for l, nm in zip(LAYERS, norms)], -1).numpy()
        finally:
            with torch.no_grad():
                for W, B, A_ in deltas:
                    W -= ((B.to(W.device, torch.float32) @ A_.to(W.device, torch.float32)) * scale).to(W.dtype)
                for w in self.loras.values():
                    w.enabled = True
            if was:
                self.model.train()
        return lsm(Z @ H['plain.weight'].float().numpy().T + H['plain.bias'].float().numpy())


def strs(x):
    """numpy 유니코드 배열(PC pandas 3의 문자열 배열이 object로 저장되지 않게; H14 K0에서 겪음)."""
    return np.array([str(v) for v in x], dtype=str)


def layer_of(key):
    m = re.search(r'layers\.(\d+)\.', key)
    return int(m.group(1)) if m else -1


def tokenize(tok, texts):
    return [x if x else [tok.pad_token_id] for x in
            tok(list(texts), truncation=True, max_length=MAX_LEN)['input_ids']]   # A: EOS 없음(q14v5 · q8v5 · ll8v5 spec에 eos_id 없음)


def pad_batch(seqs, pad_id, torch):
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), width), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.tensor(s)
        att[r, :len(s)] = 1
    return ids, att


# ----------------------------------------------------------------------------------------------- fp16 A-style, layer-chunk streaming
def astyle_stream(base_dir, jobs, device, chunk, bs, keep=None, no_final_norm=None):
    """fp16 A 꼴 예측을 층 묶음으로 나눠 셈(14B 24층 fp16 ≈ 17.4 GB가 12GB에 안 들 때).
    jobs: [dict(name, adapter, seqs)]. 묶음 [s, e)마다 fp16 몸통 조각(e − s층)을 장치에 만들고 그 층 가중치를 safetensors에서 읽음 →
    job마다 깨끗한 가중치에 A처럼 W += ((B.float() @ A.float()) * α/r).to(fp16) 합침 → 모든 배치를 통과(앞 조각 출력 hidden을
    inputs_embeds로) → 필요한 층 평균 풀링. 끝에 CPU LayerNorm · plain 머리. 배치는 A처럼 길이 np.argsort 기본 · bs개.
    반환: {name: lp (n, 18)}, info."""
    import torch
    from torch import nn
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    keep = keep or OPT['keep']
    no_final_norm = OPT['no_final_norm'] if no_final_norm is None else no_final_norm
    for key in ('allow_tf32', 'allow_fp16_reduced_precision_reduction'):
        setattr(torch.backends.cuda.matmul, key, False)
    t_all = time.time()
    tok = AutoTokenizer.from_pretrained(base_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base_dir = Path(base_dir)
    idx_p = base_dir / 'model.safetensors.index.json'
    if idx_p.exists():
        wmap = json.loads(idx_p.read_text())['weight_map']
    else:
        wmap = {}
        for f in sorted(base_dir.glob('*.safetensors')):
            with safe_open(str(f), 'pt') as g:
                wmap.update({k: f.name for k in g.keys()})
    pre = 'model.' if any(k.startswith('model.layers.') for k in wmap) else ''
    cfg = AutoConfig.from_pretrained(str(base_dir))
    # jobs: adapters, heads, batches
    J = []
    for jb in jobs:
        ad = Path(jb['adapter'])
        acfg = json.loads((ad / 'adapter_config.json').read_text())
        sd = load_file(str(ad / 'adapter_model.safetensors'))
        H = torch.load(str(ad / 'heads.pt'), map_location='cpu')
        seqs = jb['seqs']
        order = np.argsort([len(x) for x in seqs])   # A: np.argsort 기본
        batches = [order[i:i + bs] for i in range(0, len(order), bs)]
        hid = H['norms.0.weight'].shape[0]
        J.append(dict(name=jb['name'], sd=sd, scale=acfg['lora_alpha'] / acfg['r'], H=H, seqs=seqs, batches=batches,
                      att=[pad_batch([seqs[i] for i in b], tok.pad_token_id, torch) for b in batches], carry=[None] * len(batches),
                      pooled=np.zeros((len(seqs), len(LAYERS), hid), np.float32), nonfinite=0))
    peak, n_loaded = 0.0, 0
    for s in range(0, keep, chunk):
        e = min(keep, s + chunk)
        first, last = s == 0, e == keep
        t = time.time()
        cc = copy.deepcopy(cfg)
        tc = cc.text_config if hasattr(cc, 'text_config') else cc
        tc.num_hidden_layers = e - s
        tc.use_cache = False
        if getattr(tc, 'layer_types', None) is not None:
            tc.layer_types = list(tc.layer_types[s:e])
        if not first:   # 임베딩 안 씀(inputs_embeds) → 작은 자리만
            tc.vocab_size = 8
            tc.pad_token_id = None
        with torch.device(device):
            m = AutoModel.from_config(cc, dtype=torch.float16)
        m.eval().requires_grad_(False)
        want = {}
        for i in range(s, e):
            for k in wmap:
                if k.startswith(f'{pre}layers.{i}.'):
                    want[k] = f'layers.{i - s}.' + k[len(f'{pre}layers.{i}.'):]
        if first:
            want[f'{pre}embed_tokens.weight'] = 'embed_tokens.weight'
        if last and not no_final_norm:
            want[f'{pre}norm.weight'] = 'norm.weight'
        clean = {}
        for shard in sorted({wmap[k] for k in want}):
            with safe_open(str(base_dir / shard), 'pt') as g:
                for k in want:
                    if wmap[k] == shard:
                        clean[want[k]] = g.get_tensor(k).to(torch.float16)
        n_loaded += sum(v.numel() for v in clean.values())
        if not (last and not no_final_norm):
            m.norm = nn.Identity()   # 조각 끝 hidden = 층 출력 그대로(다음 조각 입력 / A keep 27의 hs[24])
        mods = dict(m.named_modules())
        need = [(g_, g_ - s) for g_ in LAYERS if s < g_ <= e]   # 전역 층 g → 조각 안 hidden 번호
        for j in J:
            res = m.load_state_dict(clean, strict=False)
            bad_missing = [k for k in res.missing_keys if not (k == 'norm.weight' or (not first and k == 'embed_tokens.weight'))]
            assert not bad_missing and not res.unexpected_keys, (bad_missing[:5], res.unexpected_keys[:5])
            with torch.no_grad():
                for k, v in j['sd'].items():
                    li = layer_of(k)
                    if '.lora_A.' not in k or not (s <= li < e):
                        continue
                    name = k.replace('base_model.model.', '', 1).split('.lora_A.')[0]
                    name = name.replace(f'layers.{li}.', f'layers.{li - s}.', 1)
                    if name.startswith('model.'):
                        name = name[len('model.'):]
                    W = mods[name].weight
                    B = j['sd'][k.replace('.lora_A.', '.lora_B.')]
                    W += ((B.to(W.device, torch.float32) @ v.to(W.device, torch.float32)) * j['scale']).to(W.dtype)
                for bi, b in enumerate(j['batches']):
                    ids, att = j['att'][bi]
                    att_d = att.to(device)
                    if first:
                        hs = m(input_ids=ids.to(device), attention_mask=att_d, output_hidden_states=True, use_cache=False).hidden_states
                    else:
                        hs = m(inputs_embeds=j['carry'][bi].to(device), attention_mask=att_d, output_hidden_states=True,
                               use_cache=False).hidden_states
                    assert len(hs) == e - s + 1, len(hs)
                    mask = att_d.unsqueeze(-1).float()
                    mask[:, 0] = 0
                    for li_, (g_, k_) in enumerate(need):
                        if not torch.isfinite(hs[k_]).all():
                            j['nonfinite'] += 1
                        j['pooled'][b, LAYERS.index(g_)] = ((hs[k_].float() * mask).sum(1) / mask.sum(1)).cpu().numpy()
                    j['carry'][bi] = None if last else hs[-1].to('cpu')
                    del hs
        if str(device).startswith('cuda'):
            peak = max(peak, torch.cuda.max_memory_allocated(device) / 2**30)
        del m, clean, mods
        gc.collect()
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()
        log(f'astyle stream layers {s}..{e - 1}: {len(J)} jobs, {time.time() - t:.0f} s')
    out = {}
    for j in J:
        H = j['H']
        Z = []
        for i in range(len(LAYERS)):
            nm = nn.LayerNorm(H['norms.0.weight'].shape[0])
            nm.load_state_dict({'weight': H[f'norms.{i}.weight'], 'bias': H[f'norms.{i}.bias']})
            with torch.no_grad():
                Z.append(nm(torch.from_numpy(j['pooled'][:, i])).numpy())
        Z = np.concatenate(Z, -1)
        out[j['name']] = lsm(Z @ H['plain.weight'].float().numpy().T + H['plain.bias'].float().numpy())
    rows = sum(len(j['seqs']) for j in J)
    info = dict(seconds=time.time() - t_all, rows=rows, s_per_row=(time.time() - t_all) / max(1, rows), peak_gib=peak, chunk=chunk, bs=bs,
                params_loaded=n_loaded, nonfinite={j['name']: j['nonfinite'] for j in J})
    log(f'astyle stream done: {info}')
    return out, info


def astyle_any(net, base_dir, jobs, bs):
    """판정 출력(fp16 A 꼴). OPT astyle_chunk > 0 → 학습 몸통을 내리고 스트리밍(호출 뒤 net은 못 씀), 0 → 제자리 합침(fp16 판)."""
    import torch
    if OPT['astyle_chunk'] > 0:
        device = net.device
        net.model = None
        net.loras = OrderedDict()   # 래퍼가 몸통 층을 잡고 있으므로 함께 놓음
        gc.collect()
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        return astyle_stream(base_dir, jobs, device, OPT['astyle_chunk'], bs)
    t = time.time()
    out = {jb['name']: net.astyle_lp(jb['adapter'], jb['seqs'], bs) for jb in jobs}
    rows = sum(len(jb['seqs']) for jb in jobs)
    return out, dict(seconds=time.time() - t, rows=rows, s_per_row=(time.time() - t) / max(1, rows), chunk=0, bs=bs)


# ----------------------------------------------------------------------------------------------- training
def micro_batches(groups, micro, rng):
    """같은 프롬프트 묶음 안에서 micro개씩(남는 1 ~ 2개는 그대로), 순서는 섞음."""
    out = []
    for g in rng.permutation(len(groups)):
        rows = rng.permutation(groups[g])
        out += [rows[i:i + micro] for i in range(0, len(rows), micro)]
    return [out[i] for i in rng.permutation(len(out))]


def train_phase(net, seqs, labels, batches, cfg, evaluate=None, n_checks=0, budget_end=None, tag=''):
    torch, nn = net.torch, net.nn
    lora, heads = net.lora_params(), net.head_params()
    opt = torch.optim.AdamW([{'params': lora, 'lr': cfg['adapter_lr']}, {'params': heads, 'lr': cfg['head_lr']}], weight_decay=0.01)
    updates = math.ceil(len(batches) / cfg['accum'])
    warm = max(1, math.ceil(updates * 0.10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: (u + 1) / warm if u < warm else
                                              0.5 * (1 + math.cos(math.pi * (u - warm) / max(1, updates - warm))))
    scaler = torch.amp.GradScaler('cuda', init_scale=cfg['init_scale']) if net.cuda else None
    check_at = set(int(round(updates * (i + 1) / n_checks)) for i in range(n_checks)) if n_checks else set()
    st = dict(updates=0, planned=updates, skipped=0, rows=0, loss=[], seconds=0.0, curve=[], stopped='')
    t_start = time.time()
    opt.zero_grad(set_to_none=True)
    for u in range(updates):
        group = batches[u * cfg['accum']:(u + 1) * cfg['accum']]
        total = 0.0
        for b in group:
            z = net.features([seqs[i] for i in b])
            y = torch.as_tensor(labels[b], device=net.device)
            loss = nn.functional.cross_entropy(net.plain(net.drop(z)), y)
            if len(b) >= 2:
                loss = loss + nn.functional.cross_entropy(net.centered(net.drop(z - z.mean(0, keepdim=True))), y)
            loss = loss / len(group)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'{tag} nonfinite loss at update {u + 1}')
            (scaler.scale(loss) if scaler else loss).backward()
            total += float(loss.detach())
        if scaler:
            scaler.unscale_(opt)
        gn = nn.utils.clip_grad_norm_(lora + heads, 1.0)
        if scaler:
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < before:
                st['skipped'] += 1
        else:
            opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        st['updates'] += 1
        st['rows'] += sum(len(b) for b in group)
        st['loss'].append(round(total, 4))
        if (u + 1) % 20 == 0 or u < 2:
            el = time.time() - t_start
            log(f'{tag} update {u + 1}/{updates} loss {total:.4f} gnorm {float(gn):.3f} skipped {st["skipped"]} '
                f'{el / max(1, st["rows"]):.3f} s/row')
        if st['updates'] >= 20 and st['skipped'] > cfg['skip_stop'] * st['updates']:
            log(f'{tag} STOP: skipped {st["skipped"]}/{st["updates"]} > {cfg["skip_stop"]:.0%}')
            st['stopped'] = 'skipped'
            break
        if evaluate is not None and (u + 1) in check_at:
            tc = time.time()
            ba = evaluate()
            t_start += time.time() - tc   # s/row는 학습 시간만
            st['curve'].append(dict(update=u + 1, rows=st['rows'], ba=ba))
            log(f'{tag} CURVE update {u + 1}/{updates} rows {st["rows"]} fold BA {ba:.4f}')
        if budget_end is not None and time.time() > budget_end:
            log(f'{tag} STOP: time budget')
            st['stopped'] = 'time'
            break
    st['seconds'] = time.time() - t_start
    st['s_per_row'] = st['seconds'] / max(1, st['rows'])
    return st


# ----------------------------------------------------------------------------------------------- setup
def setup(a, cfg, train=True):
    import pandas as pd
    import torch
    torch.manual_seed(cfg['seed'])
    tr = pd.read_csv(Path(a.data) / 'train.csv', dtype={'id': str})
    tr['text'] = tr.text.fillna('').astype(str)
    if a.n_rows:
        tr = tr.iloc[:a.n_rows].reset_index(drop=True)
    y = tr.model.map(L2I).values
    assert not np.isnan(y.astype(float)).any()
    fold = b0_folds(tr)
    base = stage_base(a.base, a.work) if a.stage else a.base
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    t = time.time()
    try:
        net = Net(base, a.adapter, device, train=train)
    except Exception as e:   # 샤드만 고른 사본이 이 transformers 판에서 안 읽히면 원 경로로
        if base == a.base:
            raise
        log(f'staged base failed to load ({e!r:.200}); loading from {a.base}')
        net = Net(a.base, a.adapter, device, train=train)
        base = a.base
    a.base_used = base
    log(f'net ready on {device} ({OPT["quant"]}, keep {OPT["keep"]}, final norm {"off" if OPT["no_final_norm"] else "on"}): '
        f'{len(net.loras)} LoRA modules (r {net.r}, scale {net.scale}), passive {len(net.passive)} tensors, heads {len(net.head_keys)} tensors, '
        f'load {time.time() - t:.0f} s' + (f', gpu0 {torch.cuda.memory_allocated(0) / 2**30:.2f} GiB' if net.cuda else ''))
    return tr, y, fold, net


def prompt_groups(pid, rows):
    pid = pid[rows]
    return [rows[pid == p] for p in np.unique(pid)]


def cos_centered(p, q):
    p = p - p.mean(1, keepdims=True)
    q = q - q.mean(1, keepdims=True)
    return (p * q).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1) + 1e-12)


# ----------------------------------------------------------------------------------------------- modes
def file_checks(torch, pub_dir, ad, mem_sd, mem_h):
    from safetensors.torch import load_file
    pub_sd = load_file(str(Path(pub_dir) / 'adapter_model.safetensors'))
    our_sd = load_file(str(Path(ad) / 'adapter_model.safetensors'))
    pub_h = torch.load(str(Path(pub_dir) / 'heads.pt'), map_location='cpu')
    our_h = torch.load(str(Path(ad) / 'heads.pt'), map_location='cpu')
    files_ok = set(our_sd) == set(pub_sd) and \
        all(our_sd[k].shape == pub_sd[k].shape and our_sd[k].dtype == pub_sd[k].dtype for k in pub_sd) and \
        list(our_h) == list(pub_h) and all(our_h[k].shape == pub_h[k].shape and our_h[k].dtype == pub_h[k].dtype for k in pub_h)
    values_ok = all(torch.equal(our_sd[k], mem_sd[k]) for k in mem_sd) and all(torch.equal(our_h[k], mem_h[k]) for k in mem_h)
    passive = [k for k in pub_sd if layer_of(k) >= OPT['keep']]
    passive_same = all(torch.equal(our_sd[k], pub_sd[k]) for k in passive)
    cfg_same = (Path(ad) / 'adapter_config.json').read_bytes() == (Path(pub_dir) / 'adapter_config.json').read_bytes()
    return dict(files_ok=bool(files_ok), values_ok=bool(values_ok), config_bytes_same=bool(cfg_same), n_lora_tensors=len(our_sd),
                n_head_tensors=len(our_h), n_passive=len(passive), passive_same=bool(passive_same))


def mode_probe(a, cfg):
    import torch
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(cfg=cfg, opt=dict(OPT), fold=a.fold)

    def dump():
        (out / 'probe.json').write_text(json.dumps(res, indent=1, default=float))
    STATE['dump'] = dump
    tr, y, fold, net = setup(a, cfg, train=True)
    res['load_s'] = time.time() - STATE['t0']
    res['gpu_after_load_gib'] = torch.cuda.memory_allocated(0) / 2**30 if net.cuda else None
    dump()
    rng = np.random.RandomState(0)
    va = np.where(fold == a.fold)[0]
    rows_a = np.sort(rng.choice(va, min(cfg['probe_rows'], len(va)), replace=False))
    seqs_all = net.tokenize(tr.text.values)
    # (a′) before any update, training form (nf4 body when --quant nf4)
    t = time.time()
    lp0 = net.predict_lp([seqs_all[i] for i in rows_a], cfg['eval_bs'])
    res['infer_s_per_row'] = (time.time() - t) / len(rows_a)
    res['a_prime'] = dict(rows=len(rows_a), argmax_acc=float((lp0.argmax(1) == y[rows_a]).mean()), finite=bool(np.isfinite(lp0).all()))
    log(f"(a') train-form ({OPT['quant']}) lp before updates:", res['a_prime'], f'infer {res["infer_s_per_row"]:.3f} s/row')
    dump()
    # (a) memory over a few updates on B0 fold != k rows
    trn = np.where(fold != a.fold)[0]
    batches = micro_batches(prompt_groups(tr.prompt_id.values, trn), cfg['micro'], np.random.default_rng(cfg['seed']))
    batches = batches[:cfg['probe_updates'] * cfg['accum']]
    before_b = {k: w.b.weight.detach().clone() for k, w in net.loras.items()}
    before_h = [p.detach().clone() for p in net.head_params()]
    if net.cuda:
        torch.cuda.reset_peak_memory_stats()
    st = train_phase(net, seqs_all, y, batches, cfg, None, 0, None, 'probe')
    res['train'] = dict(updates=st['updates'], rows=st['rows'], skipped=st['skipped'], loss=st['loss'], train_s_per_row=st['s_per_row'],
                        peak_gib=[torch.cuda.max_memory_allocated(i) / 2**30 for i in range(torch.cuda.device_count())] if net.cuda else [])
    log('(a)(c) train:', res['train'])
    dump()
    # (c) change, save → reload
    lora_delta = sum(float((w.b.weight.detach() - before_b[k]).float().norm() ** 2) for k, w in net.loras.items()) ** 0.5
    head_delta = sum(float((p.detach() - q).float().norm() ** 2) for p, q in zip(net.head_params(), before_h)) ** 0.5
    ad = net.save(out / 'probe_adapter')
    fc = file_checks(torch, a.adapter, ad, net.lora_state(), net.head_state())
    rows_c = rows_a[:cfg['astyle_rows']]
    lp_train = net.predict_lp([seqs_all[i] for i in rows_c], cfg['eval_bs'])
    res['c'] = dict(lora_b_delta=lora_delta, head_delta=head_delta, **fc)
    log('(c)', res['c'])
    dump()
    # (b) fp16 A-style: public f{fold} on rows_a (code identity vs reference OOF), probe adapter on rows_c (nf4 → fp16, record)
    lps, info = astyle_any(net, a.base_used, [dict(name='pub', adapter=a.adapter, seqs=[seqs_all[i] for i in rows_a]),
                                              dict(name='probe', adapter=str(ad), seqs=[seqs_all[i] for i in rows_c])], cfg['astyle_bs'])
    lp_pub, lp_a = lps['pub'], lps['probe']
    np.savez(out / 'probe_lp.npz', ids=strs(tr.id.values[rows_a]), rows=rows_a, lp=lp_pub, lp_train=lp0, labels=np.array(LABELS),
             y=strs(tr.model.values[rows_a]), quant=OPT['quant'])
    cc = cos_centered(lp_train, lp_a)
    res['b'] = dict(rows=len(rows_a), argmax_acc=float((lp_pub.argmax(1) == y[rows_a]).mean()), finite=bool(np.isfinite(lp_pub).all()),
                    cos_fp16_vs_train_median=float(np.median(cos_centered(lp_pub, lp0))), astyle=info)
    res['c'].update(astyle_rows=len(rows_c), astyle_cos_min=float(cc.min()), astyle_cos_median=float(np.median(cc)),
                    astyle_argmax_same=float((lp_train.argmax(1) == lp_a.argmax(1)).mean()),
                    astyle_prob_maxabs=float(np.abs(np.exp(lp_train) - np.exp(lp_a)).max()))
    np.savez(out / 'probe_astyle.npz', rows=rows_c, lp_train=lp_train, lp_astyle=lp_a)
    log('(b) fp16 A-style public:', {k: v for k, v in res['b'].items() if k != 'astyle'}, '| (c) probe adapter fp16 vs train form:',
        {k: res['c'][k] for k in ('astyle_cos_min', 'astyle_cos_median', 'astyle_argmax_same')})
    res['hours'] = (time.time() - STATE['t0']) / 3600
    ok_c = res['train']['skipped'] == 0 and all(np.isfinite(res['train']['loss'])) and lora_delta > 0 and head_delta > 0 and \
        fc['files_ok'] and fc['values_ok'] and fc['config_bytes_same'] and fc['passive_same']
    res['kernel_verdict_c'] = bool(ok_c)
    dump()
    print(f'== Q14WS PROBE DONE (c) {"PASS" if ok_c else "FAIL"}; (a)(b)(b\') judged by judge_k0.py, {res["hours"]:.3f} h ==', flush=True)


def mode_fold(a, cfg):
    import pandas as pd
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    full = a.fold < 0
    tag = 'full' if full else f'f{a.fold}'
    res = dict(cfg=cfg, opt=dict(OPT), fold=a.fold)

    def dump():
        (out / f'result_{tag}.json').write_text(json.dumps(res, indent=1, default=float))
    STATE['dump'] = dump
    tr, y, fold, net = setup(a, cfg, train=True)
    res['load_s'] = time.time() - STATE['t0']
    rng = np.random.default_rng(cfg['seed'] + (a.fold if not full else 7))
    va = np.array([], np.int64) if full else np.where(fold == a.fold)[0]
    trn = np.arange(len(tr)) if full else np.where(fold != a.fold)[0]
    seqs_all = net.tokenize(tr.text.values)
    va_seq = [seqs_all[i] for i in va]

    def evaluate():
        return wba(y[va], net.predict_lp(va_seq, cfg['eval_bs']).argmax(1))
    ev = None if full else evaluate
    if not full:
        tc = time.time()
        res['start_ba'] = evaluate()
        res['infer_s_per_row'] = (time.time() - tc) / len(va)
        log(f'CURVE start (public {OPT["name"]}_f{a.fold}, train form {OPT["quant"]}) B0 fold {a.fold} BA {res["start_ba"]:.4f} '
            f'({len(va)} rows, {res["infer_s_per_row"]:.3f} s/row)')
    dump()
    end = STATE['t0'] + cfg['stop_h'] * 3600 - cfg['reserve_s'] if cfg['stop_h'] else None
    phases = {}
    if a.rows and cfg['extra_epochs'] > 0:
        ex = pd.read_parquet(a.rows)
        assert {'text', 'model', 'prompt_group'} <= set(ex.columns)
        if a.n_rows:
            ex = ex.iloc[:a.n_rows].reset_index(drop=True)
        ex_y = ex.model.map(L2I).values
        ex_seq = net.tokenize(ex.text.fillna('').astype(str).values)
        groups = [np.asarray(v) for v in ex.groupby('prompt_group').indices.values()]
        batches = [b for _ in range(cfg['extra_epochs']) for b in micro_batches(groups, cfg['micro'], rng)]
        log(f'extra phase: {len(ex)} rows, {len(groups)} prompt groups, {len(batches)} micro batches')
        phases['extra'] = train_phase(net, ex_seq, ex_y, batches, cfg, ev, 0 if full else cfg['checks_extra'], end, 'extra')
        res['phases'] = {k: {kk: vv for kk, vv in v.items() if kk != 'loss'} for k, v in phases.items()}
        dump()
    if not any(p.get('stopped') for p in phases.values()):
        batches = [b for _ in range(cfg['official_epochs']) for b in micro_batches(prompt_groups(tr.prompt_id.values, trn), cfg['micro'], rng)]
        log(f'official phase: {len(trn)} rows ({"all" if full else f"B0 fold != {a.fold}"}), {len(batches)} micro batches')
        phases['official'] = train_phase(net, seqs_all, y, batches, cfg, ev, 0 if full else cfg['checks_official'], end, 'official')
    res['phases'] = {k: {kk: vv for kk, vv in v.items() if kk != 'loss'} for k, v in phases.items()}
    res['loss'] = {k: v['loss'] for k, v in phases.items()}
    res['complete'] = 'official' in phases and not phases['official']['stopped'] and \
        phases['official']['updates'] == phases['official']['planned']
    import torch
    ad = net.save(out / (f'{OPT["name"]}ws_full' if full else f'{OPT["name"]}ws_f{a.fold}'))
    res['files'] = file_checks(torch, a.adapter, ad, net.lora_state(), net.head_state())
    dump()
    if full:
        res['hours'] = (time.time() - STATE['t0']) / 3600
        dump()
        print(f'== Q14WS FULL DONE: saved {ad}, complete {res["complete"]}, {res["hours"]:.2f} h ==', flush=True)
        return
    lp_train = net.predict_lp(va_seq, cfg['eval_bs'])
    res['final_ba_train_form'] = wba(y[va], lp_train.argmax(1))
    log(f'final train-form ({OPT["quant"]}) BA {res["final_ba_train_form"]:.4f}')
    dump()
    lps, info = astyle_any(net, a.base_used, [dict(name='ours', adapter=str(ad), seqs=va_seq),
                                              dict(name='pub', adapter=a.adapter, seqs=va_seq)], cfg['astyle_bs'])
    lp_a, lp_pub = lps['ours'], lps['pub']
    res['astyle'] = info
    res['final_ba_astyle'] = wba(y[va], lp_a.argmax(1))
    res['start_ba_astyle'] = wba(y[va], lp_pub.argmax(1))
    res['astyle_vs_train_cos_median'] = float(np.median(cos_centered(lp_train, lp_a)))
    np.savez(out / f'{OPT["name"]}ws_f{a.fold}_oof.npz', ids=strs(tr.id.values[va]), rows=va, y=strs(tr.model.values[va]),
             labels=np.array(LABELS), lp=lp_a, lp_nf4=lp_train, lp_pub_fp16=lp_pub, fold_rule='B0', quant=OPT['quant'])
    res['hours'] = (time.time() - STATE['t0']) / 3600
    dump()
    print(f'== Q14WS P0 DONE fold {a.fold}: BA {res["final_ba_astyle"]:.4f} (fp16 A-style) / {res["final_ba_train_form"]:.4f} '
          f'(train form {OPT["quant"]}), public fp16 {res["start_ba_astyle"]:.4f}, complete {res["complete"]}, {res["hours"]:.2f} h ==', flush=True)


def mode_smoke(a, cfg):
    """CPU 작은 무작위 Qwen3 + 가짜 어댑터: probe 길과 fold 길(추가 행 몇 개)을 차례로. CPU fp16이 느려 max_len 64."""
    global MAX_LEN
    MAX_LEN = 64
    cfg = dict(cfg, eval_bs=4, probe_rows=12, astyle_rows=6, adapter_lr=1e-3, head_lr=1e-2, checks_extra=2, checks_official=2, astyle_bs=4)
    base_out = a.out
    a.out = base_out + '/probe'
    mode_probe(a, cfg)
    a.out = base_out + '/fold'
    mode_fold(a, cfg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['probe', 'fold', 'smoke'])
    p.add_argument('--base', required=True)
    p.add_argument('--adapter', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--rows', default='')
    p.add_argument('--work', default='/tmp/base-staged')
    p.add_argument('--stage', type=int, default=0)   # PC: 베이스가 로컬 디스크라 0
    p.add_argument('--out', default='out/v20/H15/q14ws')
    p.add_argument('--fold', type=int, default=0)   # -1 = full
    p.add_argument('--t0', type=float, default=0.0)
    p.add_argument('--n_rows', type=int, default=0)
    p.add_argument('--config', default='')
    p.add_argument('--quant', choices=['nf4', 'fp16'], default='nf4')
    p.add_argument('--keep', type=int, default=24)
    p.add_argument('--no_final_norm', type=int, default=1)
    p.add_argument('--embed_cpu', type=int, default=0)
    p.add_argument('--astyle_chunk', type=int, default=6)
    p.add_argument('--name', default='q14v5')
    p.add_argument('--max_len', type=int, default=384)   # A 값 384; CPU smoke만 줄임
    a = p.parse_args()
    cfg = dict(CFG)
    if a.config:
        cfg.update(json.loads(a.config))
    global MAX_LEN
    MAX_LEN = a.max_len
    OPT.update(quant=a.quant, keep=a.keep, no_final_norm=a.no_final_norm, embed_cpu=a.embed_cpu, astyle_chunk=a.astyle_chunk, name=a.name)
    if a.quant == 'nf4':
        assert a.astyle_chunk > 0, 'nf4 body cannot be merged in place: --astyle_chunk > 0'
    STATE['t0'] = a.t0 or T_START
    log('mode', a.mode, 'opt', json.dumps(OPT), 'cfg', json.dumps(cfg))
    marker = {'probe': 'PROBE', 'fold': 'P0', 'smoke': 'SMOKE'}[a.mode]
    if cfg['hard_h']:
        def watchdog():
            while time.time() < STATE['t0'] + cfg['hard_h'] * 3600:
                time.sleep(5)
            try:
                if 'dump' in STATE:
                    STATE['dump']()
            finally:
                print(f'== Q14WS {marker} DONE (time stop: hard {cfg["hard_h"]} h from start, partial) ==', flush=True)
                os._exit(0)
        threading.Thread(target=watchdog, daemon=True).start()
    try:
        {'probe': mode_probe, 'fold': mode_fold, 'smoke': mode_smoke}[a.mode](a, cfg)
    except Exception as e:
        import traceback
        traceback.print_exc()
        try:
            if 'dump' in STATE:
                STATE['dump']()
        except Exception:
            pass
        print('== Q14WS FAIL', repr(e)[:300], flush=True)
        sys.exit(1)
    finally:
        gc.collect()


if __name__ == '__main__':
    main()
