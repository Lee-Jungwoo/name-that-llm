"""v20-H10: A의 q8v5 칸(L24 LoRA, Qwen3-8B-Base 앞 24층)을 공개 q8v5_f0에서 이어 학습(warm-start)한다. 같은 구조·같은 출력 꼴(R51).

설계: analysis_v20/H10_q8v5ws/design.md (결과 전 커밋 29c8335).
계산은 A(Av20c) 셀 23 `l24_predict`와 같다: AutoModel 24층 fp16, tok(max_length 384, EOS 없음), 층 [2,4,6,8,12,16,20,24]
첫 토큰 가린 평균 풀링 → 깊이마다 LayerNorm → plain / centered Linear(32768, 18). LoRA r16 α32 dropout .05, 7 모듈(우리 래퍼, PEFT 안 씀).
저장 꼴: 공개 q8v5_f0와 같은 파일 셋(adapter_config.json 바이트 그대로, adapter_model.safetensors 같은 키·shape·dtype,
heads.pt 같은 키 순서·dtype) → A가 폴더 경로만 바꿔 읽을 수 있음.
fold = B0(sorted prompt_id → RandomState(0).shuffle → i % 5; q8v5_fk가 B0 fold k를 뺐음, v20-H7).

모드
  probe  K0(≤ 0.2h): (a) 업데이트 전 B0 fold 0 행 128개 plain lp 저장(판정은 서버 judge_k0.py: 공개 OOF와 중심 cos),
         (b) B0 fold 1~4 행으로 4업데이트(건너뜀·s/행·메모리), (c) LoRA·머리 변화, 저장 → 다시 읽기(키·shape·dtype·값),
         A식 추론(LoRA 합침 fp16 forward) 32행 vs 학습 꼴 출력.
  fold   P0: 공개 f{fold} → 추가 행 1 epoch → B0 fold ≠ k 대회 행 1 epoch, 점검 6점, 저장, fold k 행 lp(학습 꼴 + A식).
  smoke  CPU: 작은 무작위 Qwen3 + 가짜 어댑터로 코드 길 확인(smoke_make.py가 만든 재료).
외부 자료: 베이스 Qwen/Qwen3-8B-Base(Apache 2.0), 시작 가중치 dhruvtibarewal/nlm-l24-adapters-v5 q8v5_f0(MIT, 10-25 판),
추가 행 blkbeansoymilk/ntl-v20h2-data v1(Open Pool 판 20, crtproduction, CC BY-SA 4.0).
"""
import argparse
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
LAYERS, KEEP, MAX_LEN = [2, 4, 6, 8, 12, 16, 20, 24], 24, 384
TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
CFG = dict(adapter_lr=5e-5, head_lr=5e-4, micro=3, accum=6, init_scale=256.0, extra_epochs=1, official_epochs=1,
           checks_extra=2, checks_official=3, seed=20261211, eval_bs=16, stop_h=0.0, hard_h=0.0, skip_stop=0.02,
           probe_updates=4, probe_rows=128, astyle_rows=32, head_drop=0.1, reserve_s=420)
T_START = time.time()
STATE = {'t0': T_START}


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
def stage_base(src, dst, keep=KEEP):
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
        for key in ('allow_tf32', 'allow_fp16_reduced_precision_reduction'):
            setattr(torch.backends.cuda.matmul, key, False)   # A 셀 23과 같음(fp16 reduced precision 끔)
        tok = AutoTokenizer.from_pretrained(base_dir)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        self.tok = tok
        cfg = AutoConfig.from_pretrained(base_dir)
        tc = cfg.text_config if hasattr(cfg, 'text_config') else cfg
        tc.num_hidden_layers = KEEP
        tc.use_cache = False
        if getattr(tc, 'layer_types', None) is not None:
            tc.layer_types = tc.layer_types[:KEEP]
        kw = dict(config=cfg, dtype=torch.float16)
        if self.cuda:
            kw['device_map'] = {'': device}
        model = AutoModel.from_pretrained(base_dir, **kw)
        if not self.cuda:
            model = model.to(device)
        for n in ('vision_tower', 'multi_modal_projector'):
            if getattr(model, n, None) is not None:
                setattr(model, n, None)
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
        mods = dict(model.named_modules())
        self.loras = OrderedDict()   # adapter key prefix -> wrapper
        for k in self.sd_keys:
            if '.lora_A.' not in k:
                continue
            name = k.replace('base_model.model.', '', 1).split('.lora_A.')[0]   # A 셀 23과 같은 이름 규칙
            if name not in mods and ('model.' + name) in mods:
                name = 'model.' + name
            parent, attr = name.rsplit('.', 1)
            base = mods[name]
            assert isinstance(base, nn.Linear) and attr in TARGETS, name
            w = self._lora(base)
            setattr(model.get_submodule(parent), attr, w)
            A, B = sd[k], sd[k.replace('.lora_A.', '.lora_B.')]
            assert A.shape == w.a.weight.shape and B.shape == w.b.weight.shape, (k, A.shape, B.shape)
            with torch.no_grad():
                w.a.weight.copy_(A.float())
                w.b.weight.copy_(B.float())
            self.loras[k.split('.lora_A.')[0]] = w
        assert 2 * len(self.loras) == len(self.sd_keys), (len(self.loras), len(self.sd_keys))
        # heads
        H = torch.load(str(self.adapter_dir / 'heads.pt'), map_location='cpu')
        assert not (self.adapter_dir / 'meta.json').exists(), 'q8v5 heads have no label meta (A LABELS order)'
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
        """공개 폴더와 같은 파일 셋: adapter_config.json(바이트 그대로), adapter_model.safetensors, heads.pt."""
        from safetensors.torch import save_file
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.adapter_dir / 'adapter_config.json', out_dir / 'adapter_config.json')
        save_file(self.lora_state(), str(out_dir / 'adapter_model.safetensors'), metadata={'format': 'pt'})
        self.torch.save(self.head_state(), str(out_dir / 'heads.pt'))
        return out_dir

    # --- forward
    def tokenize(self, texts):
        return [x if x else [self.tok.pad_token_id] for x in
                self.tok(list(texts), truncation=True, max_length=MAX_LEN)['input_ids']]   # A: EOS 없음(q8v5 spec)

    def _batch(self, seqs):
        torch = self.torch
        width = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), width), self.tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(seqs), width), dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, :len(s)] = torch.tensor(s)
            att[r, :len(s)] = 1
        return ids.to(self.device), att.to(self.device)

    def features(self, seqs):
        torch = self.torch
        ids, att = self._batch(seqs)
        with torch.autocast('cuda', dtype=torch.float16, enabled=self.cuda):
            hs = self.model(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states
        m = att.unsqueeze(-1).float()
        m[:, 0] = 0
        den = m.sum(1).clamp(min=1.0)
        return torch.cat([nm((hs[l].float() * m).sum(1) / den) for l, nm in zip(LAYERS, self.norms)], -1)

    def predict_lp(self, seqs, bs):
        """학습 꼴(LoRA 안 합침, autocast) plain 로그 확률 (n, 18), A LABELS 순서."""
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
        """A 셀 23 l24_predict와 같은 길: 저장한 어댑터를 fp16 가중치에 합침 → fp16 forward(autocast 없음) → CPU LayerNorm·heads.pt.
        끝나면 빼고(unmerge) LoRA 래퍼를 다시 켬. (fp16 합치기·빼기 반올림이 몸통에 남으므로 학습 끝 뒤에만 부름)"""
        torch, nn = self.torch, self.nn
        from safetensors.torch import load_file
        adapter_dir = Path(adapter_dir)
        acfg = json.loads((adapter_dir / 'adapter_config.json').read_text())
        scale = acfg['lora_alpha'] / acfg['r']
        sd = load_file(str(adapter_dir / 'adapter_model.safetensors'))
        deltas = []
        with torch.no_grad():
            for k, v in sd.items():
                if '.lora_A.' not in k:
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
        order = np.argsort([len(s) for s in seqs], kind='stable')
        Z = np.zeros((len(seqs), self.hid * len(LAYERS)), np.float32)
        try:
            with torch.no_grad():
                for s in range(0, len(order), bs):
                    b = order[s:s + bs]
                    ids, att = self._batch([seqs[i] for i in b])
                    hs = self.model(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states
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
    log(f'net ready on {device}: {len(net.loras)} LoRA modules (r {net.r}, scale {net.scale}), heads {len(net.head_keys)} tensors, '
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
def mode_probe(a, cfg):
    import torch
    from safetensors.torch import load_file
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(cfg=cfg, fold=a.fold)

    def dump():
        (out / 'probe.json').write_text(json.dumps(res, indent=1, default=float))
    STATE['dump'] = dump
    tr, y, fold, net = setup(a, cfg, train=True)
    res['load_s'] = time.time() - STATE['t0']
    dump()
    rng = np.random.RandomState(0)
    va = np.where(fold == a.fold)[0]
    rows_a = np.sort(rng.choice(va, min(cfg['probe_rows'], len(va)), replace=False))
    seqs_all = net.tokenize(tr.text.values)
    # (a) before any update
    t = time.time()
    lp0 = net.predict_lp([seqs_all[i] for i in rows_a], cfg['eval_bs'])
    res['infer_s_per_row'] = (time.time() - t) / len(rows_a)
    np.savez(out / 'probe_lp.npz', ids=tr.id.values[rows_a].astype(str), rows=rows_a, lp=lp0, labels=np.array(LABELS),
             y=tr.model.values[rows_a].astype(str))
    res['a'] = dict(rows=len(rows_a), argmax_acc=float((lp0.argmax(1) == y[rows_a]).mean()), finite=bool(np.isfinite(lp0).all()))
    log('(a) lp before updates saved:', res['a'], f'infer {res["infer_s_per_row"]:.3f} s/row')
    dump()
    # (b) a few updates on B0 fold != k rows
    trn = np.where(fold != a.fold)[0]
    batches = micro_batches(prompt_groups(tr.prompt_id.values, trn), cfg['micro'], np.random.default_rng(cfg['seed']))
    batches = batches[:cfg['probe_updates'] * cfg['accum']]
    before_b = {k: w.b.weight.detach().clone() for k, w in net.loras.items()}
    before_h = [p.detach().clone() for p in net.head_params()]
    if net.cuda:
        torch.cuda.reset_peak_memory_stats()
    st = train_phase(net, seqs_all, y, batches, cfg, None, 0, None, 'probe')
    res['b'] = dict(updates=st['updates'], rows=st['rows'], skipped=st['skipped'], loss=st['loss'], train_s_per_row=st['s_per_row'],
                    peak_gib=[torch.cuda.max_memory_allocated(i) / 2**30 for i in range(torch.cuda.device_count())] if net.cuda else [])
    log('(b) train:', res['b'])
    dump()
    # (c) change, save → reload, A-style path
    lora_delta = sum(float((w.b.weight.detach() - before_b[k]).float().norm() ** 2) for k, w in net.loras.items()) ** 0.5
    head_delta = sum(float((p.detach() - q).float().norm() ** 2) for p, q in zip(net.head_params(), before_h)) ** 0.5
    ad = net.save(out / 'probe_adapter')
    pub_sd = load_file(str(Path(a.adapter) / 'adapter_model.safetensors'))
    our_sd = load_file(str(ad / 'adapter_model.safetensors'))
    mem_sd = net.lora_state()
    pub_h = torch.load(str(Path(a.adapter) / 'heads.pt'), map_location='cpu')
    our_h = torch.load(str(ad / 'heads.pt'), map_location='cpu')
    mem_h = net.head_state()
    files_ok = (list(our_sd) == list(pub_sd) or set(our_sd) == set(pub_sd)) and \
        all(our_sd[k].shape == pub_sd[k].shape and our_sd[k].dtype == pub_sd[k].dtype for k in pub_sd) and \
        list(our_h) == list(pub_h) and all(our_h[k].shape == pub_h[k].shape and our_h[k].dtype == pub_h[k].dtype for k in pub_h)
    values_ok = all(torch.equal(our_sd[k], mem_sd[k]) for k in mem_sd) and all(torch.equal(our_h[k], mem_h[k]) for k in mem_h)
    cfg_same = (ad / 'adapter_config.json').read_bytes() == (Path(a.adapter) / 'adapter_config.json').read_bytes()
    rows_c = rows_a[:cfg['astyle_rows']]
    lp_train = net.predict_lp([seqs_all[i] for i in rows_c], cfg['eval_bs'])
    t = time.time()
    lp_a = net.astyle_lp(ad, [seqs_all[i] for i in rows_c], cfg['eval_bs'])
    cc = cos_centered(lp_train, lp_a)
    res['c'] = dict(lora_b_delta=lora_delta, head_delta=head_delta, files_ok=bool(files_ok), values_ok=bool(values_ok),
                    config_bytes_same=bool(cfg_same), n_lora_tensors=len(our_sd), n_head_tensors=len(our_h),
                    astyle_rows=len(rows_c), astyle_cos_min=float(cc.min()),
                    astyle_argmax_same=float((lp_train.argmax(1) == lp_a.argmax(1)).mean()),
                    astyle_prob_maxabs=float(np.abs(np.exp(lp_train) - np.exp(lp_a)).max()), astyle_s=time.time() - t)
    np.savez(out / 'probe_astyle.npz', rows=rows_c, lp_train=lp_train, lp_astyle=lp_a)
    log('(c)', res['c'])
    res['hours'] = (time.time() - STATE['t0']) / 3600
    ok_b = res['b']['skipped'] == 0 and all(np.isfinite(res['b']['loss']))
    ok_c = lora_delta > 0 and head_delta > 0 and files_ok and values_ok and cfg_same and res['c']['astyle_cos_min'] > 0.999
    res['kernel_verdict_bc'] = dict(b=bool(ok_b), c=bool(ok_c))
    dump()
    print(f'== Q8WS PROBE DONE (b) {"PASS" if ok_b else "FAIL"} (c) {"PASS" if ok_c else "FAIL"} (a) judged on server, '
          f'{res["hours"]:.3f} h ==', flush=True)


def mode_fold(a, cfg):
    import pandas as pd
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(cfg=cfg, fold=a.fold)

    def dump():
        (out / f'result_f{a.fold}.json').write_text(json.dumps(res, indent=1, default=float))
    STATE['dump'] = dump
    tr, y, fold, net = setup(a, cfg, train=True)
    res['load_s'] = time.time() - STATE['t0']
    rng = np.random.default_rng(cfg['seed'] + a.fold)
    va, trn = np.where(fold == a.fold)[0], np.where(fold != a.fold)[0]
    seqs_all = net.tokenize(tr.text.values)
    va_seq = [seqs_all[i] for i in va]

    def evaluate():
        return wba(y[va], net.predict_lp(va_seq, cfg['eval_bs']).argmax(1))
    tc = time.time()
    res['start_ba'] = evaluate()
    res['infer_s_per_row'] = (time.time() - tc) / len(va)
    log(f'CURVE start (public q8v5_f{a.fold}) B0 fold {a.fold} BA {res["start_ba"]:.4f} ({len(va)} rows, {res["infer_s_per_row"]:.3f} s/row)')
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
        phases['extra'] = train_phase(net, ex_seq, ex_y, batches, cfg, evaluate, cfg['checks_extra'], end, 'extra')
        res['phases'] = {k: {kk: vv for kk, vv in v.items() if kk != 'loss'} for k, v in phases.items()}
        dump()
    if not any(p.get('stopped') for p in phases.values()):
        batches = [b for _ in range(cfg['official_epochs']) for b in micro_batches(prompt_groups(tr.prompt_id.values, trn), cfg['micro'], rng)]
        log(f'official phase: {len(trn)} rows (B0 fold != {a.fold}), {len(batches)} micro batches')
        phases['official'] = train_phase(net, seqs_all, y, batches, cfg, evaluate, cfg['checks_official'], end, 'official')
    res['phases'] = {k: {kk: vv for kk, vv in v.items() if kk != 'loss'} for k, v in phases.items()}
    res['loss'] = {k: v['loss'] for k, v in phases.items()}
    res['complete'] = 'official' in phases and not phases['official']['stopped'] and \
        phases['official']['updates'] == phases['official']['planned']
    ad = net.save(out / f'q8v5ws_f{a.fold}')
    lp_train = net.predict_lp(va_seq, cfg['eval_bs'])
    res['final_ba'] = wba(y[va], lp_train.argmax(1))
    dump()
    lp_a = net.astyle_lp(ad, va_seq, cfg['eval_bs'])
    res['final_ba_astyle'] = wba(y[va], lp_a.argmax(1))
    res['astyle_cos_min'] = float(cos_centered(lp_train, lp_a).min())
    np.savez(out / f'q8ws_f{a.fold}_oof.npz', ids=tr.id.values[va].astype(str), rows=va, y=tr.model.values[va].astype(str),
             labels=np.array(LABELS), lp=lp_a, lp_train=lp_train, fold_rule='B0')
    res['hours'] = (time.time() - STATE['t0']) / 3600
    dump()
    print(f'== Q8WS P0 DONE fold {a.fold}: BA {res["final_ba_astyle"]:.4f} (A-style) / {res["final_ba"]:.4f} (train form), '
          f'start {res["start_ba"]:.4f}, complete {res["complete"]}, {res["hours"]:.2f} h ==', flush=True)


def mode_smoke(a, cfg):
    """CPU 작은 무작위 Qwen3 + 가짜 어댑터: probe 길과 fold 길(추가 행 몇 개)을 차례로."""
    cfg = dict(cfg, eval_bs=4, probe_rows=12, astyle_rows=6, adapter_lr=1e-3, head_lr=1e-2, checks_extra=2, checks_official=2)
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
    p.add_argument('--work', default='/tmp/qwen3-8b-base-24')
    p.add_argument('--stage', type=int, default=1)
    p.add_argument('--out', default='/kaggle/working/q8ws')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--t0', type=float, default=0.0)
    p.add_argument('--n_rows', type=int, default=0)
    p.add_argument('--config', default='')
    a = p.parse_args()
    cfg = dict(CFG)
    if a.config:
        cfg.update(json.loads(a.config))
    STATE['t0'] = a.t0 or T_START
    log('mode', a.mode, 'cfg', json.dumps(cfg))
    marker = {'probe': 'PROBE', 'fold': 'P0', 'smoke': 'SMOKE'}[a.mode]
    if cfg['hard_h']:
        def watchdog():
            while time.time() < STATE['t0'] + cfg['hard_h'] * 3600:
                time.sleep(5)
            try:
                if 'dump' in STATE:
                    STATE['dump']()
            finally:
                print(f'== Q8WS {marker} DONE (time stop: hard {cfg["hard_h"]} h from first cell, partial) ==', flush=True)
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
        print('== Q8WS FAIL', repr(e)[:300], flush=True)
        sys.exit(1)
    finally:
        gc.collect()


if __name__ == '__main__':
    main()
