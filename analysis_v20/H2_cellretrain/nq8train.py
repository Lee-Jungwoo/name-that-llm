"""v20-H2 다음 GPU 카드: A의 native Q8 칸을 **같은 구조·같은 출력 꼴**로 이어 학습(warm-start)한다.

구조는 A 셀 14 `native_q8.py`(커널 첫 셀이 바이트 그대로 씀)에서 상수(DEPTHS, SUFFIXES, RANK, SCALE, INSTRUCTION, TERMINAL)와
`windows`를 가져와 쓴다. 저장 파일 `trainables.safetensors`의 키·shape·dtype은 `NativeQ8.expected`와 같다(같은 이름 규칙으로 만듦).

모드
  probe  K0(≤ 0.2h): (1) 공개 fold0 가중치를 우리 망에 넣고 numeric_probes 24행 특징·plain 로짓과 견줌,
         (2) fold0 학습 행으로 몇 업데이트(초/행, GPU 메모리, 건너뜀, LoRA 변화), (3) 저장 → 키·shape 재검사, (4) 추론 초/행.
  fold   P0/5 fold: 공개 fold k에서 시작 → 추가 행(rows parquet) 1 epoch → 공식 fold k 학습 행 1 epoch,
         중간 점검 4번 이상(fold k 검증 행 plain BA), 끝에 trainables + OOF npz(native_q8.save 꼴) + calibration json(공개 값 그대로, 4장).
  smoke  CPU 작은 무작위 Qwen3(36층, hidden 64)로 코드 길만 확인(토크나이저 없이 무작위 id).

외부 가중치: 베이스 Qwen/Qwen3-Embedding-8B(Apache 2.0, Kaggle `qwen-lm/qwen-3-embedding/Transformers/8b/1`),
시작 가중치 = 공개 `lightningv08/ntl-olmo2-native24-final-inference-assets` 안 `ntl-native-q8-multidepth-fivefold-0679`
(원 작성자 CHEN Han / concyclics, 원 노트북 concyclics/0-679 v1).
"""
import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native_q8 as NQ  # noqa: E402  (A 셀 14 바이트 그대로)

LABEL_SMOOTH, CLASS_CAP, WD, WARMUP, CLIP = 0.05, 5.0, 0.01, 0.10, 1.0   # stage7_training.TRAINING_RECIPE
CFG = dict(adapter_lr=5e-5, head_lr=5e-4, micro=3, accum=6, init_scale=256.0, extra_epochs=1, official_epochs=1,
           checks=5, seed=20261210, eval_batch=4, stop_h=0.0, skip_stop=0.02)
T0 = time.time()


def log(*x):
    print(f'[{time.time() - T0:7.0f}s]', *x, flush=True)


def wba(y, pred, k=18):
    sup = np.bincount(y, minlength=k)
    hit = np.bincount(y, weights=(pred == y).astype(float), minlength=k)
    m = sup > 0
    return float(np.mean(hit[m] / sup[m]))


# ----------------------------------------------------------------------------------------------- network
class Net:
    """NativeQ8와 같은 모듈·이름. 차이: 학습 가능, 장치 지정 가능, gradient checkpointing."""

    def __init__(self, model, hidden, head_device, layers=36, train=True):
        import torch
        from torch import nn
        self.torch, self.nn = torch, nn
        self.model, self.hidden, self.head_device, self.layers = model, hidden, head_device, layers
        self.loras = {}
        for name, mod in list(model.named_modules()):
            if isinstance(mod, nn.Linear) and name.rsplit('.', 1)[-1] in NQ.SUFFIXES:
                parent, attr = name.rsplit('.', 1)
                w = self._lora(mod)
                setattr(model.get_submodule(parent), attr, w)
                self.loras[name] = w
        assert len(self.loras) == layers * len(NQ.SUFFIXES), len(self.loras)
        dev = head_device
        self.norms = nn.ModuleList([nn.LayerNorm(hidden, device=dev, dtype=torch.float32) for _ in NQ.DEPTHS])
        self.plain = nn.Linear(hidden * len(NQ.DEPTHS), 18, device=dev, dtype=torch.float32)
        self.centered = nn.Linear(hidden * len(NQ.DEPTHS), 18, device=dev, dtype=torch.float32)
        self.expected = {}
        for name, mod in self.loras.items():
            self.expected[f'encoder.backbone.base_model.model.{name}.lora_A.default.weight'] = mod.a.weight
            self.expected[f'encoder.backbone.base_model.model.{name}.lora_B.default.weight'] = mod.b.weight
        for prefix, m in (('norms', self.norms), ('plain', self.plain), ('centered', self.centered)):
            self.expected.update({f'{prefix}.{n}': p for n, p in m.named_parameters()})
        assert len(self.expected) == 2 * len(self.loras) + 2 * len(NQ.DEPTHS) + 4
        model.requires_grad_(False)
        if train:
            for p in self.expected.values():
                p.requires_grad_(True)
            model.config.use_cache = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            model.train()   # HF checkpointing only in training mode; Qwen3 dropout is 0
        else:
            model.eval()

    def _lora(self, base):
        torch, nn = self.torch, self.nn

        class TaskLoRA(nn.Module):   # NativeQ8._lora와 같은 꼴(a, b 이름·fp32·SCALE)
            def __init__(self, layer):
                super().__init__()
                self.base_layer = layer
                dev = layer.weight.device
                self.a = nn.Linear(layer.in_features, NQ.RANK, bias=False, device=dev, dtype=torch.float32)
                self.b = nn.Linear(NQ.RANK, layer.out_features, bias=False, device=dev, dtype=torch.float32)
                nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5))
                nn.init.zeros_(self.b.weight)

            def forward(self, x):
                result = self.base_layer(x)
                return (result + self.b(self.a(x.float())) * NQ.SCALE).to(result.dtype)

        return TaskLoRA(base)

    def params(self):
        lora = [p for m in self.loras.values() for p in (m.a.weight, m.b.weight)]
        heads = list(self.norms.parameters()) + list(self.plain.parameters()) + list(self.centered.parameters())
        return lora, heads

    def load_state(self, state):
        torch = self.torch
        assert set(state) == set(self.expected), (sorted(set(state) - set(self.expected))[:3], sorted(set(self.expected) - set(state))[:3])
        with torch.no_grad():
            for name, param in self.expected.items():
                assert state[name].shape == param.shape and state[name].dtype == torch.float32, name
                param.copy_(state[name].to(param.device))

    def state(self):
        return {k: v.detach().float().cpu().contiguous() for k, v in self.expected.items()}

    def features(self, ids, first_device):
        """NativeQ8._features와 같은 계산(오른쪽 채움, 마지막 진짜 토큰, 마지막 깊이 L2 정규화, 깊이마다 LayerNorm)."""
        torch = self.torch
        width = max(len(x) for x in ids)
        inp = torch.full((len(ids), width), NQ.TERMINAL, dtype=torch.long)
        att = torch.zeros((len(ids), width), dtype=torch.long)
        for r, x in enumerate(ids):
            inp[r, :len(x)] = torch.tensor(x)
            att[r, :len(x)] = 1
        out = self.model(input_ids=inp.to(first_device), attention_mask=att.to(first_device), output_hidden_states=True,
                         use_cache=False, return_dict=True)
        assert len(out.hidden_states) == self.layers + 1
        pos = att.sum(1) - 1
        rows = torch.arange(len(ids))
        parts = []
        for depth, norm in zip(NQ.DEPTHS, self.norms):
            hs = out.last_hidden_state if depth == self.layers else out.hidden_states[depth]
            pooled = hs[rows.to(hs.device), pos.to(hs.device)].float()
            if depth == self.layers:
                pooled = self.nn.functional.normalize(pooled, dim=-1)
            parts.append(norm(pooled.to(self.head_device)))
        return torch.cat(parts, dim=-1)


def stage_base(base, assets, work):
    """NativeQ8.__init__의 staging과 같음: 공개 assets/base 작은 파일 + 베이스 샤드 symlink."""
    origin, assets = Path(base), Path(assets)
    staged = Path(work) / 'native-q8-base'
    staged.mkdir(parents=True, exist_ok=True)
    index = json.loads((assets / 'base' / 'model.safetensors.index.json').read_text())
    for name in ['config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json', 'merges.txt', 'vocab.json']:
        if not (staged / name).exists():
            shutil.copyfile(assets / 'base' / name, staged / name)
    for name in sorted(set(index['weight_map'].values())):
        if not (staged / name).exists():
            try:
                os.symlink(origin / name, staged / name)
            except OSError:
                shutil.copyfile(origin / name, staged / name)
    return staged


def build_gpu(base, assets, work, train=True):
    import torch
    from transformers import AutoModel, AutoTokenizer
    for key in ('allow_tf32', 'allow_fp16_reduced_precision_reduction', 'allow_bf16_reduced_precision_reduction'):
        setattr(torch.backends.cuda.matmul, key, False)
    staged = stage_base(base, assets, work)
    cfg = json.loads((staged / 'config.json').read_text())
    layers, hidden = cfg['num_hidden_layers'], cfg['hidden_size']
    assert layers == 36
    gpus = torch.cuda.device_count()
    place = {'embed_tokens': 0, 'norm': gpus - 1, 'rotary_emb': gpus - 1}
    cut = 16 if gpus >= 2 else layers
    place.update({f'layers.{i}': 0 if i < cut else 1 for i in range(layers)})
    tok = AutoTokenizer.from_pretrained(staged, local_files_only=True)
    tok.padding_side = 'right'
    model = AutoModel.from_pretrained(staged, local_files_only=True, dtype=torch.float16, device_map=place, attn_implementation='sdpa')
    return Net(model, hidden, 'cuda:0', layers, train=train), tok, 'cuda:0'


def first_window(tok, texts):
    """학습은 첫 창만(INSTRUCTION + 글 앞 511 − 접두 토큰 + TERMINAL) = NQ.windows의 첫 줄."""
    seqs, owners, _ = NQ.windows(tok, texts)
    out, seen = [None] * len(texts), set()
    for s, o in zip(seqs, owners):
        if o not in seen:
            out[o] = s
            seen.add(o)
    return out


# ----------------------------------------------------------------------------------------------- training
def class_weights(labels, k=18, cap=CLASS_CAP):
    counts = np.bincount(labels, minlength=k)   # a class missing from a short run (probe) gets weight cap; never indexed
    w = np.minimum(len(labels) / (k * np.maximum(counts, 1)), cap)
    return (w / w[labels].mean()).astype(np.float32)


def micro_batches(groups, micro, rng):
    """같은 프롬프트 묶음 안에서 micro개씩(남는 1 ~ 2개는 그대로). 묶음 순서는 섞음."""
    out = []
    for g in rng.permutation(len(groups)):
        rows = rng.permutation(groups[g])
        out += [rows[i:i + micro] for i in range(0, len(rows), micro)]
    return [out[i] for i in rng.permutation(len(out))]


def train_phase(net, first, seqs, labels, batches, cfg, evaluate=None, n_checks=0, budget_end=None, tag=''):
    torch, nn = net.torch, net.nn
    lora, heads = net.params()
    opt = torch.optim.AdamW([{'params': lora, 'lr': cfg['adapter_lr']}, {'params': heads, 'lr': cfg['head_lr']}], weight_decay=WD)
    updates = math.ceil(len(batches) / cfg['accum'])
    warm = max(1, math.ceil(updates * WARMUP))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: (u + 1) / warm if u < warm else 0.5 * (1 + math.cos(math.pi * (u - warm) / max(1, updates - warm))))
    use_scaler = first.startswith('cuda')
    scaler = torch.amp.GradScaler('cuda', init_scale=cfg['init_scale']) if use_scaler else None
    cw = torch.tensor(class_weights(labels[np.concatenate(batches)]), device=net.head_device)
    ce = nn.CrossEntropyLoss(weight=cw, label_smoothing=LABEL_SMOOTH, reduction='sum')
    drop = nn.Dropout(0.1)
    check_at = set(int(round(updates * (i + 1) / n_checks)) for i in range(n_checks)) if n_checks else set()
    stats = dict(updates=0, skipped=0, rows=0, loss=[], seconds=0.0, curve=[])
    t_start = time.time()
    opt.zero_grad(set_to_none=True)
    for u in range(updates):
        group = batches[u * cfg['accum']:(u + 1) * cfg['accum']]
        n = sum(len(b) for b in group)
        total = 0.0
        for b in group:
            f = net.features([seqs[i] for i in b], first)
            y = torch.tensor(labels[b], device=net.head_device)
            loss = ce(net.plain(drop(f)), y)
            if len(b) >= 2:
                loss = loss + ce(net.centered(drop(f - f.mean(0, keepdim=True))), y)
            loss = loss / n
            assert torch.isfinite(loss), 'nonfinite loss'
            (scaler.scale(loss) if scaler else loss).backward()
            total += float(loss.detach())
        if scaler:
            scaler.unscale_(opt)
        gn = nn.utils.clip_grad_norm_(lora + heads, CLIP)
        if scaler:
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < before:
                stats['skipped'] += 1
        else:
            opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        stats['updates'] += 1
        stats['rows'] += n
        stats['loss'].append(round(total, 4))
        if (u + 1) % 20 == 0 or u == 0:
            el = time.time() - t_start
            log(f'{tag} update {u + 1}/{updates} loss {total:.4f} gnorm {float(gn):.3f} skipped {stats["skipped"]} '
                f'{el / max(1, stats["rows"]):.3f} s/row')
        if stats['updates'] >= 20 and stats['skipped'] > cfg['skip_stop'] * stats['updates']:
            log(f'{tag} STOP: skipped {stats["skipped"]}/{stats["updates"]} > {cfg["skip_stop"]:.0%} (fp16 overflow, 754657)')
            stats['stopped'] = 'skipped'
            break
        if evaluate is not None and (u + 1) in check_at:
            ba = evaluate()
            stats['curve'].append(dict(update=u + 1, rows=stats['rows'], ba=ba))
            log(f'{tag} CURVE update {u + 1}/{updates} rows {stats["rows"]} fold BA {ba:.4f}')
        if budget_end is not None and time.time() > budget_end:
            log(f'{tag} STOP: time budget')
            stats['stopped'] = 'time'
            break
    stats['seconds'] = time.time() - t_start
    stats['s_per_row'] = stats['seconds'] / max(1, stats['rows'])
    return stats


def predict(net, tok_or_seqs, texts, first, batch=4):
    """NQ.NativeQ8.predict와 같은 창 평균(한 fold). plain·centered 원 로짓 (n, 18)."""
    torch = net.torch
    seqs, owners, weights = NQ.windows(tok_or_seqs, texts) if texts is not None else tok_or_seqs
    order = sorted(range(len(seqs)), key=lambda i: (len(seqs[i]), seqs[i]))
    n = int(owners.max()) + 1
    vals = {'plain': np.zeros((n, 18)), 'centered': np.zeros((n, 18))}
    was = net.model.training
    net.model.eval()
    with torch.inference_mode():
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            feats = net.features([seqs[i] for i in idx], first)
            for name, head in (('plain', net.plain), ('centered', net.centered)):
                np.add.at(vals[name], owners[idx], head(feats).float().cpu().numpy().astype(np.float64) * weights[idx][:, None])
    if was:
        net.model.train()
    denom = np.bincount(owners, weights=weights, minlength=n)[:, None]
    return vals['plain'] / denom, vals['centered'] / denom


# ----------------------------------------------------------------------------------------------- modes
def load_official(data_dir, assets, fold):
    import pandas as pd
    train = pd.read_csv(Path(data_dir) / 'train.csv', dtype={'id': str})
    man = json.loads((Path(assets) / 'manifest.json').read_text())
    classes = man['classes']
    y = np.array([classes.index(m) for m in train.model])
    split = json.loads((Path(assets) / f'fold{fold}' / 'split.json').read_text())
    tr, va = np.asarray(split['training_rows']), np.asarray(split['validation_rows'])
    assert not set(train.prompt_id.iloc[tr]) & set(train.prompt_id.iloc[va])
    return train, y, tr, va, classes


def prompt_groups(train, rows):
    pid = train.prompt_id.values[rows]
    return [rows[pid == p] for p in np.unique(pid)]


def mode_fold(a, cfg):
    import pandas as pd
    import torch
    from safetensors.torch import load_file, save_file
    torch.manual_seed(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'] + a.fold)
    train, y, tr, va, classes = load_official(a.data, a.assets, a.fold)
    net, tok, first = build_gpu(a.base, a.assets, a.work, train=True)
    net.load_state(load_file(str(Path(a.assets) / f'fold{a.fold}' / 'trainables.safetensors')))
    log(f'warm start: public fold{a.fold} loaded ({len(net.expected)} tensors)')
    texts = train.text.fillna('').astype(str).tolist()
    va_win = NQ.windows(tok, [texts[i] for i in va])

    def evaluate():
        p, _ = predict(net, va_win, None, first, cfg['eval_batch'])
        return wba(y[va], p.argmax(1))

    base_ba = evaluate()
    log(f'CURVE start (public fold{a.fold}) fold BA {base_ba:.4f}')
    end = T0 + cfg['stop_h'] * 3600 if cfg['stop_h'] else None
    phases = []
    if a.rows and cfg['extra_epochs'] > 0:
        ex = pd.read_parquet(a.rows)
        assert {'text', 'model', 'prompt_group'} <= set(ex.columns)
        ex_y = np.array([classes.index(m) for m in ex.model])
        ex_seq = first_window(tok, ex.text.fillna('').astype(str).tolist())
        groups = [np.asarray(v) for v in ex.groupby('prompt_group').indices.values()]
        batches = [b for _ in range(cfg['extra_epochs']) for b in micro_batches(groups, cfg['micro'], rng)]
        log(f'extra phase: {len(ex)} rows, {len(groups)} prompt groups, {len(batches)} micro batches')
        phases.append(('extra', train_phase(net, first, ex_seq, ex_y, batches, cfg, evaluate, 2, end, 'extra')))
    tr_seq_all = first_window(tok, texts)
    groups = prompt_groups(train, tr)
    batches = [b for _ in range(cfg['official_epochs']) for b in micro_batches(groups, cfg['micro'], rng)]
    log(f'official phase: {len(tr)} rows, {len(groups)} prompts, {len(batches)} micro batches')
    phases.append(('official', train_phase(net, first, tr_seq_all, y, batches, cfg, evaluate, max(2, cfg['checks'] - 2), end, 'official')))
    out = Path(a.out)
    (out / f'fold{a.fold}').mkdir(parents=True, exist_ok=True)
    save_file(net.state(), str(out / f'fold{a.fold}' / 'trainables.safetensors'))
    p, c = predict(net, va_win, None, first, cfg['eval_batch'])
    final_ba = wba(y[va], p.argmax(1))
    np.savez(out / f'oof_fold{a.fold}.npz', ids=train.id.values[va].astype(str), rows=va, labels=np.asarray(classes),
             plain=p, centered=c, centered_bias=net.centered.bias.detach().cpu().numpy().astype(np.float64))
    pub = np.load(Path(a.assets) / 'oof_reference.npz')
    pub_ba = wba(y[va], pub['plain'][va].argmax(1))
    res = dict(fold=a.fold, start_ba=base_ba, final_ba=final_ba, public_oof_ba=pub_ba, delta=final_ba - pub_ba, cfg=cfg,
               phases={k: {kk: vv for kk, vv in v.items() if kk != 'loss'} for k, v in phases}, hours=(time.time() - T0) / 3600)
    (out / f'result_fold{a.fold}.json').write_text(json.dumps(res, indent=1))
    log(f'== FOLD {a.fold} DONE: BA {final_ba:.4f} vs public OOF {pub_ba:.4f} (Δ {final_ba - pub_ba:+.4f}), start {base_ba:.4f}, {res["hours"]:.2f} h')


def mode_probe(a, cfg):
    import torch
    from safetensors.torch import load_file, save_file
    torch.manual_seed(cfg['seed'])
    res = {}
    train, y, tr, va, classes = load_official(a.data, a.assets, 0)
    net, tok, first = build_gpu(a.base, a.assets, a.work, train=True)
    res['load_s'] = time.time() - T0
    net.load_state(load_file(str(Path(a.assets) / 'fold0' / 'trainables.safetensors')))
    # (1) parity with the public numeric probes
    pr = np.load(Path(a.assets) / 'fold0' / 'numeric_probes.npz')
    rows = pr['rows']
    texts = train.text.fillna('').astype(str).tolist()
    seqs = first_window(tok, [texts[i] for i in rows])
    net.model.eval()
    with torch.inference_mode():
        f = torch.cat([net.features(seqs[i:i + 4], first) for i in range(0, len(seqs), 4)]).float().cpu().numpy()
        pl = net.plain(torch.tensor(f, device=net.head_device)).float().cpu().numpy()
    net.model.train()
    ref, refp = pr['features'].astype(np.float64), pr['plain'].astype(np.float64)
    cos = (f * ref).sum(1) / (np.linalg.norm(f, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)
    res['parity'] = dict(feature_cos_min=float(cos.min()), feature_maxabs=float(np.abs(f - ref).max()),
                         plain_maxabs=float(np.abs(pl - refp).max()), argmax_same=float((pl.argmax(1) == refp.argmax(1)).mean()))
    log('parity', res['parity'])
    # (2) a few updates on fold-0 training rows
    rng = np.random.default_rng(cfg['seed'])
    groups = prompt_groups(train, tr)
    batches = micro_batches(groups, cfg['micro'], rng)[:a.probe_updates * cfg['accum']]
    before = {k: v.detach().clone() for k, v in net.expected.items() if 'lora_B' in k}
    seqs_all = first_window(tok, texts)
    torch.cuda.reset_peak_memory_stats()
    st = train_phase(net, first, seqs_all, y, batches, cfg, None, 0, None, 'probe')
    delta = sum(float((net.expected[k] - before[k]).float().norm() ** 2) for k in before) ** 0.5
    res['train'] = dict(updates=st['updates'], rows=st['rows'], skipped=st['skipped'], s_per_row=st['s_per_row'],
                        lora_b_delta=delta, loss=st['loss'],
                        peak_gb=[torch.cuda.max_memory_allocated(i) / 2 ** 30 for i in range(torch.cuda.device_count())])
    log('train', res['train'])
    # (3) save → reload with the same assertions as NativeQ8.load_fold
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(net.state(), str(out / 'probe_trainables.safetensors'))
    st2 = load_file(str(out / 'probe_trainables.safetensors'))
    ok = set(st2) == set(net.expected) and all(st2[k].shape == v.shape and st2[k].dtype == torch.float32 and torch.isfinite(st2[k]).all()
                                               for k, v in net.expected.items())
    res['save_reload_ok'] = bool(ok)
    (out / 'probe_trainables.safetensors').unlink()
    # (4) inference speed on 64 validation rows (window average, like A)
    t = time.time()
    p, _ = predict(net, tok, [texts[i] for i in va[:64]], first, cfg['eval_batch'])
    res['infer_s_per_row'] = (time.time() - t) / 64
    res['hours'] = (time.time() - T0) / 3600
    good = (res['parity']['feature_cos_min'] > 0.999 and res['parity']['argmax_same'] == 1.0 and res['train']['skipped'] <= 1
            and res['train']['lora_b_delta'] > 0 and ok)
    res['verdict'] = 'PASS' if good else 'FAIL'
    (out / 'probe.json').write_text(json.dumps(res, indent=1))
    log(f'== PROBE {res["verdict"]} ==', json.dumps({k: v for k, v in res.items() if k != 'train'}))


def mode_smoke(a, cfg):
    """CPU: 작은 무작위 Qwen3(36층)로 학습·저장·다시 읽기·키 규칙만 확인."""
    import torch
    from transformers import AutoModel, Qwen3Config
    torch.manual_seed(0)
    conf = Qwen3Config(vocab_size=151700, hidden_size=64, intermediate_size=96, num_hidden_layers=36, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=16, max_position_embeddings=1024)
    model = AutoModel.from_config(conf).float()
    net = Net(model, 64, 'cpu', 36, train=True)
    lora, heads = net.params()
    assert len(lora) == 2 * 36 * 7 and sum(p.numel() for p in heads) == 8 * 2 * 64 + 2 * (64 * 8 * 18 + 18)
    rng = np.random.default_rng(0)
    seqs = [list(rng.integers(0, 151000, rng.integers(20, 60))) + [NQ.TERMINAL] for _ in range(36)]
    labels = np.arange(36) % 18
    groups = [np.arange(i, i + 6) for i in range(0, 36, 6)]
    batches = micro_batches(groups, cfg['micro'], rng)
    cfg = dict(cfg, accum=2, adapter_lr=1e-3, head_lr=1e-2)
    pr_owners = np.arange(len(seqs))
    ev = lambda: wba(labels, predict(net, (seqs, pr_owners, np.ones(len(seqs))), None, 'cpu', 4)[0].argmax(1))
    b0 = {k: v.detach().clone() for k, v in net.expected.items()}
    st = train_phase(net, 'cpu', seqs, labels, batches, cfg, ev, 2, None, 'smoke')
    moved = sum(float((net.expected[k] - b0[k]).norm()) for k in b0 if 'lora_B' in k)
    assert st['updates'] == math.ceil(len(batches) / 2) and len(st['curve']) == 2 and moved > 0, (st, moved)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import load_file, save_file
    save_file(net.state(), str(out / 'smoke_trainables.safetensors'))
    st2 = load_file(str(out / 'smoke_trainables.safetensors'))
    net2 = Net(AutoModel.from_config(conf).float(), 64, 'cpu', 36, train=False)
    net2.load_state(st2)
    p1 = predict(net, (seqs, pr_owners, np.ones(len(seqs))), None, 'cpu', 4)[0]
    p2 = predict(net2, (seqs, pr_owners, np.ones(len(seqs))), None, 'cpu', 4)[0]
    assert np.abs(p1 - p2).max() > 0  # different random base → different logits, but load path works
    names = sorted(st2)
    assert names[0].startswith('centered.') and any(n.startswith('encoder.backbone.base_model.model.layers.0.self_attn.q_proj.lora_A.default') for n in names)
    (out / 'smoke_trainables.safetensors').unlink()
    log(f'== SMOKE OK: {st["updates"]} updates, curve {[round(c["ba"], 3) for c in st["curve"]]}, lora_B moved {moved:.4f}, '
        f'{len(names)} tensors, {st["s_per_row"]:.3f} s/row (CPU tiny)')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['probe', 'fold', 'smoke'])
    p.add_argument('--base', default='')
    p.add_argument('--assets', default='')
    p.add_argument('--data', default='')
    p.add_argument('--rows', default='')
    p.add_argument('--work', default='/kaggle/temp/nq8')
    p.add_argument('--out', default='/kaggle/working/nq8')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--probe_updates', type=int, default=4)
    p.add_argument('--config', default='')
    a = p.parse_args()
    cfg = dict(CFG)
    if a.config:
        cfg.update(json.loads(Path(a.config).read_text()))
    log('mode', a.mode, 'cfg', cfg)
    {'probe': mode_probe, 'fold': mode_fold, 'smoke': mode_smoke}[a.mode](a, cfg)


if __name__ == '__main__':
    main()
