"""S2 설계용 GPU 점검 (이 PC RTX 3060): DeBERTa-v3-large(사전학습) 한 스텝 메모리와 실제 풀 배치 처리 속도.

H4 레시피(마이크로 배치 8 x 누적 2, fp16 autocast + GradScaler, mean pooling, AdamW, 본체 lr / 헤드 x20)를 그대로 흉내 냅니다.
1) 가짜 토큰 384·512 길이, 마이크로 배치 8, gradient checkpointing 끔/켬 -> 최대 메모리, 스텝 시간
2) 풀에서 뽑은 실제 지문 2,000개를 make_batches(길이 묶음)로 -> 행/초 (grad ckpt 끔·켬 중 메모리 되는 쪽)
출력: out/v14/H49/s2_feas.json
"""
import json, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer

ROOT = Path(sys.argv[1])
BASE = ROOT / "out/v14/H49/base/deberta-v3-large"
dev = torch.device("cuda")
res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}


class Clf(nn.Module):
    def __init__(s, bb):
        super().__init__(); s.bb = bb; s.drop = nn.Dropout(0.1); s.head = nn.Linear(bb.config.hidden_size, 18)

    def forward(s, ids, m):
        with torch.autocast("cuda", dtype=torch.float16):
            h = s.bb(input_ids=ids, attention_mask=m).last_hidden_state
        h = h.float(); mm = m.unsqueeze(-1).float()
        return s.head(s.drop((h * mm).sum(1) / mm.sum(1).clamp(min=1)))


def build(ckpt):
    bb = AutoModel.from_pretrained(BASE).float()
    if ckpt:
        bb.gradient_checkpointing_enable()
    model = Clf(bb).to(dev)
    model.train()  # HF gradient checkpointing은 학습 모드에서만 켜짐
    hp = list(model.head.parameters()); hid = {id(p) for p in hp}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in hid], "lr": 2e-5},
                             {"params": hp, "lr": 4e-4}], weight_decay=0.01)
    return model, opt, torch.amp.GradScaler("cuda")


def step(model, opt, sc, batches):
    for ids, m in batches:  # 누적 2
        y = torch.randint(0, 18, (ids.shape[0],), device=dev)
        loss = F.cross_entropy(model(ids, m), y, label_smoothing=0.05)
        sc.scale(loss / len(batches)).backward()
    sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True)


tok = AutoTokenizer.from_pretrained(ROOT / "out/v11/H4/kaggle_ds/ntl_deb_base")
for ckpt in [True]:  # 끔(no ckpt)은 try2(eval 모드 = ckpt 꺼짐) 로그: L384 15.63GiB, L512 19.48GiB (12GB 넘음, 공유 메모리로 넘침)
    for L in [384, 512]:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        key = f"dummy_L{L}_ckpt{int(ckpt)}"
        try:
            model, opt, sc = build(ckpt)
            mk = lambda: (torch.randint(5, 1000, (8, L), device=dev), torch.ones(8, L, dtype=torch.long, device=dev))
            step(model, opt, sc, [mk(), mk()])  # 첫 스텝(옵티마 상태 생성)
            torch.cuda.synchronize(); t = time.time()
            for _ in range(3):
                step(model, opt, sc, [mk(), mk()])
            torch.cuda.synchronize()
            res[key] = dict(peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                            reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2), sec_per_step=round((time.time() - t) / 3, 3))
        except torch.OutOfMemoryError as e:
            res[key] = dict(oom=True)
        print(key, res[key], flush=True)
        try:
            del model, opt, sc
        except NameError:
            pass
        import gc; gc.collect(); torch.cuda.empty_cache()

# 실제 풀 지문 처리 속도
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text"]).sample(2000, random_state=0)
ids_list = [np.asarray(s, dtype=np.int32) for s in tok(pool.text.tolist(), truncation=True, max_length=512)["input_ids"]]
lens = np.array([len(s) for s in ids_list])
res["pool_tok_len"] = {q: float(np.percentile(lens, q)) for q in [50, 90, 99, 100]}
res["pool_tok_len"]["mean"] = float(lens.mean()); res["pool_tok_trunc_frac"] = float((lens >= 512).mean())


def make_batches(lengths, bs, seed):
    order = np.arange(len(lengths)); rng = np.random.default_rng(seed); rng.shuffle(order); out = []
    for i in range(0, len(order), bs * 50):
        ch = order[i:i + bs * 50]; ch = ch[np.argsort(lengths[ch])]; out += [ch[j:j + bs] for j in range(0, len(ch), bs)]
    rng.shuffle(out); return out


def coll(idx):
    seqs = [ids_list[i] for i in idx]; w = max(map(len, seqs))
    ids = torch.zeros((len(seqs), w), dtype=torch.long); m = torch.zeros((len(seqs), w), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.from_numpy(s); m[r, :len(s)] = 1
    return ids.to(dev), m.to(dev)


for ckpt in [True]:  # 끔(no ckpt)은 try2(eval 모드 = ckpt 꺼짐) 로그: L384 15.63GiB, L512 19.48GiB (12GB 넘음, 공유 메모리로 넘침)
    key = f"pool_ckpt{int(ckpt)}"
    if res.get(f"dummy_L512_ckpt{int(ckpt)}", {}).get("oom"):
        res[key] = "skip (512 OOM)"; continue
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model, opt, sc = build(ckpt)
    bl = make_batches(lens, 8, 42)
    step(model, opt, sc, [coll(bl[0]), coll(bl[1])])
    torch.cuda.synchronize(); t = time.time(); n = 0
    for i in range(2, len(bl) - 1, 2):
        step(model, opt, sc, [coll(bl[i]), coll(bl[i + 1])]); n += len(bl[i]) + len(bl[i + 1])
    torch.cuda.synchronize(); dt = time.time() - t
    res[key] = dict(rows=n, sec=round(dt, 1), rows_per_sec=round(n / dt, 2), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(key, res[key], flush=True)
    del model, opt, sc
    import gc; gc.collect(); torch.cuda.empty_cache()

Path(ROOT / "out/v14/H49").mkdir(parents=True, exist_ok=True)
json.dump(res, open(ROOT / "out/v14/H49/s2_feas.json", "w"), indent=1)
print(json.dumps(res, indent=1))
