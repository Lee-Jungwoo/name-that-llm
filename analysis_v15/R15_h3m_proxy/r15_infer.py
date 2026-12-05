"""재는 일 v15-R15 (design.md 3장): H3m 어댑터 10개로 검증 행과 대리 행 로짓을 nf4-bf16으로 추론합니다. 학습 없음.

모델 올리기·추론은 analysis_v15/H3_qwen8b_l24/train_h3.py의 원문을 읽어 필요한 대입문·정의만 exec합니다(식을 새로 쓰지 않음).
원문에서 바꾸는 줄은 하나: build_classifier의 "bf16 GPU 전제" assert를 지움(T4도 PC와 같은 bf16으로, design.md 3.1).

환경 변수
  R15_SRC        train_h3.py 경로
  R15_IN         입력 폴더: r15_inputs.parquet, r15_pc_ref.npz, 어댑터 ntl_lora_v15h3_fold{k}_s{seed}.pt
  R15_OUT        산출 폴더: r15_s{seed}_f{k}.npz, r15_plan.json, r15_run.json
  NTL_BASE_MODEL Qwen3-8B-Base 폴더
  R15_VM_START   VM을 잡은 유닉스 시각, R15_STOP_AT 멈출 유닉스 시각(VM_START + 2.9시간), R15_PICK_CAP_H 표본 정하기 상한(2.80)
  R15_CPU_CHECK  "1"이면 CPU 점검(작은 가짜 모델). NTL_CFG로 h3_expect 등을 덮어씀(원문의 CFG.update 줄)
  R15_FAKE_R     CPU 점검 전용: 표본 정하기에 쓸 가짜 초/행
끝 표시(줄 맨 앞): "== R15 INFER DONE ==", 이어 할 멈춤 "== R15 STOP ==" (종료 코드 3), 실패 "== R15 FAIL ==" (종료 코드 1).
"""
import ast
import gc
import glob
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
import types
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

FAIL_MARK = "== R15 FAIL =="


def _excepthook(tp, val, tb):
    traceback.print_exception(tp, val, tb)
    print(f"{FAIL_MARK} {tp.__name__}: {val}", flush=True)
    sys.exit(1)


sys.excepthook = _excepthook
T0 = time.time()
SRC_PATH = Path(os.environ["R15_SRC"])
IN, OUT = Path(os.environ["R15_IN"]), Path(os.environ["R15_OUT"])
OUT.mkdir(parents=True, exist_ok=True)
VM_START = float(os.environ.get("R15_VM_START", T0))
STOP_AT = float(os.environ.get("R15_STOP_AT", VM_START + 2.9 * 3600))
PICK_CAP_H = float(os.environ.get("R15_PICK_CAP_H", "2.80"))
# VM 2 고침(12-06, S1 승인): 이어 하는 VM은 STOP_H가 2.9보다 작으므로 표본 상한을 STOP_H − 0.1로 낮춤 (STOP_H 2.9이면 2.80 그대로)
PICK_CAP_H = min(PICK_CAP_H, (STOP_AT - VM_START) / 3600 - 0.1)
CPU_CHECK = os.environ.get("R15_CPU_CHECK") == "1"
SEEDS, FOLDS = (42, 1042), (0, 1, 2, 3, 4)
ORDER = [(s, k) for k in FOLDS for s in SEEDS]  # fold 0(시드 42, 1042) -> fold 1 -> ... (H3k와 같음)
LADDER = ("B", "B1", "H41")
AGREE_MIN = 0.98


def el_h():
    return (time.time() - VM_START) / 3600


def say(msg):
    print(f"[R15 {time.strftime('%H:%M:%S')} | VM {el_h():.2f}h] {msg}", flush=True)


# ---------------------------------------------------------------- 1. train_h3.py 원문에서 대입문·정의를 꺼내 exec
SRC = SRC_PATH.read_text(encoding="utf-8")
SRC_MD5 = hashlib.md5(SRC.encode()).hexdigest()
ASSIGNS = ("STRUCTS", "STAGE_CFG", "CFG", "LABELS", "TOK_STATS", "TOK_CACHE", "BAD_LOGITS")
DEFS = ("LoRALinear", "add_lora", "StyleClassifier", "load_trunk", "build_classifier", "check_backbone_config", "set_grad_ckpt",
        "make_batches", "tokenize_all", "collate", "predict_logits", "load_lora")
CAP_LINE = '        assert torch.cuda.get_device_capability(0)[0] >= 8, "H3은 bf16 GPU(3060)를 전제로 합니다."\n'
LINES = SRC.splitlines(keepends=True)


def seg(node):
    start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])  # 데코레이터(@torch.no_grad()) 포함
    return "".join(LINES[start - 1:node.end_lineno])


picked, updates = {}, []
for node in ast.parse(SRC).body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ASSIGNS:
        assert node.targets[0].id not in picked, node.targets[0].id
        picked[node.targets[0].id] = seg(node)
    elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in DEFS:
        assert node.name not in picked, node.name
        picked[node.name] = seg(node)
    elif (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
          and isinstance(node.value.func.value, ast.Name) and node.value.func.value.id == "CFG" and node.value.func.attr == "update"):
        updates.append(seg(node))
assert set(picked) == set(ASSIGNS) | set(DEFS), sorted(set(ASSIGNS) | set(DEFS) - set(picked))
assert len(updates) == 3 and "STRUCTS[ARGS.struct]" in updates[0] and "STAGE_CFG" in updates[1] and "NTL_CFG" in updates[2], updates
assert picked["build_classifier"].count(CAP_LINE) == 1, "치환할 assert 줄이 원문에 없습니다."
picked["build_classifier"] = picked["build_classifier"].replace(CAP_LINE, "        pass  # R15: T4(sm 7.5)도 PC와 같은 bf16 autocast (design.md 3.1)\n")

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

G = dict(__name__="__r15__", ARGS=types.SimpleNamespace(stage="main", struct="L18A"), CHECKS={}, ROOT=Path("."), os=os, re=re, math=math, time=time,
         json=json, gc=gc, glob=glob, hashlib=hashlib, np=np, pd=pd, Path=Path, nullcontext=nullcontext, torch=torch, nn=nn, F=F,
         balanced_accuracy_score=balanced_accuracy_score)
for name in ("STRUCTS", "STAGE_CFG", "CFG"):
    exec(compile(picked[name], f"<train_h3 {name}>", "exec"), G)
for u in updates:
    exec(compile(u, "<train_h3 CFG.update>", "exec"), G)
for name in ("LABELS", "TOK_STATS", "TOK_CACHE", "BAD_LOGITS"):
    exec(compile(picked[name], f"<train_h3 {name}>", "exec"), G)
G["K"] = len(G["LABELS"])
for name in DEFS:
    exec(compile(picked[name], f"<train_h3 {name}>", "exec"), G)
CFG, LABELS, K = G["CFG"], G["LABELS"], G["K"]
say(f"train_h3.py md5 {SRC_MD5} | 원문 exec: 대입 {len(ASSIGNS)}개 + CFG.update 3줄 + 정의 {len(DEFS)}개 | 치환 1줄(build_classifier bf16 GPU assert) | "
    f"struct {CFG['struct']} keep {CFG['keep_layers']} depths {CFG['depths']} echo {CFG['echo_input']} max_len {CFG['max_len']} "
    f"predict_batch {CFG['predict_batch_size']} quant_4bit {CFG['quant_4bit']} lora_pool_mode {CFG['lora_pool_mode']} grad_ckpt {CFG['lora_grad_ckpt']}")
assert CFG["struct"] == "L18A" and CFG["lora_pool_mode"] == "full" and CFG["predict_batch_size"] == 16 and CFG["max_len"] == 384 and CFG["echo_input"] is True

# ---------------------------------------------------------------- 2. 입력
inp = pd.read_parquet(IN / "r15_inputs.parquet")
val = inp[inp.kind == "val"].reset_index(drop=True)
px = inp[inp.kind == "proxy"].reset_index(drop=True)
ref = np.load(IN / "r15_pc_ref.npz")
assert [str(v) for v in ref["labels"]] == LABELS
assert (ref["ids"] == val.id.values).all() and (ref["fold"] == val.fold.values).all() and (ref["y"] == val.y.values).all()
PX_KEEP = dict(B=np.ones(len(px), dtype=bool), B1=((px.part == 0) | (px.tier == 1)).values, H41=(px.part == 0).values)
SIZES = {n: int(m.sum()) for n, m in PX_KEEP.items()}
say(f"입력: 검증 행 {len(val):,} (fold별 {np.bincount(val.fold).tolist()}), 대리 행 {len(px):,} (표본 크기 {SIZES}) | PC OOF 시드 {ref['seeds'].tolist()}")


def pick_proxy(el, r, n_left, n_val, load_s, sizes, cap_h, n_models):
    """design.md 3.3: P(N) = 경과 + [남은 모델 × (검증 행 × r + 읽기 초) + 모델 수 × N × r] / 3600 ≤ cap_h인 첫 표본. 없으면 None."""
    est = {nm: el + (n_left * (n_val * r + load_s) + n_models * n * r) / 3600 for nm, n in sizes}
    return next((nm for nm, _ in sizes if est[nm] <= cap_h), None), est


# ---------------------------------------------------------------- 3. 판독기
device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
env = dict(torch=torch.__version__, device=str(device), cpu_check=CPU_CHECK)
try:
    import transformers
    env["transformers"] = transformers.__version__
    import bitsandbytes as bnb
    env["bitsandbytes"] = bnb.__version__
except ImportError as e:
    env["import_error"] = str(e)
if device.type == "cuda":
    env.update(gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)), gpu_total_gib=torch.cuda.get_device_properties(0).total_memory / 2**30)
else:
    assert CPU_CHECK, "GPU가 없습니다."
say(f"환경 {env}")
base_dir = os.environ["NTL_BASE_MODEL"]
t = time.time()
model, tok = G["build_classifier"](base_dir, device)  # 원문: load_trunk(nf4, 계산 bf16) -> T2 점검 -> LoRA -> 머리 -> gradient checkpointing
model.eval()
amp = model.amp_dtype
say(f"판독기 올림 {time.time() - t:.1f}초 | autocast {amp} | T2 {G['CHECKS'].get('T2')}")
if device.type == "cuda":
    assert amp == torch.bfloat16 and G["CHECKS"]["T2"]["n_linear4bit"] == 126
    l4 = [m for m in model.trunk.modules() if isinstance(m, bnb.nn.Linear4bit)]
    qs = l4[0].weight.quant_state
    say(f"nf4 확인: Linear4bit {len(l4)}개, quant_type {qs.quant_type}, 계산 dtype {l4[0].compute_dtype}, double quant {qs.nested}, 임베딩 {model.trunk.embed_tokens.weight.dtype}")
    assert qs.quant_type == "nf4" and l4[0].compute_dtype == torch.bfloat16 and qs.nested
    torch.cuda.reset_peak_memory_stats()
CHECK_KEYS = ("struct", "echo_input", "echo_sep", "keep_layers", "depths", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id", "lora_pool_mode")


def load_adapter(seed, k):
    p = IN / f"ntl_lora_v15h3_fold{k}_s{seed}.pt"
    md5 = hashlib.md5(p.read_bytes()).hexdigest()
    ck = torch.load(p, map_location="cpu", weights_only=True)
    assert int(ck["seed"]) == seed and int(ck["fold"]) == k and list(ck["labels"]) == LABELS, (p, ck["seed"], ck["fold"])
    bad = {key: (ck["cfg"].get(key), CFG[key]) for key in CHECK_KEYS if ck["cfg"].get(key) != CFG[key]}
    assert not bad, f"{p.name} cfg가 다릅니다: {bad}"
    want = {n for n, q in model.named_parameters() if q.requires_grad}
    assert set(ck["state"]) == want, f"{p.name}: 학습 파라미터 키가 다릅니다 ({len(set(ck['state']) ^ want)}개)"
    G["load_lora"](model, p)  # 원문
    model.eval()
    return md5


def timed_predict(texts, tag):
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.time()
    out = G["predict_logits"](model, tok, device, texts, tag=tag)  # 원문 (길이순 배치 16)
    if device.type == "cuda":
        torch.cuda.synchronize()
    assert G["BAD_LOGITS"].get(tag, 0) == 0, f"{tag}: 비정상 로짓 {G['BAD_LOGITS'][tag]}행"
    return out, time.time() - t


# ---------------------------------------------------------------- 4. fold 모델마다
plan_p = OUT / "r15_plan.json"
plan = json.load(open(plan_p)) if plan_p.exists() else None
recs, low = [], False
if plan is not None:
    say(f"이어 하기: r15_plan.json {plan}")
for i, (seed, k) in enumerate(ORDER):
    fp = OUT / f"r15_s{seed}_f{k}.npz"
    rows = np.where(val.fold.values == k)[0]
    if fp.exists():  # 이어 하기: 받아 둔 파일은 다시 하지 않음
        z = np.load(fp)
        assert int(z["seed"]) == seed and int(z["fold"]) == k and (z["val_idx"] == rows).all()
        recs.append(json.loads(str(z["rec"])))
        low |= recs[-1]["agree"] < AGREE_MIN
        say(f"s{seed} fold {k}: 저장된 {fp.name}를 씀 (일치 {recs[-1]['agree']:.4f}, 대리 {recs[-1]['px_rows']}행)")
        continue
    if i > 0 and recs:
        avg = float(np.mean([r["model_s"] for r in recs]))
        if time.time() + avg > STOP_AT:
            say(f"멈춤: 지금 + fold 모델 평균 {avg / 60:.1f}분 > STOP_AT ({time.strftime('%H:%M:%S', time.localtime(STOP_AT))})")
            json.dump(dict(env=env, recs=recs, plan=plan, stop=True), open(OUT / "r15_run.json", "w"), indent=1)
            print("== R15 STOP ==", flush=True)
            sys.exit(3)
    t_model = time.time()
    t = time.time()
    md5 = load_adapter(seed, k)
    load_s = time.time() - t
    vl, val_s = timed_predict(val.text.values[rows].tolist(), f"val_s{seed}_f{k}")
    pc = ref[f"oof_s{seed}"][rows]
    yy = val.y.values[rows]
    rec = dict(seed=seed, fold=k, md5=md5, load_s=load_s, val_rows=int(len(rows)), val_s=val_s, agree=float((vl.argmax(1) == pc.argmax(1)).mean()),
               n_diff=int((vl.argmax(1) != pc.argmax(1)).sum()), ba=float(balanced_accuracy_score(yy, vl.argmax(1))),
               ba_pc=float(balanced_accuracy_score(yy, pc.argmax(1))), maxdiff=float(np.abs(vl - pc).max()), meandiff=float(np.abs(vl - pc).mean()))
    say(f"s{seed} fold {k}: 어댑터 md5 {md5} 읽기 {load_s:.1f}초 | 검증 {len(rows)}행 {val_s:.1f}초 ({val_s / len(rows):.4f}초/행) BA {rec['ba']:.4f} (PC {rec['ba_pc']:.4f}) | "
        f"PC OOF와 1순위 일치 {rec['agree']:.4f} (다른 행 {rec['n_diff']}), 로짓 최대 차이 {rec['maxdiff']:.4g}, 평균 {rec['meandiff']:.4g}")
    if rec["agree"] < AGREE_MIN and not low:
        low = True
        say(f"R15 RECHECK LOW: s{seed} fold {k} 일치 {rec['agree']:.4f} < {AGREE_MIN} -> 이 뒤 fold 모델은 대리를 끄고 검증 행만 (design.md 3.4)")
    if plan is None:  # design.md 3.3: 첫 fold 모델의 검증 행 속도로 표본을 정함
        r = float(os.environ.get("R15_FAKE_R", val_s / len(rows)))
        pick, est = pick_proxy(el_h(), r, len(ORDER) - 1, len(rows), load_s, [(n, SIZES[n]) for n in LADDER], PICK_CAP_H, len(ORDER))
        plan = dict(pick=pick, r=r, elapsed_h=el_h(), est_h=est, sizes=SIZES, cap_h=PICK_CAP_H, load_s=load_s)
        json.dump(plan, open(plan_p, "w"), indent=1)
        say(f"대리 표본 정하기: {r:.4f}초/행, 경과 {el_h():.2f}시간, 예상 " + ", ".join(f"{n} {SIZES[n]:,}행 {est[n]:.2f}시간" for n in LADDER)
            + f" (상한 {PICK_CAP_H}시간) -> {pick or '대리 끔'}")
    pxl, px_s, px_idx = None, None, np.zeros(0, dtype=int)
    if plan["pick"] is not None and not low:
        px_idx = np.where(PX_KEEP[plan["pick"]])[0]
        pxl, px_s = timed_predict(px.text.values[px_idx].tolist(), f"px_s{seed}_f{k}")
        say(f"s{seed} fold {k}: 대리 {plan['pick']} {len(px_idx):,}행 {px_s:.1f}초 ({px_s / len(px_idx):.4f}초/행) | 단독 대리 BA {balanced_accuracy_score(px.y.values[px_idx], pxl.argmax(1)):.4f}")
    rec.update(px_set=plan["pick"] if pxl is not None else None, px_rows=int(len(px_idx)), px_s=px_s, model_s=time.time() - t_model, end_h=el_h(),
               skip_px_low=bool(low and plan["pick"] is not None))
    recs.append(rec)
    tmp = OUT / f".r15_s{seed}_f{k}.tmp.npz"
    np.savez(tmp, seed=seed, fold=k, val_idx=rows, val_ids=val.id.values[rows].astype("U"), val=vl, px_idx=px_idx,
             px_ids=px.id.values[px_idx].astype("U"), px=pxl if pxl is not None else np.zeros((0, K), np.float32), labels=np.array(LABELS), rec=json.dumps(rec))
    os.replace(tmp, fp)  # 다 쓴 뒤 이름을 바꿈(받는 쪽이 쓰는 중인 파일을 받지 않게)
    say(f"s{seed} fold {k}: 저장 {fp.name} | 모델 합 {rec['model_s'] / 60:.1f}분")

# ---------------------------------------------------------------- 5. 요약
n = sum(r["val_rows"] for r in recs)
summ = dict(models=len(recs), rows=n, agree=float(sum(r["agree"] * r["val_rows"] for r in recs) / n), min_agree=min(r["agree"] for r in recs),
            n_diff=sum(r["n_diff"] for r in recs), all_ge_98=all(r["agree"] >= AGREE_MIN for r in recs),
            px_models=sum(r["px_rows"] > 0 for r in recs), px_set=plan["pick"])
if device.type == "cuda":
    env.update(peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30, peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
json.dump(dict(env=env, recs=recs, plan=plan, summary=summ, src_md5=SRC_MD5, stop=False), open(OUT / "r15_run.json", "w"), indent=1)
say(f"요약: fold 모델 {summ['models']}개 검증 {n:,}행, 1순위 일치 {summ['agree']:.4f} (최소 {summ['min_agree']:.4f}, 다른 행 {summ['n_diff']}), 모두 ≥ 0.98 {summ['all_ge_98']} | "
    f"대리 {summ['px_set']} fold 모델 {summ['px_models']}개 | GPU 최대 {env.get('peak_alloc_gib', float('nan')):.2f}GiB")
print("== R15 INFER DONE ==", flush=True)
