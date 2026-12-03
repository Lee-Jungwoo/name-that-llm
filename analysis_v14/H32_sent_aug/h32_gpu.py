"""실험 14-H32 GPU 스크립트: name_that_llm_v11_H4.ipynb의 셀을 exec해서 DeBERTa Stage 2를 군마다 다시 학습하고 검증 fold를 예측합니다.

설계: analysis_v14/H32_sent_aug/design.md 3.1(군), 3.2(Stage 2 설정), 3.3(실행 순서·멈춤), 4장 ③(순서 민감도), 6장(본 단계).
틀: analysis_v14/H30_tta/h30_gpu.py (load_cells, run_cells, FOLD_CELL: oof_v4 fold 강제, 풀 읽기 끔, matplotlib 끔).
amp는 치환하지 않습니다(Kaggle T4는 노트북 "auto"가 fp16을 고름; 로그 "연산 정밀도 torch.float16"으로 확인).

사용: python h32_gpu.py <p0|main|merge> [군:시드 ...] [--folds 0,1]
  군: C0 (원본, 2 epoch) · H32 (원본 + shuf + crop, 2 epoch) · C0r (원본, 6 epoch) · H32sh (원본 + shuf, 2 epoch). 시드 42 또는 1042.
  p0   : 기본 fold 0. 군마다 학습 -> fold 검증 원본 로짓 [n × 18] + 섞은 검증판(rng [3232, i]) 로짓. 군이 끝날 때마다 저장.
  main : (P0 참 + S1 승인 뒤에만) 기본 fold 1~4, 섞은 검증판 없음.
  merge: WORK의 군별 fold 0 파일을 h32_fold0_logits.npz 하나로 모음 (ids, y, rows, <군_시드>, <군_시드>_shufval, shufval_changed).
시드 규칙 (설계 3.1): 시드 42 -> seed_offset 0 (배치 seed 42, 43), 1042 -> seed_offset 1000 (1042, 1043). 학습 직전
  torch.manual_seed · torch.cuda.manual_seed_all · np.random.seed(시드). 모든 군은 같은 Stage 1b 가중치(헤드 포함)에서 시작.
증강 행 (설계 2장, A4): fold k 학습 행(src_row ∈ 학습 행)의 변형만 붙이고 누수를 assert. 순서 = 원본(train.csv 순) 뒤 변형(parquet 순).
설정 덮어쓰기 (CFG, 설계 3.2 허용 차이): deb_grad_ckpt=True, deb_stage2_budget_h=1.5, deb_file_tag="v14h32".
환경 변수: NTL_INPUT, NTL_WORK, NTL_DEB_MODEL(없으면 노트북 find_deberta), NTL_FOLD_REF, H32_STAGE1, H32_AUG_DIR(h32_aug.parquet·manifest.json),
  H32_CELLS(셀 원문 JSON; 없으면 저장소의 노트북), NTL_STOP_AT(epoch 초; 넘으면 끝난 군까지만 저장하고 멈춤),
  H32_SMOKE_STEPS(smoke: 학습 행을 이 스텝 수에 맞게 줄이고 검증 중간 점은 64행으로; 예측은 전체), H32_V11_OOF(있으면 ids·y·fold 대조).
끝 표시: "== H32 GPU DONE ==", 실패 "== H32 FAIL ==" (Traceback 포함).
"""
import builtins
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
T_START = time.time()
STAGE1_MD5 = "7e8c71a25a23d3d0ec04957bab563d6c"
V11_OOF_MD5 = "0a60a248727c24690b0f29f8a5097108"

CELL_KEYS = [("setup", "import gc, glob, json"), ("data", "COMP = locate_competition_dir()"), ("folds", "cv_folds = list("),
             ("lora_defs", "import torch\nfrom torch import nn"), ("deb_defs", "# v11-H4: 파일 이름을 deb_file_tag로")]

FOLD_CELL = '''cv_folds = list(StratifiedGroupKFold(CFG["n_folds"], shuffle=True, random_state=CFG["seed"]).split(train, y, groups))
# h32_gpu.py (h30_gpu.py와 같음): fold는 Kaggle 커널의 분할(oof_v4.npz의 fold)을 그대로 씁니다 (quick_cv는 하지 않음).
_fr = os.environ.get("NTL_FOLD_REF") or str(find_optional("oof_v4.npz"))
_z = np.load(_fr, allow_pickle=True)
assert (_z["y"] == y).all() and (_z["prompt_id"] == groups).all()
_f = np.zeros(len(train), dtype=int)
for _k, (_, _b) in enumerate(cv_folds):
    _f[_b] = _k
print("StratifiedGroupKFold가 Kaggle 커널 분할(oof_v4 fold)과 같은가:", bool((_f == _z["fold"]).all()), "| scikit-learn", __import__("sklearn").__version__, "|", _fr)
cv_folds = [(np.where(_z["fold"] != k)[0], np.where(_z["fold"] == k)[0]) for k in range(CFG["n_folds"])]
print("fold별 검증 행 수:", [len(b) for _, b in cv_folds])
'''
POOL_OLD = 'pool_path = find_optional("ntl_open_pool.parquet")'
POOL_NEW = 'pool_path = None  # h32_gpu.py: 풀은 Stage 1에만 씀 (Stage 1b 가중치에서 시작)'
PLT_OLD = "import matplotlib.pyplot as plt\n"
PLT_NEW = "plt = None  # h32_gpu.py: 그림을 그리지 않음\n"
CFG_OVERRIDE = dict(deb_grad_ckpt=True, deb_stage2_budget_h=1.5, deb_file_tag="v14h32")

# 설계 3.1 군: (학습 데이터, epoch)
ARMS = {"C0": (("orig",), 2), "H32": (("orig", "shuf", "crop"), 2), "C0r": (("orig",), 6), "H32sh": (("orig", "shuf"), 2)}
SEEDS = {42: 0, 1042: 1000}  # 시드 -> seed_offset


def say(*a):
    print(f"[{(time.time() - T_START) / 60:6.1f}분]", *a, flush=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def set_env_defaults():
    d = dict(NTL_INPUT=str(ROOT / "data"), NTL_WORK=str(ROOT / "out/v14/H32/work"), NTL_FOLD_REF=str(ROOT / "analysis_v4/oof_v4.npz"),
             H32_STAGE1=str(ROOT / "out/v11/H4/ntl_deb_v11h4_stage1.pt"), H32_AUG_DIR=str(ROOT / "out/v14/H32/aug"))
    if (ROOT / "out/v11/H4/kaggle_ds/ntl_deb_base").exists():
        d["NTL_DEB_MODEL"] = str(ROOT / "out/v11/H4/kaggle_ds/ntl_deb_base")
    if (ROOT / "out/v11/H4/ntl_deb_v11h4_oof.npz").exists():
        d["H32_V11_OOF"] = str(ROOT / "out/v11/H4/ntl_deb_v11h4_oof.npz")
    for k, v in d.items():
        os.environ.setdefault(k, v)
    Path(os.environ["NTL_WORK"]).mkdir(parents=True, exist_ok=True)


def load_cells():
    if os.environ.get("H32_CELLS"):
        cells = json.loads(Path(os.environ["H32_CELLS"]).read_text(encoding="utf-8"))
        assert [k for k, _ in CELL_KEYS] == list(cells), list(cells)
        for key, prefix in CELL_KEYS:
            assert cells[key].startswith(prefix), key
        return cells
    nb = json.load(open(ROOT / "name_that_llm_v11_H4.ipynb", encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    out = {}
    for key, prefix in CELL_KEYS:
        hits = [s for s in code if s.startswith(prefix)]
        assert len(hits) == 1, (key, len(hits))
        out[key] = hits[0]
    return out


def run_cells(cfg_override=None, verbose=True):
    """노트북 셀을 차례로 exec. 설정 셀 뒤에 CFG를 덮어쓰고(파일 이름이 DeBERTa 함수 셀에서 정해지므로 그 전에), 두 줄을 치환합니다."""
    cells = load_cells()
    g = {"__name__": "__main__", "__builtins__": builtins}
    for key, _ in CELL_KEYS:
        src = cells[key]
        if key == "folds":
            src = FOLD_CELL
        elif key == "setup":
            assert src.count(PLT_OLD) == 1, "설정 셀 matplotlib 치환 대상이 1개가 아님"
            src = src.replace(PLT_OLD, PLT_NEW)
        elif key == "data":
            assert src.count(POOL_OLD) == 1, "데이터 셀 치환 대상이 1개가 아님"
            src = src.replace(POOL_OLD, POOL_NEW)
        exec(compile(src, f"<{key}>", "exec"), g)
        if key == "setup":
            ov = dict(CFG_OVERRIDE if cfg_override is None else cfg_override)
            g["CFG"].update(ov)
            if verbose:
                print("h32_gpu.py CFG 덮어쓰기:", ov, flush=True)
    g["device"] = g["pick_device"]()
    return g


def parse_arm(s):
    name, seed = s.split(":")
    seed = int(seed)
    assert name in ARMS and seed in SEEDS, s
    return name, seed


def load_aug(g):
    """h32_aug.parquet을 읽고 manifest md5와 같은지 assert. 반환: DataFrame."""
    import pandas as pd
    d = Path(os.environ["H32_AUG_DIR"])
    man = json.loads((d / "manifest.json").read_text())
    m = md5(d / "h32_aug.parquet")
    say(f"증강 파일 {d / 'h32_aug.parquet'} md5 {m} (manifest {man['md5']}) -> {'같음' if m == man['md5'] else '다름'} | 행 {man['rows']:,} "
        f"(shuf {man['shuf']:,}, crop {man['crop']:,})")
    assert m == man["md5"], "증강 파일 md5 ≠ manifest"
    aug = pd.read_parquet(d / "h32_aug.parquet")
    train = g["train"]
    assert len(aug) == man["rows"]
    assert (aug.id.values == train.id.astype(str).values[aug.src_row.values]).all(), "증강 id ≠ train id[src_row]"
    assert (aug.model.values == train.model.values[aug.src_row.values]).all(), "증강 라벨 ≠ 원본 라벨"
    return aug


def arm_data(g, aug, name, k):
    """군 name의 fold k Stage 2 학습 데이터 (texts, labels, src_rows). 원본 = fold k 학습 행(train.csv 순), 그 뒤 변형(parquet 순)."""
    import numpy as np
    a, b = g["cv_folds"][k]
    kinds = ARMS[name][0]
    texts = list(g["train"].text.values[a])
    labels = list(g["y"][a])
    src = list(a)
    variants = [v for v in kinds if v != "orig"]
    if variants:
        sel = aug[aug.src_row.isin(a) & aug.variant.isin(variants)]
        # A4: 붙이는 변형의 src_row가 모두 fold k 학습 행이고, 검증 행과 겹침 0
        assert np.isin(sel.src_row.values, a).all() and not np.isin(sel.src_row.values, b).any(), "증강 누수 (A4)"
        # A4 내용 점검 (src_row와 무관): 붙이는 변형이 검증 지문의 섞기(단어 다중집합 같음)나 자르기(부분 문자열)가 아님
        vtexts = list(g["train"].text.values[b])
        vsig = {tuple(sorted(t.split())) for t in vtexts}
        vjoin = "\n".join(vtexts)
        hit = [i for i, (v, t) in enumerate(zip(sel.variant.values, sel.text.values))
               if (v == "shuf" and tuple(sorted(t.split())) in vsig) or (v == "crop" and t in vjoin)]
        assert not hit, f"증강 누수 (A4, 내용): 검증 지문에서 나온 변형 {len(hit)}개"
        texts += sel.text.tolist()
        labels += list(g["y"][sel.src_row.values])
        src += list(sel.src_row.values)
        lab = sel.model.map(g["L2I"]).values
        assert (lab == g["y"][sel.src_row.values]).all()
        say(f"  [{name} fold {k}] 원본 {len(a):,} + 변형 {len(sel):,} ({', '.join(f'{v} {int((sel.variant == v).sum()):,}' for v in variants)}) "
            f"= {len(texts):,}행 | A4 누수 0건 (검증 행 {len(b)}개와 src_row 겹침 없음)")
    return texts, np.asarray(labels), np.asarray(src)


def smoke_subset(texts, labels, src, steps, epochs, bs, accum, np):
    """smoke: n_steps가 steps가 되게 행을 줄임 (가장 긴 16행 + rng 0 무작위). 메모리 최대치를 보려고 긴 행을 넣습니다."""
    n = max(bs * accum, int(steps * bs * accum / epochs))
    lens = np.array([len(t) for t in texts])
    longest = np.argsort(-lens)[:16]
    rest = np.setdiff1d(np.arange(len(texts)), longest)
    pick = np.sort(np.concatenate([longest, np.random.default_rng(0).choice(rest, max(0, n - 16), replace=False)]))
    return [texts[i] for i in pick], labels[pick], src[pick]


def curve_tail(path, stage):
    """deb_train_stage 곡선 csv에서 이 단계의 줄들 (검증 곡선 10점 + 마지막 skipped·overflow)."""
    import csv
    if not Path(path).exists():
        return []
    with open(path) as f:
        return [r for r in csv.DictReader(f) if r["stage"] == stage]


def run_arm(g, model, dtok, stage1_state, aug, name, seed, k, shuf_val, smoke_steps, out_dir):
    import numpy as np
    import torch
    CFG, train, y = g["CFG"], g["train"], g["y"]
    a, b = g["cv_folds"][k]
    epochs = ARMS[name][1]
    offset = SEEDS[seed]
    tag = f"{name}_{seed}"
    texts, labels, src = arm_data(g, aug, name, k)
    val_t, val_y = train.text.values[b].tolist(), y[b]
    if smoke_steps:
        texts, labels, src = smoke_subset(texts, labels, src, smoke_steps, epochs, CFG["deb_batch_size"], CFG["deb_grad_accum"], np)
        vi = np.random.default_rng(1).choice(len(b), 64, replace=False)
        val_t, val_y = [val_t[i] for i in vi], val_y[vi]
        say(f"  smoke: 학습 행 {len(texts)}개, 검증 중간 점 64행")
    stage = f"deb-stage2-fold{k}-{tag}"
    g["DEB_CURVE_FILE"] = f"deb_curve_v14h32_{tag}_f{k}.csv"  # deb_train_stage가 이 이름을 전역에서 읽음 (군마다 따로)
    curve = g["WORK_DIR"] / g["DEB_CURVE_FILE"]
    model.load_state_dict(stage1_state)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    say(f"[{tag}] fold {k} 학습 시작: 군 {name}, 시드 {seed} (seed_offset {offset}, torch·numpy 시드 {seed}), epoch {epochs}, 행 {len(texts):,}")
    t = time.time()
    fin = g["deb_train_stage"](model, dtok, g["device"], texts, labels, epochs, CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], stage,
                               val=(val_t, val_y), val_points=CFG["deb_val_points"][1], seed_offset=offset)
    secs = time.time() - t
    if not fin:
        say(f"[{tag}] fold {k}: 시간 예산 또는 NTL_STOP_AT에 걸려 끝나지 않음 -> 저장하지 않음")
        return None
    t = time.time()
    logits = g["deb_predict"](model, dtok, g["device"], train.text.values[b])
    p_secs = time.time() - t
    res = dict(logits=logits.astype(np.float32))
    if shuf_val is not None:
        res["shufval"] = g["deb_predict"](model, dtok, g["device"], shuf_val).astype(np.float32)
    rows = curve_tail(curve, stage)
    last = rows[-1] if rows else {}
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else float("nan")
    n_steps = epochs * math.ceil(math.ceil(len(texts) / CFG["deb_batch_size"]) / CFG["deb_grad_accum"])
    info = dict(arm=name, seed=seed, seed_offset=offset, fold=k, epochs=epochs, n_rows=len(texts), n_aug=int(len(texts) - len(a)) if not smoke_steps else None,
                n_steps=n_steps, train_secs=secs, predict_secs=p_secs, gpu_peak_gib=peak, skipped=int(last.get("skipped", -1) or -1),
                overflow=int(last.get("overflow", -1) or -1), curve=rows, smoke_steps=smoke_steps,
                nonfinite=int((~np.isfinite(logits)).sum()), src_rows_md5=hashlib.md5(np.asarray(src, dtype=np.int64).tobytes()).hexdigest())
    ba = g["balanced_accuracy_score"](y[b], logits.argmax(1))
    say(f"[{tag}] fold {k}: 학습 {secs / 60:.1f}분 | 예측 {len(b)}행 {p_secs:.1f}초 | 단독 BA {ba:.4f}"
        + (f" | 섞은 검증판 BA {g['balanced_accuracy_score'](y[b], res['shufval'].argmax(1)):.4f}, 1순위 일치 "
           f"{float((res['shufval'].argmax(1) == logits.argmax(1)).mean()):.4f}" if shuf_val is not None else "")
        + f" | GPU 최대 {peak:.2f}GiB | 비정상 손실 건너뜀 {info['skipped']}, fp16 overflow {info['overflow']} | NaN/inf {info['nonfinite']}")
    f = out_dir / f"h32_{tag}_f{k}.npz"
    np.savez(str(f) + ".tmp.npz", rows=b, ids=train.id.astype(str).values[b].astype("U"), y=y[b], **res)
    os.replace(str(f) + ".tmp.npz", f)
    (out_dir / f"h32_{tag}_f{k}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    say(f"[{tag}] 저장 {f.name} (md5 {md5(f)})")
    return info


def main_train(mode, arm_args, folds):
    import numpy as np
    import torch
    set_env_defaults()
    from h32_aug import shuf_eval_text
    g = run_cells()
    CFG, device, train, y = g["CFG"], g["device"], g["train"], g["y"]
    smoke_steps = int(os.environ.get("H32_SMOKE_STEPS", "0"))
    if device.type != "cuda":
        assert smoke_steps, "GPU가 필요합니다 (CPU는 H32_SMOKE_STEPS smoke에서만)"
    W = g["WORK_DIR"]
    stop_at = float(os.environ.get("NTL_STOP_AT", "inf"))
    say("장치:", torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "| torch", torch.__version__, "| transformers",
        __import__("transformers").__version__, "| deb_amp", CFG["deb_amp"], "| grad ckpt", CFG["deb_grad_ckpt"], "| stage2 budget",
        CFG["deb_stage2_budget_h"], "| 멈춤", time.strftime("%F %T", time.localtime(stop_at)) if math.isfinite(stop_at) else "없음",
        "| CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
    arms = [parse_arm(s) for s in arm_args]
    say(f"모드 {mode} | 군 {[f'{n}_{s}' for n, s in arms]} | fold {folds}" + (f" | smoke {smoke_steps}스텝" if smoke_steps else ""))
    s1 = Path(os.environ["H32_STAGE1"])
    s1_md5 = md5(s1)
    say(f"시작 가중치 {s1} md5 {s1_md5} (기대 {STAGE1_MD5}) -> {'같음' if s1_md5 == STAGE1_MD5 else '다름'}")
    if not smoke_steps:
        assert s1_md5 == STAGE1_MD5
    fref = np.load(os.environ["NTL_FOLD_REF"], allow_pickle=True)["fold"]
    for k, (_, b) in enumerate(g["cv_folds"]):
        assert (np.where(fref == k)[0] == b).all()
    v11p = os.environ.get("H32_V11_OOF")
    if v11p and Path(v11p).exists():
        zv = np.load(v11p)
        assert (zv["ids"] == train.id.astype(str).values).all() and (zv["y"] == y).all() and (zv["fold"] == fref).all(), "V11 OOF ids/y/fold ≠"
        b0 = g["cv_folds"][0][1]
        say(f"V11 OOF ({v11p}, md5 {md5(v11p)}): ids·y·fold = train·oof_v4 | V11 fold 0 단독 BA "
            f"{g['balanced_accuracy_score'](y[b0], zv['oof'][b0].argmax(1)):.4f} (기대 0.6019)")
    aug = load_aug(g)
    model, dtok = g["build_deberta"](g["find_deberta"](), device)
    g["load_deb"](model, s1)
    stage1_state = g["deb_state"](model, half=False)
    out_dir = W
    done = []
    for k in folds:
        b = g["cv_folds"][k][1]
        shuf_val = None
        if mode == "p0":
            sv = [shuf_eval_text(train.text.values[i], int(i)) for i in b]
            shuf_val = [t for t, _ in sv]
            changed = np.array([c for _, c in sv])
            np.save(out_dir / f"h32_shufval_changed_f{k}.npy", changed)
            say(f"fold {k} 섞은 검증판: {len(b)}행 중 섞인 행 {int(changed.sum())} (섞을 수 없어 원본 그대로 {int((~changed).sum())})")
        for name, seed in arms:
            if time.time() > stop_at:
                say(f"멈춤: NTL_STOP_AT이 지나 {name}_{seed} fold {k}부터 하지 않습니다.")
                break
            info = run_arm(g, model, dtok, stage1_state, aug, name, seed, k, shuf_val, smoke_steps, out_dir)
            if info is None:
                break
            done.append(f"{name}_{seed}_f{k}")
    say(f"끝난 군·fold: {done}")
    say(f"== H32 GPU DONE == {(time.time() - T_START) / 60:.1f}분")


def main_merge(work):
    """군별 fold 0 파일 -> h32_fold0_logits.npz (설계 S3 스펙 2단계 6)."""
    import numpy as np
    W = Path(work)
    files = sorted(W.glob("h32_*_f0.npz"))
    out = {}
    for f in files:
        z = np.load(f)
        tag = f.name[len("h32_"):-len("_f0.npz")]
        if "rows" not in out:
            out.update(rows=z["rows"], ids=z["ids"], y=z["y"])
        assert (z["rows"] == out["rows"]).all() and (z["ids"] == out["ids"]).all()
        out[tag] = z["logits"]
        if "shufval" in z.files:
            out[f"{tag}_shufval"] = z["shufval"]
    ch = W / "h32_shufval_changed_f0.npy"
    if ch.exists():
        out["shufval_changed"] = np.load(ch)
    info = {f.name[len("h32_"):-len("_f0.json")]: json.loads(f.read_text()) for f in sorted(W.glob("h32_*_f0.json"))}
    np.savez(W / "h32_fold0_logits.npz", **out)
    (W / "h32_fold0_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(f"merge: {W / 'h32_fold0_logits.npz'} 키 {sorted(out)} (md5 {md5(W / 'h32_fold0_logits.npz')})", flush=True)


if __name__ == "__main__":
    argv = sys.argv[1:]
    mode = argv[0] if argv else ""
    assert mode in ("p0", "main", "merge"), mode
    try:
        if mode == "merge":
            main_merge(argv[1] if len(argv) > 1 else os.environ.get("NTL_WORK", str(ROOT / "out/v14/H32/work")))
        else:
            folds = [0] if mode == "p0" else [1, 2, 3, 4]
            rest = []
            i = 1
            while i < len(argv):
                if argv[i] == "--folds":
                    folds = [int(v) for v in argv[i + 1].split(",")]
                    i += 2
                else:
                    rest.append(argv[i])
                    i += 1
            main_train(mode, rest, folds)
    except BaseException:
        traceback.print_exc()
        print("== H32 FAIL ==", flush=True)
        sys.exit(1)
