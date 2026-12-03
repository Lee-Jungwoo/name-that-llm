"""실험 14-H30 GPU 스크립트: name_that_llm_v11_H4.ipynb의 셀을 모듈처럼 exec해서 Stage 2를 다시 만들고(B0), LayerNorm만 비지도 적응(A)합니다.

설계: analysis_v14/H30_tta/design.md 3.1(Stage 2 다시 만들기), 3.2(적응 주 설정), 3.4(변형), 4.1(P0 실행), 5장(본 단계).
틀: analysis_v14/H23_topic_grl/h23_train.py (load_cells, run_cells, FOLD_CELL: oof_v4 fold 강제).

모드
  p0   : Stage 2 fold 0 -> B0 로짓 -> 적응 A + 변형 9개(A_s1, A_s2, A_m3_d0~d4, A_ent, A_lr5) -> 시간 재기. (설계 4.1)
  main : (P0 참 + 승인 뒤에만) Stage 2 fold 1~4 -> B0, A, A_s1. fold 0은 P0 로짓 그대로. OOF 3개를 v11 형식으로 저장. (설계 5장)
쓰는 노트북 셀(코드 셀 첫 줄로 찾음): 설정, 데이터(풀 읽기를 끔), fold(oof_v4 fold), LoRA 함수(make_batches·F·pick_device), DeBERTa 함수.
노트북 코드 치환 (각각 assert count == 1):
  - 설정 셀: import matplotlib.pyplot as plt -> plt = None (그림 안 그림, 이 PC venv에 matplotlib 없음)
  - 데이터 셀: pool_path = None (풀은 Stage 1에만 쓰고, Stage 1은 저장된 Stage 1b 가중치에서 시작하므로 필요 없음)
  - DeBERTa 함수 셀: amp를 float16으로 고정 (v11은 T4 fp16; 노트북 "auto"는 cc >= 8에서 bf16을 고름)
설정 덮어쓰기 (CFG): deb_grad_ckpt=True(수치 같음), deb_stage2_budget_h=2.0(멈춤 조건), deb_file_tag="v14h30"(파일 이름만).
환경 변수 기본값: NTL_INPUT=data, NTL_WORK=out/v14/H30, NTL_DEB_MODEL=out/v11/H4/kaggle_ds/ntl_deb_base, NTL_FOLD_REF=analysis_v4/oof_v4.npz,
  H30_STAGE1=out/v11/H4/ntl_deb_v11h4_stage1.pt, H30_M(적응 마이크로 배치, 기본 8), H30_BUDGET_H(시작부터 멈춤까지, 기본 2.5).
끝 표시: "== H30 P0 GPU DONE ==" / "== H30 MAIN GPU DONE ==", 실패는 Traceback 또는 "== H30 FAIL ==".
"""
import builtins
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T_START = time.time()
STAGE1_MD5 = "7e8c71a25a23d3d0ec04957bab563d6c"
V11_OOF_MD5 = "0a60a248727c24690b0f29f8a5097108"

CELL_KEYS = [("setup", "import gc, glob, json"), ("data", "COMP = locate_competition_dir()"), ("folds", "cv_folds = list("),
             ("lora_defs", "import torch\nfrom torch import nn"), ("deb_defs", "# v11-H4: 파일 이름을 deb_file_tag로")]

FOLD_CELL = '''cv_folds = list(StratifiedGroupKFold(CFG["n_folds"], shuffle=True, random_state=CFG["seed"]).split(train, y, groups))
# h30_gpu.py (h23_train.py와 같음): fold는 Kaggle 커널의 분할(oof_v4.npz의 fold)을 그대로 씁니다 (quick_cv는 하지 않음).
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
POOL_NEW = 'pool_path = None  # h30_gpu.py: 풀은 Stage 1에만 씀 (Stage 1b 가중치에서 시작)'
PLT_OLD = "import matplotlib.pyplot as plt\n"
PLT_NEW = "plt = None  # h30_gpu.py: 그림을 그리지 않음 (이 PC venv에 matplotlib 없음)\n"
AMP_OLD = "amp = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16"
AMP_NEW = "amp = torch.float16  # h30_gpu.py: v11(T4)과 같은 fp16 autocast + GradScaler로 고정"
CFG_OVERRIDE = dict(deb_grad_ckpt=True, deb_stage2_budget_h=2.0, deb_file_tag="v14h30")

# 설계 3.2 주 설정과 3.4 변형 (주 설정에서 하나씩만 바꿈)
MAIN = dict(steps=30, B=32, lam=1.0, lr=1e-4, seed=0, subset=None)
VARIANTS = [("A", {}), ("A_s1", dict(seed=1)), ("A_s2", dict(seed=2))] + \
           [(f"A_m3_d{d}", dict(subset=d)) for d in range(5)] + [("A_ent", dict(lam=0.0)), ("A_lr5", dict(lr=5e-4))]


def say(*a):
    print(f"[{(time.time() - T_START) / 60:6.1f}분]", *a, flush=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def set_env_defaults():
    d = dict(NTL_INPUT=str(ROOT / "data"), NTL_WORK=str(ROOT / "out/v14/H30"), NTL_DEB_MODEL=str(ROOT / "out/v11/H4/kaggle_ds/ntl_deb_base"),
             NTL_FOLD_REF=str(ROOT / "analysis_v4/oof_v4.npz"))
    for k, v in d.items():
        os.environ.setdefault(k, v)
    Path(os.environ["NTL_WORK"]).mkdir(parents=True, exist_ok=True)


def load_cells():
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
        elif key == "deb_defs":
            assert src.count(AMP_OLD) == 1, "DeBERTa 셀 amp 치환 대상이 1개가 아님"
            src = src.replace(AMP_OLD, AMP_NEW)
        exec(compile(src, f"<{key}>", "exec"), g)
        if key == "setup":
            ov = dict(CFG_OVERRIDE if cfg_override is None else cfg_override)
            g["CFG"].update(ov)
            if verbose:
                print("h30_gpu.py CFG 덮어쓰기:", ov, flush=True)
    g["device"] = g["pick_device"]()
    g["holdout_idx"] = g["cv_folds"][0][1]
    return g


# ---------------------------------------------------------------- 적응 (설계 3.2)
def ln_params(model, torch):
    """model.backbone 안의 모든 torch.nn.LayerNorm 모듈의 weight·bias."""
    ps = []
    for m in model.backbone.modules():
        if isinstance(m, torch.nn.LayerNorm):
            ps += [p for p in (m.weight, m.bias) if p is not None]
    return ps


def batch_plan(n, B, steps, seed, np):
    """적응 집합(크기 n)의 위치 순열을 np.random.default_rng(seed)로 섞어 앞에서부터 B개씩. 남은 행이 B개보다 적으면
    (한 순열 안에서 반복 없이 B개를 못 채우면) 그 나머지는 버리고 새 순열을 뽑습니다(같은 rng)."""
    rng = np.random.default_rng(seed)
    perm, pos, out = rng.permutation(n), 0, []
    for _ in range(steps):
        if pos + B > n:
            perm, pos = rng.permutation(n), 0
        out.append(perm[pos:pos + B])
        pos += B
    return out


def entropy_terms(logits, F, torch):
    """p = softmax(로짓)(온도 1, fp32), 행별 엔트로피 H(p_i)."""
    lp = F.log_softmax(logits.float(), dim=1)
    p = lp.exp()
    return p, -(p * lp).sum(1)


def set_ln_only(model, torch):
    """LayerNorm weight·bias만 requires_grad=True. 반환: 그 파라미터 목록."""
    lnp = ln_params(model, torch)
    ln_ids = {id(p) for p in lnp}
    for p in model.parameters():
        p.requires_grad_(id(p) in ln_ids)
    return lnp


def step_grads(g, model, ids_list, idx, lam, m, scaler):
    """적응 한 스텝의 ①·② (기울기를 .grad에 누적; zero_grad는 부르는 쪽이 함).
    ① idx(B개)를 마이크로 배치 m개씩 no_grad forward해 p̄를 구하고, ② 같은 마이크로 배치마다 대리 손실
    (1/B) Σ_{i∈m} [H(p_i) + λ (log p̄_detached + 1)·p_i]를 역전파. 반환: (행별 H(p_i) 텐서, H(p̄))."""
    torch, F = g["torch"], g["F"]
    device, pad = next(model.parameters()).device, g["_pad_id"]
    micro = [idx[i:i + m] for i in range(0, len(idx), m)]
    with torch.no_grad():  # ①
        ps, hs = [], []
        for mb in micro:
            ids, mask = g["deb_collate"](ids_list, mb, pad, device)
            p, h = entropy_terms(model(ids, mask), F, torch)
            ps.append(p)
            hs.append(h)
        P, H = torch.cat(ps), torch.cat(hs)
        pbar = P.mean(0)
        lpbar = torch.log(pbar.clamp_min(1e-30))
        Hbar = float(-(pbar * lpbar).sum())
        coef = lam * (lpbar + 1.0)  # ∂(−λ H(p̄))/∂p̄_c = −λ ∂H/∂p̄_c = λ (log p̄_c + 1)
    for mb in micro:  # ②
        ids, mask = g["deb_collate"](ids_list, mb, pad, device)
        p, h = entropy_terms(model(ids, mask), F, torch)
        sur = (h.sum() + (p * coef).sum()) / len(idx)
        scaler.scale(sur).backward()
    return H, Hbar


def adapt(g, model, ids_list, rows, steps=30, B=32, lam=1.0, lr=1e-4, seed=0, m=8, log=None, name="A"):
    """SHOT IM 목적 L = (1/B) Σ H(p_i) − λ H(p̄)로 LayerNorm weight·bias만 갱신합니다 (설계 3.2).
    한 스텝 = step_grads(①·②) 뒤 ③ 한 번 step (Adam, GradScaler, fp16 autocast). eval 모드라 ①과 ②의 forward가 같아
    기울기가 L의 기울기와 같습니다(selftest T3).
    ids_list: 토큰 id 배열 목록, rows: 적응 집합(ids_list의 위치). 반환: 스텝별 기록."""
    torch, np = g["torch"], g["np"]
    lnp = set_ln_only(model, torch)
    model.eval()
    opt = torch.optim.Adam(lnp, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", enabled=model.amp_dtype == torch.float16)
    rows = np.asarray(rows)
    plan = batch_plan(len(rows), B, steps, seed, np)
    hist = []
    try:
        for s, pos in enumerate(plan):
            opt.zero_grad(set_to_none=True)
            H, Hbar = step_grads(g, model, ids_list, rows[pos], lam, m, scaler)
            scale_before = scaler.get_scale() if scaler.is_enabled() else None
            scaler.step(opt)  # ③ (기울기에 inf/NaN이 있으면 건너뛰고 scale을 줄임)
            scaler.update()
            skipped = bool(scaler.is_enabled() and scaler.get_scale() < scale_before)
            rec = dict(step=s, ent=float(H.mean()), ent_bar=Hbar, L=float(H.mean()) - lam * Hbar, skipped=skipped)
            hist.append(rec)
            if log is not None:
                log(f"  [{name}] 스텝 {s + 1}/{steps}: 평균 H(p_i) {rec['ent']:.4f} | H(p̄) {Hbar:.4f} | L {rec['L']:.4f}"
                    + (" | GradScaler 건너뜀" if skipped else ""))
    finally:
        opt.zero_grad(set_to_none=True)
        for p in model.parameters():
            p.requires_grad_(True)
    return hist


# ---------------------------------------------------------------- GPU 실행
def m3_rows(groups_f0, d, np):
    """A_m3_d: fold 0의 프롬프트마다 3행. default_rng([30, d]), 프롬프트는 문자열 정렬 순서, 각 프롬프트의 행(fold 0 안 위치,
    오름차순)에서 rng.choice(3, replace=False). 반환: fold 0 안 위치(정렬)."""
    rng = np.random.default_rng([30, d])
    out = []
    for p in sorted(set(map(str, groups_f0))):
        cand = np.where(groups_f0.astype(str) == p)[0]
        out += list(rng.choice(cand, 3, replace=False))
    return np.sort(np.array(out))


def time_forward(g, model, ids_list, bs=64):
    """설계 4.1-3: 배치 64 순전파(no_grad, 길이 정렬 배치) 행/초. 한 번 미리 돌린 뒤 잼."""
    torch = g["torch"]
    lengths = g["np"].array([len(s) for s in ids_list])
    batches = g["make_batches"](lengths, bs, False)
    model.eval()
    with torch.no_grad():
        ids, mask = g["deb_collate"](ids_list, batches[0], g["_pad_id"], g["device"])
        model(ids, mask)
        torch.cuda.synchronize()
        t = time.time()
        for b in batches:
            ids, mask = g["deb_collate"](ids_list, b, g["_pad_id"], g["device"])
            model(ids, mask)
        torch.cuda.synchronize()
    return len(ids_list) / (time.time() - t), time.time() - t


def train_fold(g, model, dtok, stage1_state, k):
    """deb_cv의 fold 학습 부분과 같은 인자로 deb_train_stage를 부르고, fold 가중치를 저장한 뒤 B0 로짓(메모리의 모델, deb_cv와 같음)."""
    CFG, train, y = g["CFG"], g["train"], g["y"]
    a, b = g["cv_folds"][k]
    W = g["WORK_DIR"]
    path = W / g["DEB_FOLD_FILES"][k]
    model.load_state_dict(stage1_state)
    t = time.time()
    fin = g["deb_train_stage"](model, dtok, g["device"], train.text.values[a].tolist(), y[a], CFG["deb_stage2_epochs"],
                               CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], f"deb-stage2-fold{k}",
                               val=(train.text.values[b].tolist(), y[b]), val_points=CFG["deb_val_points"][1])
    secs = time.time() - t
    if not fin:
        raise SystemExit(f"Stage 2 fold {k}가 시간 예산에 걸려 끝나지 않았습니다.")
    g["save_deb"](model, g["DEB_FOLD_FILES"][k])
    b0 = g["deb_predict"](model, dtok, g["device"], train.text.values[b])
    say(f"fold {k}: Stage 2 {secs / 60:.1f}분 | B0 단독 BA {g['balanced_accuracy_score'](y[b], b0.argmax(1)):.4f} | 저장 {path} "
        f"({path.stat().st_size / 2**30:.2f}GiB, md5 {md5(path)})")
    return b0, secs, path


def run_variant(g, model, dtok, fold_path, ids_val, name, ov, f0_groups, m):
    np = g["np"]
    cfg = dict(MAIN, **ov)
    g["load_deb"](model, fold_path)  # 변형마다 fold 가중치 파일에서 다시 시작
    if cfg["subset"] is None:
        rows = np.arange(len(ids_val))
    else:
        rows = m3_rows(f0_groups, cfg["subset"], np)
    say(f"[{name}] 적응 시작: 적응 집합 {len(rows)}행, S {cfg['steps']}, B {cfg['B']}, λ {cfg['lam']}, lr {cfg['lr']:g}, seed {cfg['seed']}, m {m}")
    g["torch"].cuda.synchronize()
    t = time.time()
    hist = adapt(g, model, ids_val, rows, steps=cfg["steps"], B=cfg["B"], lam=cfg["lam"], lr=cfg["lr"], seed=cfg["seed"], m=m,
                 log=say, name=name)
    g["torch"].cuda.synchronize()
    a_secs = time.time() - t
    t = time.time()
    logits = g["deb_predict"](model, dtok, g["device"], None, ids_list=ids_val)
    p_secs = time.time() - t
    sk = sum(h["skipped"] for h in hist)
    say(f"[{name}] 적응 {a_secs:.1f}초 | 예측(deb_predict, 배치 {g['CFG']['deb_batch_size'] * 4}) {len(ids_val)}행 {p_secs:.1f}초 "
        f"({len(ids_val) / p_secs:.1f}행/초) | GradScaler 건너뜀 {sk} | NaN/inf 행 {int((~np.isfinite(logits)).any(1).sum())}")
    info = dict(cfg=cfg, m=m, n_adapt=int(len(rows)), adapt_secs=a_secs, predict_secs=p_secs, predict_rows_per_s=len(ids_val) / p_secs,
                skipped=int(sk), steps=hist)
    return logits, info, (rows if cfg["subset"] is not None else None)


def main_p0():
    import numpy as np
    import torch
    set_env_defaults()
    g = run_cells()
    g["np"], g["torch"] = np, torch
    CFG, device, train, y = g["CFG"], g["device"], g["train"], g["y"]
    assert device.type == "cuda", "GPU가 필요합니다"
    W = g["WORK_DIR"]
    budget_h = float(os.environ.get("H30_BUDGET_H", "2.5"))
    m = int(os.environ.get("H30_M", "8"))
    say("GPU:", torch.cuda.get_device_name(0), "| cc", torch.cuda.get_device_capability(0), "| torch", torch.__version__, "| transformers",
        __import__("transformers").__version__, "| deb_amp", CFG["deb_amp"], "(치환: float16 고정) | grad ckpt", CFG["deb_grad_ckpt"],
        "| stage2 budget", CFG["deb_stage2_budget_h"], f"| 적응 마이크로 배치 m {m} | 멈춤 {budget_h}시간")
    # 입력 확인
    s1 = Path(os.environ.get("H30_STAGE1", ROOT / "out/v11/H4/ntl_deb_v11h4_stage1.pt"))
    s1_md5 = md5(s1)
    say(f"시작 가중치 {s1} md5 {s1_md5} (기대 {STAGE1_MD5}) -> {'같음' if s1_md5 == STAGE1_MD5 else '다름'}")
    assert s1_md5 == STAGE1_MD5
    v11p = ROOT / "out/v11/H4/ntl_deb_v11h4_oof.npz"
    assert md5(v11p) == V11_OOF_MD5
    zv = np.load(v11p)
    assert (zv["ids"] == train.id.astype(str).values).all() and (zv["y"] == y).all()
    k = 0
    a_idx, b_idx = g["cv_folds"][k]
    fref = np.load(os.environ["NTL_FOLD_REF"], allow_pickle=True)["fold"]
    assert (zv["fold"] == fref).all() and (np.where(fref == 0)[0] == b_idx).all(), "V11 OOF fold ≠ oof_v4 fold"
    say(f"fold 0 = oof_v4 fold 0 = V11 OOF fold 0: {len(b_idx)}행 (학습 {len(a_idx)}행) | V11 fold 0 단독 BA "
        f"{g['balanced_accuracy_score'](y[b_idx], zv['oof'][b_idx].argmax(1)):.4f}")

    deb_dir = g["find_deberta"]()
    model, dtok = g["build_deberta"](deb_dir, device)
    g["_pad_id"] = dtok.pad_token_id
    g["load_deb"](model, s1)
    stage1_state = g["deb_state"](model, half=False)
    torch.cuda.reset_peak_memory_stats()

    out_npz = W / "h30_fold0_logits.npz"
    out_json = W / "h30_adapt_fold0.json"
    info = dict(stage1=str(s1), stage1_md5=s1_md5, n_ln_params=None, gpu=torch.cuda.get_device_name(0), m=m, variants={},
                cfg_override=CFG_OVERRIDE, torch=torch.__version__, transformers=__import__("transformers").__version__)
    arrs = dict(ids=train.id.astype(str).values[b_idx].astype("U"), y=y[b_idx], rows=b_idx)

    def save():
        np.savez(str(out_npz) + ".tmp.npz", **arrs)
        os.replace(str(out_npz) + ".tmp.npz", out_npz)
        out_json.write_text(json.dumps(info, ensure_ascii=False, indent=1))

    # 1. Stage 2 fold 0 -> B0
    b0, s2_secs, fold_path = train_fold(g, model, dtok, stage1_state, k)
    del stage1_state
    arrs["B0"] = b0
    info.update(stage2_secs=s2_secs, fold_path=str(fold_path), fold_md5=md5(fold_path),
                gpu_peak_stage2_gib=torch.cuda.max_memory_allocated() / 2**30)
    say(f"Stage 2 GPU 메모리 최대 {info['gpu_peak_stage2_gib']:.2f}GiB")
    save()
    # 같은 체크포인트 파일에서 다시 읽은 적응 없는 로짓 (fp16 저장 반올림 확인용, 판정에 쓰지 않음)
    ids_val = g["deb_tokenize"](dtok, train.text.values[b_idx])
    g["load_deb"](model, fold_path)
    arrs["B0_f16"] = g["deb_predict"](model, dtok, device, None, ids_list=ids_val)
    dif = np.abs(arrs["B0_f16"] - b0)
    info["B0_vs_B0_f16"] = dict(max_abs=float(dif.max()), argmax_diff=int((arrs["B0_f16"].argmax(1) != b0.argmax(1)).sum()))
    say(f"B0(메모리 모델) vs B0_f16(저장 파일에서 다시 읽음): 로짓 최대 절대 차이 {dif.max():.5f}, argmax 다른 행 {info['B0_vs_B0_f16']['argmax_diff']}")
    n_ln = sum(p.numel() for p in ln_params(model, torch))
    n_ln_mod = sum(isinstance(mm, torch.nn.LayerNorm) for mm in model.backbone.modules())
    info["n_ln_params"], info["n_ln_modules"] = int(n_ln), int(n_ln_mod)
    say(f"적응 파라미터: backbone LayerNorm 모듈 {n_ln_mod}개, weight·bias {n_ln:,}개 (전체 {sum(p.numel() for p in model.parameters()):,}개)")
    # 시간 재기 (설계 4.1-3)
    t = time.time()
    g["deb_tokenize"](dtok, train.text.values[b_idx])
    tok_s = time.time() - t
    rps, fsecs = time_forward(g, model, ids_val, 64)
    info.update(tokenize_secs_540=tok_s, fwd64_rows_per_s=rps, fwd64_secs=fsecs)
    say(f"시간: 540행 토크나이즈 {tok_s:.2f}초 | 배치 64 순전파 {rps:.1f}행/초 ({fsecs:.1f}초)")
    save()

    # 2. 적응 A + 변형 9개
    f0_groups = g["groups"][b_idx]
    torch.cuda.reset_peak_memory_stats()
    for name, ov in VARIANTS:
        if time.time() - T_START > budget_h * 3600:
            say(f"멈춤: 시작 + {budget_h}시간이 넘어 {name}부터 하지 않습니다.")
            info["stopped_before"] = name
            break
        logits, vi, rows = run_variant(g, model, dtok, fold_path, ids_val, name, ov, f0_groups, m)
        arrs[name] = logits
        if rows is not None:
            arrs[f"m3_rows_d{ov['subset']}"] = b_idx[rows]  # train.csv 행 번호
        vi["gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        info["variants"][name] = vi
        say(f"[{name}] 단독 BA {g['balanced_accuracy_score'](y[b_idx], logits.argmax(1)):.4f} (B0 {g['balanced_accuracy_score'](y[b_idx], b0.argmax(1)):.4f}) "
            f"| GPU 최대 {vi['gpu_peak_gib']:.2f}GiB")
        save()
    info["total_minutes"] = (time.time() - T_START) / 60
    save()
    say(f"저장: {out_npz} (md5 {md5(out_npz)}), {out_json}")
    say(f"== H30 P0 GPU DONE == {(time.time() - T_START) / 60:.1f}분")


def main_main():
    """설계 5장: fold 1~4 Stage 2 -> B0, A, A_s1. fold 0은 P0 로짓. P0 참 + 승인 뒤에만 돌립니다."""
    import numpy as np
    import torch
    set_env_defaults()
    g = run_cells()
    g["np"], g["torch"] = np, torch
    CFG, device, train, y = g["CFG"], g["device"], g["train"], g["y"]
    assert device.type == "cuda"
    W = g["WORK_DIR"]
    m = int(os.environ.get("H30_M", "8"))
    s1 = Path(os.environ.get("H30_STAGE1", ROOT / "out/v11/H4/ntl_deb_v11h4_stage1.pt"))
    assert md5(s1) == STAGE1_MD5
    p0 = np.load(W / "h30_fold0_logits.npz")
    N, K = len(y), g["K"]
    fold_of = np.zeros(N, dtype=int)
    for k, (_, b) in enumerate(g["cv_folds"]):
        fold_of[b] = k
    part = W / "h30_main_partial.npz"
    arms = ("B0", "A", "A_s1")
    if part.exists():
        z = np.load(part)
        oof = {a: z[a].astype(np.float32) for a in arms}
        done = [int(v) for v in z["done"]]
        say("이어 하기: 끝난 fold", done)
    else:
        oof = {a: np.zeros((N, K), dtype=np.float32) for a in arms}
        done = []
    b0_rows = g["cv_folds"][0][1]
    assert (p0["rows"] == b0_rows).all()
    for a in arms:
        oof[a][b0_rows] = p0[a]
    if 0 not in done:
        done.append(0)
    model, dtok = g["build_deberta"](g["find_deberta"](), device)
    g["_pad_id"] = dtok.pad_token_id
    g["load_deb"](model, s1)
    stage1_state = g["deb_state"](model, half=False)
    info = json.loads((W / "h30_main.json").read_text()) if (W / "h30_main.json").exists() else dict(folds={})
    for k in range(1, CFG["n_folds"]):
        if k in done:
            continue
        b0, s2_secs, fold_path = train_fold(g, model, dtok, stage1_state, k)
        b = g["cv_folds"][k][1]
        oof["B0"][b] = b0
        ids_val = g["deb_tokenize"](dtok, train.text.values[b])
        fi = dict(stage2_secs=s2_secs, fold_md5=md5(fold_path), variants={})
        for name, ov in VARIANTS[:2]:  # A, A_s1
            logits, vi, _ = run_variant(g, model, dtok, fold_path, ids_val, name, ov, g["groups"][b], m)
            oof[name][b] = logits
            fi["variants"][name] = vi
        info["folds"][str(k)] = fi
        done.append(k)
        np.savez(str(part) + ".tmp.npz", done=np.array(sorted(done)), **oof)
        os.replace(str(part) + ".tmp.npz", part)
        (W / "h30_main.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
        model.load_state_dict(stage1_state)
    ids = train.id.astype(str).values.astype("U")
    for a, fn in (("B0", "ntl_deb_v14h30b0_oof.npz"), ("A", "ntl_deb_v14h30a_oof.npz"), ("A_s1", "ntl_deb_v14h30as1_oof.npz")):
        np.savez(W / fn, oof=oof[a], ids=ids, y=y, fold=fold_of)
        say(f"{a}: OOF 단독 BA {g['balanced_accuracy_score'](y, oof[a].argmax(1)):.4f} | 저장 {W / fn} (md5 {md5(W / fn)})")
    say(f"== H30 MAIN GPU DONE == {(time.time() - T_START) / 60:.1f}분")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    assert mode in ("p0", "main"), mode
    try:
        main_p0() if mode == "p0" else main_main()
    except BaseException:
        traceback.print_exc()
        print("== H30 FAIL ==", flush=True)
        sys.exit(1)
