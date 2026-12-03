"""실험 14-H37 GPU 스크립트: name_that_llm_v11_H4.ipynb의 셀을 exec해서 DeBERTa Stage 2를 군마다 다시 학습하고 검증 fold를 예측합니다.

설계: analysis_v14/H37_xp_supcon/design.md 2장(군), 3장(학습 설정·PK 샘플러·SupCon), 4장(실행·산출물), 6장(본 단계).
틀: analysis_v14/H32_sent_aug/h32_gpu.py (load_cells, run_cells, FOLD_CELL: oof_v4 fold 강제, 풀 읽기 끔, matplotlib 끔, 시드 규칙).
PK 샘플러 pk_batches와 표현 진단 diag는 analysis_v14/H37_xp_supcon/s2_ref.py의 코드를 그대로 옮겼습니다.

군 (설계 2장, 앞이 우선): C0 (PK 16 × 누적 1, CE) · H37 (PK, CE + 0.3 · SupCon) · R (노트북 deb_train_stage 그대로 = V11 설정 재학습).
  시드 42 -> seed_offset 0 (배치 seed 42, 43), 1042 -> seed_offset 1000 (1042, 1043). 학습 직전 torch.manual_seed · torch.cuda.manual_seed_all ·
  np.random.seed(시드). 투영 머리는 C0·H37 모두 학습 시드를 정하기 전에 torch.manual_seed(37)로 만듭니다(C0는 학습·순전파에 쓰지 않음).
  모든 군은 같은 Stage 1b 가중치(분류 머리 포함)에서 시작.
C0·H37 학습 = h37_train_stage (노트북 deb_train_stage의 복사본, 바뀐 줄에 "# h37" 표시; 원본과의 줄 단위 diff를 로그 끝에 출력).
설정 덮어쓰기 (CFG, 설계 3.1 허용 차이): deb_grad_ckpt=True, deb_stage2_budget_h=1.0, deb_file_tag="v14h37".

사용: python h37_gpu.py <p0|main> [군:시드 ...] [--folds 1,2]
      python h37_gpu.py cells <out.json>          # 저장소 노트북의 셀 5개를 JSON으로 (VM에 올릴 것)
      python h37_gpu.py assemble <p0 dir> <main dir> <out dir>   # 본 단계 OOF 조립 (fold 0 = P0 로짓)
  p0   : 기본 fold 0, 군 C0:42 H37:42 C0:1042 H37:1042 R:42. 군이 끝날 때마다 h37_fold0.npz·h37_train.json을 다시 만듦.
  main : (P0 참 + S1 승인 뒤에만) 기본 fold 1~4, 군 C0:42 H37:42 C0:1042 H37:1042 (군 순서대로, 군 안에서 fold 순서).
환경 변수: NTL_INPUT, NTL_WORK(산출 폴더), NTL_DEB_MODEL, NTL_FOLD_REF, H37_STAGE1, H37_CELLS(셀 JSON; 없으면 저장소 노트북),
  NTL_STOP_AT(유닉스 시각; 넘으면 끝난 군까지만 저장하고 멈춤), H37_V11_OOF(있으면 ids·y·fold 대조),
  H37_SMOKE_STEPS(smoke: epoch마다 배치를 앞에서 이만큼의 절반만, R은 행을 줄임; 검증 중간 점은 64행), H37_LAM(smoke에서만: H37의 λ를 바꿈).
끝 표시: "== H37 TRAIN DONE ==", 실패 "== H37 FAIL ==" (Traceback 포함). OOM이면 "== H37 FAIL == OOM"(S3가 S2에 알림).
"""
import ast
import builtins
import difflib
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
T_START = time.time()
STAGE1_MD5 = "7e8c71a25a23d3d0ec04957bab563d6c"
R5_REF = dict(d1=0.6483, d2=0.2582, nn=0.5074)  # 설계 1.2절 (s2_ref.log 원 특징)
LAM, TAU, PROJ_DIM, PROJ_SEED = 0.3, 0.1, 128, 37  # 설계 3.3절
FILE_TAG = "v14h37"

CELL_KEYS = [("setup", "import gc, glob, json"), ("data", "COMP = locate_competition_dir()"), ("folds", "cv_folds = list("),
             ("lora_defs", "import torch\nfrom torch import nn"), ("deb_defs", "# v11-H4: 파일 이름을 deb_file_tag로")]

FOLD_CELL = '''cv_folds = list(StratifiedGroupKFold(CFG["n_folds"], shuffle=True, random_state=CFG["seed"]).split(train, y, groups))
# h37_gpu.py (h32_gpu.py와 같음): fold는 Kaggle 커널의 분할(oof_v4.npz의 fold)을 그대로 씁니다 (quick_cv는 하지 않음).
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
POOL_NEW = 'pool_path = None  # h37_gpu.py: 풀은 Stage 1에만 씀 (Stage 1b 가중치에서 시작)'
PLT_OLD = "import matplotlib.pyplot as plt\n"
PLT_NEW = "plt = None  # h37_gpu.py: 그림을 그리지 않음\n"
CFG_OVERRIDE = dict(deb_grad_ckpt=True, deb_stage2_budget_h=1.0, deb_file_tag=FILE_TAG)

ARMS = ("C0", "H37", "R")
SEEDS = {42: 0, 1042: 1000}  # 시드 -> seed_offset
P0_ARMS = ["C0:42", "H37:42", "C0:1042", "H37:1042", "R:42"]
MAIN_ARMS = ["C0:42", "H37:42", "C0:1042", "H37:1042"]

# ---------------------------------------------------------------- s2_ref.py에서 그대로 옮긴 코드 (pk_batches, diag)
S2_CODE = '''
def diag(F, prompt, label):
    u = F.astype(np.float64)
    u = u / np.clip(np.linalg.norm(u, axis=1, keepdims=True), 1e-12, None)
    c = u @ u.T
    sp, sl = prompt[:, None] == prompt[None, :], label[:, None] == label[None, :]
    d2, d1 = float(c[sp & ~sl].mean()), float(c[sl & ~sp].mean())
    cc = c.copy()
    cc[sp] = -np.inf  # 같은 프롬프트(자기 자신 포함) 제외
    nn = float((label[cc.argmax(1)] == label).mean())
    return d1, d2, d2 - d1, nn


def pk_batches(rows, label, prompt, seed, P=4, K=4):
    """설계 3.2절 샘플러 (S3가 그대로 옮김)."""
    rng = np.random.default_rng([37, seed])
    chunks = []
    for k in range(18):
        r = rng.permutation(rows[label[rows] == k])
        chunks += [r[i:i + K] for i in range(0, len(r), K)]
    pool = [chunks[i] for i in rng.permutation(len(chunks))]
    batches = []
    while pool:
        b = [pool.pop(0)]
        labs, prs = {int(label[b[0][0]])}, set(prompt[b[0]].tolist())
        j = 0
        while len(b) < P and j < len(pool):
            c = pool[j]
            if int(label[c[0]]) not in labs and not (set(prompt[c].tolist()) & prs):
                b.append(pool.pop(j))
                labs.add(int(label[c[0]]))
                prs |= set(prompt[c].tolist())
            else:
                j += 1
        batches.append(np.concatenate(b))
    return batches
'''

# ---------------------------------------------------------------- H37 함수 (노트북 전역에서 exec)
H37_HELPERS = '''
H37_TAU = 0.1  # 설계 3.3절
H37_STEPS = []  # h37_train_stage가 마이크로 배치(= 스텝)마다 쌓는 기록: CE·L_sup·앵커 수·같은 프롬프트 쌍 수·배치 라벨 수


def h37_pool(model, input_ids, attention_mask):
    """DebertaClassifier.forward에서 분류 머리 앞까지(풀링 z, dropout 전). forward와 같은 연산이라 head(drop(z)) = forward."""
    with torch.autocast("cuda", dtype=model.amp_dtype, enabled=model.amp_dtype is not None):
        h = model.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    h = h.float()
    if model.pooling == "cls":
        z = h[:, 0]
    else:
        m = attention_mask.unsqueeze(-1).float()
        z = (h * m).sum(1) / m.sum(1).clamp(min=1)
    return z


def h37_make_proj(hidden, dim=128):
    """투영 머리 g: Linear(H, H) -> ReLU -> Linear(H, 128), fp32 (설계 3.3절). 난수 소비는 부르는 쪽이 torch.manual_seed(37)로 정함."""
    return nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, dim))


def h37_batch_stats(yb, pb):
    """배치의 같은 프롬프트 쌍 수(순서쌍, 자기 자신 제외; s2_ref.py와 같은 셈)와 라벨 수."""
    yb, pb = torch.as_tensor(yb).cpu(), torch.as_tensor(pb).cpu()
    same = int((pb[:, None] == pb[None, :]).sum()) - len(pb)
    return dict(anchors=None, same_prompt_pairs=same, n_labels=int(len(torch.unique(yb))), n=int(len(yb)))


def h37_supcon(u, yb, pb, tau):
    """SupCon (설계 3.3절). u: L2 정규화한 투영 [n × d]. 양성 P(i) = 같은 라벨·다른 프롬프트, 분모 A(i) = 다른 프롬프트(자기 자신 포함 같은
    프롬프트는 분자·분모 모두에서 뺌). L_i = −(1/|P(i)|) Σ_p log(exp(s_ip) / Σ_a exp(s_ia)), s = u·u/τ. 반환: P(i)가 빈 i를 뺀 평균
    (앵커가 없으면 0), 기록용 통계."""
    sim = (u @ u.T) / tau
    samep = pb[:, None] == pb[None, :]  # 자기 자신 포함
    pos = (yb[:, None] == yb[None, :]) & ~samep
    den = ~samep
    has = den.any(1)
    sim_d = torch.where(has[:, None], sim.masked_fill(~den, float("-inf")), torch.zeros_like(sim))  # 분모가 빈 행은 계산만 (앵커가 아님)
    logp = sim - torch.logsumexp(sim_d, dim=1, keepdim=True)
    npos = pos.sum(1)
    anc = npos > 0
    li = -torch.where(pos, logp, torch.zeros_like(logp)).sum(1) / npos.clamp(min=1)
    n_anc = int(anc.sum())
    loss = li[anc].mean() if n_anc else sim.sum() * 0.0
    st = dict(anchors=n_anc, same_prompt_pairs=int(samep.sum()) - len(yb), n_labels=int(len(torch.unique(yb))), n=int(len(yb)))
    return loss, st


def h37_track(name, step, ce, l_sup, st):
    """스텝 기록 (CE·L_sup 값과 이동 평균, 앵커 수, 같은 프롬프트 쌍 수, 배치 라벨 수)."""
    prev = H37_STEPS[-1] if H37_STEPS and H37_STEPS[-1]["stage"] == name else None
    ce_v = float(ce.item())
    sup_v = None if l_sup is None else float(l_sup.item())
    ce_ma = ce_v if prev is None else 0.98 * prev["ce_ma"] + 0.02 * ce_v
    sup_ma = None if sup_v is None else (sup_v if prev is None or prev["sup_ma"] is None else 0.98 * prev["sup_ma"] + 0.02 * sup_v)
    H37_STEPS.append(dict(stage=name, step=step, ce=ce_v, l_sup=sup_v, ce_ma=ce_ma, sup_ma=sup_ma, **st))


def h37_step_text(name):
    r = [s for s in H37_STEPS if s["stage"] == name]
    if not r:
        return ""
    e = r[-1]
    return (f" | h37: CE 이동 평균 {e['ce_ma']:.3f}" + ("" if e["sup_ma"] is None else f", L_sup 이동 평균 {e['sup_ma']:.3f}")
            + f", 앵커 {e['anchors']}, 같은 프롬프트 쌍 합 {sum(s['same_prompt_pairs'] for s in r)}, 배치 라벨 수 {e['n_labels']}")


@torch.no_grad()
def h37_predict(model, tok, device, texts, with_u=False, ids_list=None):
    """deb_predict와 같은 배치·순서로 로짓과 풀링 z(dropout 전), with_u면 투영 u(L2 정규화 전 g(z))도 냅니다."""
    model.eval()
    ids_list = deb_tokenize(tok, texts) if ids_list is None else ids_list
    lengths = np.array([len(s) for s in ids_list])
    out = np.zeros((len(ids_list), K), dtype=np.float32)
    zs = np.zeros((len(ids_list), model.head.in_features), dtype=np.float32)
    us = np.zeros((len(ids_list), model.proj[-1].out_features), dtype=np.float32) if with_u else None
    for batch in make_batches(lengths, CFG["deb_batch_size"] * 4, False):
        ids, mask = deb_collate(ids_list, batch, tok.pad_token_id, device)
        z = h37_pool(model, ids, mask)
        out[batch] = model.head(model.drop(z)).float().cpu().numpy()
        zs[batch] = z.float().cpu().numpy()
        if with_u:
            us[batch] = model.proj(z).float().cpu().numpy()
    bad = ~np.isfinite(out).all(1)
    if bad.any():
        print(f"경고: DeBERTa 비정상 로짓 {bad.sum()}개는 0으로 대체합니다.")
        out[bad] = 0
    return out, zs, us
'''

# ---------------------------------------------------------------- h37_train_stage = 노트북 deb_train_stage 복사본 (바뀐 줄 "# h37")
H37_TRAIN_SRC = '''def h37_train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None, val=None,
                    val_points=10, warmup_frac=None, seed_offset=0, epoch_batches=None, prompts=None, sup_lam=None):  # h37
    """한 단계를 학습합니다. 끝까지 학습하면 True, 시간 예산이나 NTL_STOP_AT에 걸려 멈추면 False를 돌려줍니다.
    v10: weights = 행마다 손실 가중치(None이면 모두 1). ckpt_path를 주면 CFG["deb_stage1_ckpt_min"]분마다(그리고 멈출 때) 저장하고,
    파일이 있으면 이어 합니다. val = (지문, 라벨)이면 val_points번 검증 손실을 재서 WORK_DIR/DEB_CURVE_FILE에 씁니다.
    v11-H4: warmup_frac(None이면 CFG["deb_warmup"]), 배치 순서 seed = CFG["seed"] + seed_offset + epoch.
    v14-H37: epoch_batches = epoch마다 미리 만든 PK 배치(texts 위치), prompts = 행마다 프롬프트, sup_lam = SupCon λ(None이면 C0: 투영 머리를 안 씀)."""
    head_params = list(model.head.parameters()) + (list(model.proj.parameters()) if sup_lam is not None else [])  # h37: 투영 머리는 헤드 그룹 (H37만)
    head_ids = {id(p) for p in head_params}
    proj_ids = {id(p) for p in model.proj.parameters()} if hasattr(model, "proj") else set()  # h37: C0는 투영 머리를 옵티마이저에 넣지 않음
    body_params = [p for p in model.parameters() if id(p) not in head_ids and id(p) not in proj_ids]  # h37
    optim = torch.optim.AdamW([{"params": body_params, "lr": lr},
                               {"params": head_params, "lr": lr * CFG["deb_head_lr_mult"]}], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=model.amp_dtype == torch.float16)
    ids_list = deb_tokenize(tok, texts)
    lengths = np.array([len(s) for s in ids_list])
    bs, accum = 16, 1  # h37: PK 배치 16 × 누적 1 (설계 3.2절)
    assert epoch_batches is not None and len(epoch_batches) == epochs  # h37
    n_steps = sum(len(eb) for eb in epoch_batches)  # h37: 가중치 갱신 횟수 = 두 epoch 배치 수 합
    warmup = max(1, int(n_steps * (CFG["deb_warmup"] if warmup_frac is None else warmup_frac)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / n_steps))))
    labels = torch.tensor(np.asarray(labels), dtype=torch.long)
    prompts_t = torch.as_tensor(np.unique(np.asarray(prompts).astype(str), return_inverse=True)[1].reshape(-1).astype(np.int64))  # h37
    assert len(prompts_t) == len(labels)  # h37
    if weights is not None:
        weights = torch.tensor(np.asarray(weights, dtype=np.float32))
        assert len(weights) == len(labels)
    val_ids, val_y = (deb_tokenize(tok, val[0]), np.asarray(val[1])) if val is not None else (None, None)
    val_every = max(1, n_steps // max(1, val_points))
    print(f"[{name}] 행 {len(texts):,}개 | 스텝 {n_steps} (epoch {epochs}, 실효 배치 {bs * accum}) | warmup {warmup} | "
          f"최대 lr 본체 {lr:g} / 헤드 {lr * CFG['deb_head_lr_mult']:g} | 배치 seed {CFG['seed'] + seed_offset}(+epoch)"
          f" | h37: PK 배치 epoch별 {[len(eb) for eb in epoch_batches]}, SupCon λ {sup_lam}, τ {H37_TAU}", flush=True)  # h37
    curve = WORK_DIR / DEB_CURVE_FILE
    start, step, skipped, overflow, running = time.time(), 0, 0, 0, 0.0
    resume_epoch, resume_bi = 0, 0
    use_ckpt = ckpt_path is not None and CFG["deb_stage1_ckpt_min"] > 0
    stop_at = float(os.environ.get("NTL_STOP_AT", "inf"))

    def save_ckpt(epoch, bi):
        opt_sd = optim.state_dict()
        opt_sd["state"] = {k: {n: (v.to(torch.bfloat16) if n != "step" and v.is_floating_point() else v).cpu()
                               for n, v in st.items()} for k, st in opt_sd["state"].items()}
        torch.save({"state": deb_state(model), "optim": opt_sd, "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "bi": bi, "step": step, "skipped": skipped, "overflow": overflow, "running": float(running),
                    "n_rows": len(texts), "n_steps": n_steps, "warmup": warmup, "seed_offset": seed_offset, "lr": lr},
                   str(ckpt_path) + ".tmp")
        os.replace(str(ckpt_path) + ".tmp", ckpt_path)
        del opt_sd
        gc.collect()

    def log_curve(val_loss=None, val_ba=None):
        new = not curve.exists()
        with open(curve, "a") as f:
            if new:
                f.write("stage,step,n_steps,train_loss,val_loss,val_ba,minutes,skipped,overflow\\n")
            f.write(f"{name},{step},{n_steps},{running:.5f},{'' if val_loss is None else f'{val_loss:.5f}'},"
                    f"{'' if val_ba is None else f'{val_ba:.5f}'},{(time.time() - start) / 60:.2f},{skipped},{overflow}\\n")

    def do_val():
        if val is None:
            log_curve()
            return
        vl, vb = deb_val_loss(model, tok, device, val_ids, val_y)
        model.train()
        log_curve(vl, vb)
        print(f"[{name}] val {step}/{n_steps}: loss {vl:.4f}, BA {vb:.4f} (train loss {running:.3f}) | {(time.time() - start) / 60:.1f}분", flush=True)

    if use_ckpt and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ck["n_rows"] == len(texts) and ck["n_steps"] == n_steps, (
            f"{ckpt_path}는 행 {ck['n_rows']:,}개 / {ck['n_steps']}스텝 학습의 체크포인트인데 지금은 {len(texts):,}개 / {n_steps}스텝입니다.")
        assert (ck.get("warmup", warmup), ck.get("seed_offset", seed_offset), ck.get("lr", lr)) == (warmup, seed_offset, lr), (
            f"{ckpt_path}의 warmup/seed_offset/lr {ck.get('warmup')}/{ck.get('seed_offset')}/{ck.get('lr')}가 지금 설정 {warmup}/{seed_offset}/{lr}과 다릅니다.")
        model.load_state_dict(ck["state"])
        optim.load_state_dict(ck["optim"])  # 모멘트는 파라미터 dtype(fp32)으로 되돌아감
        sched.load_state_dict(ck["sched"])
        if ck["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler"])
        resume_epoch, resume_bi = ck["epoch"], ck["bi"]
        step, skipped, overflow, running = ck["step"], ck["skipped"], ck.get("overflow", 0), ck["running"]
        del ck
        gc.collect()
        print(f"[{name}] 체크포인트에서 이어 하기: {step}/{n_steps} 스텝 (epoch {resume_epoch}, 마이크로 배치 {resume_bi}부터), "
              f"loss {running:.3f}", flush=True)
    model.train()
    if step == 0:
        do_val()  # 시작점 (Stage 2는 Stage 1 모델의 검증 손실)
    last_ck = time.time()
    log_every = max(1, n_steps // (50 if use_ckpt else 10))
    optim.zero_grad(set_to_none=True)
    for epoch in range(resume_epoch, epochs):
        batches = epoch_batches[epoch]  # h37: PK 샘플러 배치 (학습 전에 만든 것, 배치 seed = CFG["seed"] + seed_offset + epoch)
        for bi, batch in enumerate(batches):
            if epoch == resume_epoch and bi < resume_bi:
                continue
            if bi % accum == 0 and (time.time() - start > budget_h * 3600 or time.time() > stop_at):
                # 누적 경계에서만 멈춥니다(gradient가 비어 있을 때). 체크포인트는 마이크로 배치 bi부터 이어 하도록 저장합니다.
                why = "시간 예산" if time.time() - start > budget_h * 3600 else "NTL_STOP_AT"
                if use_ckpt:
                    save_ckpt(epoch, bi)
                    print(f"[{name}] {why} 도달: {step}/{n_steps} 스텝에서 체크포인트를 저장하고 멈춤 | {(time.time() - start) / 60:.1f}분", flush=True)
                else:
                    print(f"[{name}] {why} 도달, {step}/{n_steps} 스텝에서 중단")
                model.eval()
                return False
            ids, mask = deb_collate(ids_list, batch, tok.pad_token_id, device)
            z = h37_pool(model, ids, mask)  # h37: 풀링 z (분류 머리 dropout 전)
            logits = model.head(model.drop(z))  # h37: 분류 머리는 forward와 같음
            if weights is None:
                loss = F.cross_entropy(logits, labels[batch].to(device), label_smoothing=0.05)  # h37: model(ids, mask) -> logits
            else:  # 가중치 평균이 1이므로 배치 크기로만 나눕니다(LoRA v9와 같음).
                per_row = F.cross_entropy(logits, labels[batch].to(device), label_smoothing=0.05, reduction="none")  # h37: logits
                loss = (per_row * weights[batch].to(device)).mean()
            ce = loss  # h37
            if sup_lam is not None:  # h37: L = CE + λ · SupCon(투영 머리 위, fp32)
                l_sup, st = h37_supcon(F.normalize(model.proj(z), dim=1), labels[batch].to(device), prompts_t[batch].to(device), H37_TAU)  # h37
                loss = loss + sup_lam * l_sup  # h37
            else:  # h37
                l_sup, st = None, h37_batch_stats(labels[batch], prompts_t[batch])  # h37
            if torch.isfinite(loss):
                scaler.scale(loss / accum).backward()
                running = 0.98 * running + 0.02 * loss.item() if running else loss.item()
                h37_track(name, step, ce, l_sup, st)  # h37
            else:
                skipped += 1
            if (bi + 1) % accum and bi + 1 < len(batches):
                continue
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = scaler.get_scale() if scaler.is_enabled() else None
            scaler.step(optim)  # gradient에 inf/NaN이 있으면 갱신을 건너뛰고 scale을 줄임
            scaler.update()
            if scaler.is_enabled() and scaler.get_scale() < scale_before:
                overflow += 1
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분 | 건너뜀 {skipped}, "
                      f"fp16 overflow {overflow}" + (f", scale {scaler.get_scale():.0f}" if scaler.is_enabled() else "") + h37_step_text(name), flush=True)  # h37
            if step % val_every == 0 or step == n_steps:
                do_val()
            if use_ckpt and time.time() - last_ck > CFG["deb_stage1_ckpt_min"] * 60 and bi + 1 < len(batches):
                save_ckpt(epoch, bi + 1)  # 가중치 갱신 직후라 누적 중간이 아님. 다음 실행은 마이크로 배치 bi + 1부터
                last_ck = time.time()
                print(f"[{name}] 체크포인트 저장: {step}/{n_steps} 스텝 | {(time.time() - start) / 60:.1f}분", flush=True)
    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, fp16 overflow로 건너뛴 갱신 {overflow}회, "
          f"{(time.time() - start) / 60:.1f}분", flush=True)
    model.eval()
    return True
'''


def say(*a):
    print(f"[{(time.time() - T_START) / 60:6.1f}분]", *a, flush=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def set_env_defaults():
    d = dict(NTL_INPUT=str(ROOT / "data"), NTL_WORK=str(ROOT / "out/v14/H37/work"), NTL_FOLD_REF=str(ROOT / "analysis_v4/oof_v4.npz"),
             H37_STAGE1=str(ROOT / "out/v11/H4/ntl_deb_v11h4_stage1.pt"))
    if (ROOT / "out/v11/H4/kaggle_ds/ntl_deb_base").exists():
        d["NTL_DEB_MODEL"] = str(ROOT / "out/v11/H4/kaggle_ds/ntl_deb_base")
    if (ROOT / "out/v11/H4/ntl_deb_v11h4_oof.npz").exists():
        d["H37_V11_OOF"] = str(ROOT / "out/v11/H4/ntl_deb_v11h4_oof.npz")
    for k, v in d.items():
        os.environ.setdefault(k, v)
    Path(os.environ["NTL_WORK"]).mkdir(parents=True, exist_ok=True)


def load_cells():
    if os.environ.get("H37_CELLS"):
        cells = json.loads(Path(os.environ["H37_CELLS"]).read_text(encoding="utf-8"))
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


def original_train_src(cells):
    """노트북 DeBERTa 셀의 deb_train_stage 원문 (diff용)."""
    src = cells["deb_defs"]
    for n in ast.parse(src).body:
        if isinstance(n, ast.FunctionDef) and n.name == "deb_train_stage":
            return ast.get_source_segment(src, n)
    raise AssertionError("deb_train_stage 없음")


def train_diff(cells):
    a = original_train_src(cells).splitlines()
    b = H37_TRAIN_SRC.rstrip("\n").splitlines()
    return list(difflib.unified_diff(a, b, "노트북 deb_train_stage", "h37_train_stage", n=0, lineterm=""))


def run_cells(cfg_override=None, verbose=True):
    """노트북 셀을 차례로 exec (h32_gpu.py와 같음) 뒤 s2_ref 코드·H37 함수·h37_train_stage를 같은 전역에서 exec."""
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
                print("h37_gpu.py CFG 덮어쓰기:", ov, flush=True)
    exec(compile(S2_CODE, "<s2_ref>", "exec"), g)
    exec(compile(H37_HELPERS, "<h37_helpers>", "exec"), g)
    exec(compile(H37_TRAIN_SRC, "<h37_train_stage>", "exec"), g)
    g["device"] = g["pick_device"]()
    g["_cells"] = cells
    return g


def parse_arm(s):
    name, seed = s.split(":")
    seed = int(seed)
    assert name in ARMS and seed in SEEDS, s
    return name, seed


def epoch_batches_for(g, a, offset, smoke_steps):
    """fold 학습 행 a(train.csv 행 번호)로 epoch마다 PK 배치를 만들고 texts 위치(0..len(a)-1)로 바꿈."""
    import numpy as np
    y, groups, CFG = g["y"], np.asarray(g["groups"]), g["CFG"]
    pos = np.full(len(y), -1)
    pos[a] = np.arange(len(a))
    eb, info = [], []
    for e in range(CFG["deb_stage2_epochs"]):
        seed = CFG["seed"] + offset + e
        bs = g["pk_batches"](np.asarray(a), y, groups, seed)
        allr = np.concatenate(bs)
        same = sum(int((groups[x][:, None] == groups[x][None, :]).sum() - len(x)) for x in bs)
        sizes = np.array([len(x) for x in bs])
        n_lab = np.array([len(set(y[x].tolist())) for x in bs])
        info.append(dict(seed=seed, n_batches=len(bs), n16=int((sizes == 16).sum()), other_sizes=sorted(sizes[sizes != 16].tolist()),
                         rows=int(len(allr)), dup=int(len(allr) - len(set(allr.tolist()))), same_prompt_pairs=same, lab4=int((n_lab == 4).sum())))
        if smoke_steps:
            bs = bs[:max(1, smoke_steps // 2)]
        eb.append([pos[x] for x in bs])
        assert all((p >= 0).all() for p in eb[-1])
    return eb, info


def smoke_subset_R(texts, labels, steps, np):
    """smoke: R(노트북 deb_train_stage)의 n_steps가 steps쯤 되게 행을 줄임 (rng 0)."""
    n = max(16, int(steps * 16 / 2))
    pick = np.sort(np.random.default_rng(0).choice(len(texts), n, replace=False))
    return [texts[i] for i in pick], labels[pick]


def curve_rows(path, stage):
    import csv
    if not Path(path).exists():
        return []
    with open(path) as f:
        return [r for r in csv.DictReader(f) if r["stage"] == stage]


def write_steps_csv(g, path):
    import csv
    rows = g["H37_STEPS"]
    if not rows:
        return
    keys = ["stage", "step", "ce", "l_sup", "ce_ma", "sup_ma", "anchors", "same_prompt_pairs", "n_labels", "n"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})


def diag_line(g, Z, b, label):
    import numpy as np
    prompt, y = np.asarray(g["groups"])[b], g["y"][b]
    d1, d2, gap, nn = g["diag"](Z, prompt, y)
    zc = Z.astype(np.float64) - Z.astype(np.float64).mean(0)
    c1, c2, cgap, cnn = g["diag"](zc, prompt, y)
    say(f"  표현 진단 {label}: 원 D1 {d1:.4f} | D2 {d2:.4f} | gap {gap:+.4f} | NN {nn:.4f} || 평균 뺌 D1 {c1:.4f} | D2 {c2:.4f} | gap {cgap:+.4f} | NN {cnn:.4f}")
    return dict(d1=d1, d2=d2, gap=gap, nn=nn, c_d1=c1, c_d2=c2, c_gap=cgap, c_nn=cnn)


def stage1b_z(g, model, dtok, stage1_state, k, out_dir):
    """Stage 1b 가중치로 fold k 검증 행의 로짓과 z (설계 4장: 시작 전에 한 번, R5)."""
    import numpy as np
    b = g["cv_folds"][k][1]
    if hasattr(model, "proj"):
        del model.proj
    model.load_state_dict(stage1_state)
    t = time.time()
    lo, Z, _ = g["h37_predict"](model, dtok, g["device"], g["train"].text.values[b])
    lo2 = g["deb_predict"](model, dtok, g["device"], g["train"].text.values[b])
    same = float(np.abs(lo - lo2).max())
    ba = g["balanced_accuracy_score"](g["y"][b], lo.argmax(1))
    say(f"Stage 1b fold {k} {len(b)}행: z {Z.shape} {time.time() - t:.1f}초 | 단독 BA {ba:.4f} | h37_predict 로짓 − deb_predict 로짓 최대 절대 차이 {same:.3g}")
    dg = diag_line(g, Z, b, f"Stage 1b fold {k}")
    if k == 0:
        okr5 = all(abs(dg[key] - R5_REF[key]) <= 0.003 for key in R5_REF)
        say(f"R5 Stage 1b z 진단 vs 설계 1.2절 (D1 0.6483, D2 0.2582, NN 0.5074, ±0.003): D1 {dg['d1']:.4f} D2 {dg['d2']:.4f} NN {dg['nn']:.4f} -> "
            f"{'맞음' if okr5 else '틀림'}")
        dg["r5"] = bool(okr5)
    f = out_dir / f"h37_stage1b_f{k}.npz"
    np.savez(str(f) + ".tmp.npz", rows=b, logits=lo.astype(np.float32), z=Z.astype(np.float16))
    os.replace(str(f) + ".tmp.npz", f)
    return dict(diag=dg, ba=ba, h37_vs_deb_predict=same)


def run_arm(g, model, dtok, stage1_state, name, seed, k, smoke_steps, out_dir):
    import numpy as np
    import torch
    CFG, train, y = g["CFG"], g["train"], g["y"]
    groups = np.asarray(g["groups"])
    a, b = g["cv_folds"][k]
    offset = SEEDS[seed]
    tag = f"{name}_{seed}"
    texts, labels, prompts = list(train.text.values[a]), y[a], groups[a]
    val_t, val_y = train.text.values[b].tolist(), y[b]
    if smoke_steps:
        vi = np.random.default_rng(1).choice(len(b), 64, replace=False)
        val_t, val_y = [val_t[i] for i in vi], val_y[vi]
    stage = f"deb-stage2-fold{k}-{tag}"
    g["DEB_CURVE_FILE"] = f"deb_curve_{FILE_TAG}.csv"  # 노트북 함수가 이 이름을 전역에서 읽음 (군은 stage 이름으로 구별)
    curve = g["WORK_DIR"] / g["DEB_CURVE_FILE"]
    if hasattr(model, "proj"):
        del model.proj
    model.load_state_dict(stage1_state)  # strict (투영 머리 없음)
    lam = None
    pk_info = None
    if name in ("C0", "H37"):
        torch.manual_seed(PROJ_SEED)  # 설계 2장: 학습 시드를 정하기 전에 투영 머리를 만듦 (C0·H37 같은 난수 소비)
        model.proj = g["h37_make_proj"](model.head.in_features, PROJ_DIM).to(g["device"])
        eb, pk_info = epoch_batches_for(g, a, offset, smoke_steps)
        if name == "H37":
            lam = LAM
            if os.environ.get("H37_LAM") is not None:
                assert smoke_steps, "H37_LAM은 smoke에서만"
                lam = float(os.environ["H37_LAM"])
        for e, inf in enumerate(pk_info):
            say(f"  [{tag}] PK epoch {e} (배치 seed {inf['seed']}): 배치 {inf['n_batches']}개 | 크기 16: {inf['n16']}, 그 밖 {inf['other_sizes']} | "
                f"행 {inf['rows']} (중복 {inf['dup']}) | 같은 프롬프트 쌍 {inf['same_prompt_pairs']} | 라벨 수 4인 배치 {inf['lab4']}")
    elif smoke_steps:
        texts, labels = smoke_subset_R(texts, labels, smoke_steps, np)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    say(f"[{tag}] fold {k} 학습 시작: 군 {name}, 시드 {seed} (seed_offset {offset}, torch·numpy 시드 {seed}), 행 {len(texts):,}"
        + (f", SupCon λ {lam}" if lam is not None else ""))
    n_before = len(g["H37_STEPS"])
    t = time.time()
    try:
        if name == "R":
            fin = g["deb_train_stage"](model, dtok, g["device"], texts, labels, CFG["deb_stage2_epochs"], CFG["deb_stage2_lr"],
                                       CFG["deb_stage2_budget_h"], stage, val=(val_t, val_y), val_points=CFG["deb_val_points"][1], seed_offset=offset)
        else:
            fin = g["h37_train_stage"](model, dtok, g["device"], texts, labels, CFG["deb_stage2_epochs"], CFG["deb_stage2_lr"],
                                       CFG["deb_stage2_budget_h"], stage, val=(val_t, val_y), val_points=CFG["deb_val_points"][1],
                                       seed_offset=offset, epoch_batches=eb, prompts=prompts, sup_lam=lam)
    except torch.cuda.OutOfMemoryError:
        peak = torch.cuda.max_memory_allocated() / 2**30
        say(f"[{tag}] OOM (GPU 최대 {peak:.2f}GiB): 설계 3.2절에 따라 멈춥니다. S3가 S2에 알립니다.")
        print("== H37 FAIL == OOM", flush=True)
        raise SystemExit(3)
    secs = time.time() - t
    if not fin:
        say(f"[{tag}] fold {k}: 시간 예산 또는 NTL_STOP_AT에 걸려 끝나지 않음 -> 저장하지 않음")
        return None
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else float("nan")
    t = time.time()
    lo, Z, U = g["h37_predict"](model, dtok, g["device"], train.text.values[b], with_u=(name == "H37"))
    p_secs = time.time() - t
    rows = curve_rows(curve, stage)
    last = rows[-1] if rows else {}
    st = g["H37_STEPS"][n_before:]
    n_steps = int(last.get("n_steps", -1) or -1)
    warm = max(1, int(n_steps * CFG["deb_warmup"]))
    info = dict(arm=name, seed=seed, seed_offset=offset, fold=k, tag=tag, n_rows=len(texts), n_steps=n_steps, warmup=warm,
                batches_per_epoch=[p["n_batches"] for p in pk_info] if pk_info else None, pk=pk_info,
                same_prompt_pairs_total=int(sum(s["same_prompt_pairs"] for s in st)) if st else None,
                anchors_mean=float(np.mean([s["anchors"] for s in st if s["anchors"] is not None])) if any(s["anchors"] is not None for s in st) else None,
                lam=lam, tau=TAU if name == "H37" else None, train_secs=secs, predict_secs=p_secs, gpu_peak_gib=peak,
                skipped=int(last.get("skipped", -1) or -1), overflow=int(last.get("overflow", -1) or -1), curve=rows,
                ce_end=st[-1]["ce_ma"] if st else None, sup_end=st[-1]["sup_ma"] if st else None, smoke_steps=smoke_steps,
                nonfinite=int((~np.isfinite(lo)).sum()), stage1_md5=g.get("_stage1_md5"))
    ba = g["balanced_accuracy_score"](y[b], lo.argmax(1))
    info["ba"] = float(ba)
    say(f"[{tag}] fold {k}: 학습 {secs / 60:.1f}분 | 예측 {len(b)}행 {p_secs:.1f}초 | 단독 BA {ba:.4f} | GPU 최대 {peak:.2f}GiB | "
        f"스텝 {n_steps}, warmup {warm} | 비정상 손실 건너뜀 {info['skipped']}, fp16 overflow {info['overflow']} | NaN/inf {info['nonfinite']}"
        + (f" | 같은 프롬프트 쌍 합 {info['same_prompt_pairs_total']}" if st else "")
        + (f" | 끝 CE 이동 평균 {info['ce_end']:.4f}" if st else "") + (f", L_sup 이동 평균 {info['sup_end']:.4f}" if info["sup_end"] is not None else ""))
    info["diag_z"] = diag_line(g, Z, b, f"{tag} z")
    if U is not None:
        info["diag_u"] = diag_line(g, U, b, f"{tag} u")
    res = dict(logits=lo.astype(np.float32), z=Z.astype(np.float16))
    if U is not None:
        res["u"] = U.astype(np.float16)
    f = out_dir / f"h37_{tag}_f{k}.npz"
    np.savez(str(f) + ".tmp.npz", rows=b, ids=train.id.astype(str).values[b].astype("U"), y=y[b], prompt=groups[b].astype("U"), **res)
    os.replace(str(f) + ".tmp.npz", f)
    (out_dir / f"h37_{tag}_f{k}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=float))
    say(f"[{tag}] 저장 {f.name} (md5 {md5(f)})")
    return info


def merge_fold0(out_dir, meta):
    """군별 fold 0 파일 -> h37_fold0.npz (설계 4장 키) + h37_train.json."""
    import numpy as np
    W = Path(out_dir)
    out = {}
    s1 = W / "h37_stage1b_f0.npz"
    if s1.exists():
        z = np.load(s1)
        out["z_stage1b"] = z["z"]
        out["logits_stage1b"] = z["logits"]
    infos = {}
    for tag in [s.replace(":", "_") for s in P0_ARMS]:
        f = W / f"h37_{tag}_f0.npz"
        if not f.exists():
            continue
        z = np.load(f)
        if "rows" not in out:
            out.update(rows=z["rows"], ids=z["ids"], y=z["y"], prompt=z["prompt"])
        assert (z["rows"] == out["rows"]).all() and (z["ids"] == out["ids"]).all()
        out[f"logits_{tag}"] = z["logits"]
        out[f"z_{tag}"] = z["z"]
        if "u" in z.files:
            out[f"u_{tag}"] = z["u"]
        infos[tag] = json.loads((W / f"h37_{tag}_f0.json").read_text())
    np.savez(str(W / "h37_fold0.npz") + ".tmp.npz", **out)
    os.replace(str(W / "h37_fold0.npz") + ".tmp.npz", W / "h37_fold0.npz")
    (W / "h37_train.json").write_text(json.dumps(dict(meta=meta, arms=infos), ensure_ascii=False, indent=1, default=float))
    say(f"merge: h37_fold0.npz 키 {sorted(out)} (md5 {md5(W / 'h37_fold0.npz')}) | h37_train.json 군 {list(infos)}")


def main_train(mode, arm_args, folds):
    import numpy as np
    import torch
    set_env_defaults()
    g = run_cells()
    CFG, device, train, y = g["CFG"], g["device"], g["train"], g["y"]
    smoke_steps = int(os.environ.get("H37_SMOKE_STEPS", "0"))
    if device.type != "cuda":
        assert smoke_steps, "GPU가 필요합니다 (CPU는 H37_SMOKE_STEPS smoke에서만)"
    W = g["WORK_DIR"]
    stop_at = float(os.environ.get("NTL_STOP_AT", "inf"))
    say("장치:", torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "| torch", torch.__version__, "| transformers",
        __import__("transformers").__version__, "| deb_amp", CFG["deb_amp"], "| grad ckpt", CFG["deb_grad_ckpt"], "| stage2 budget",
        CFG["deb_stage2_budget_h"], "| 멈춤", time.strftime("%F %T", time.localtime(stop_at)) if math.isfinite(stop_at) else "없음",
        "| CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
    if not arm_args:
        arm_args = P0_ARMS if mode == "p0" else MAIN_ARMS
    arms = [parse_arm(s) for s in arm_args]
    say(f"모드 {mode} | 군 {[f'{n}_{s}' for n, s in arms]} | fold {folds} | λ {LAM}, τ {TAU}, 투영 {PROJ_DIM}차원 (seed {PROJ_SEED})"
        + (f" | smoke {smoke_steps}스텝" if smoke_steps else ""))
    s1 = Path(os.environ["H37_STAGE1"])
    s1_md5 = md5(s1)
    g["_stage1_md5"] = s1_md5
    say(f"시작 가중치 {s1} md5 {s1_md5} (기대 {STAGE1_MD5}) -> {'같음' if s1_md5 == STAGE1_MD5 else '다름'}")
    if not smoke_steps:
        assert s1_md5 == STAGE1_MD5
    fref = np.load(os.environ["NTL_FOLD_REF"], allow_pickle=True)["fold"]
    for k, (_, b) in enumerate(g["cv_folds"]):
        assert (np.where(fref == k)[0] == b).all()
    v11p = os.environ.get("H37_V11_OOF")
    if v11p and Path(v11p).exists():
        zv = np.load(v11p)
        assert (zv["ids"] == train.id.astype(str).values).all() and (zv["y"] == y).all() and (zv["fold"] == fref).all(), "V11 OOF ids/y/fold ≠"
        b0 = g["cv_folds"][0][1]
        say(f"V11 OOF ({v11p}, md5 {md5(v11p)}): ids·y·fold = train·oof_v4 | V11 fold 0 단독 BA "
            f"{g['balanced_accuracy_score'](y[b0], zv['oof'][b0].argmax(1)):.4f} (기대 0.6019)")
    model, dtok = g["build_deberta"](g["find_deberta"](), device)
    g["load_deb"](model, s1)
    stage1_state = g["deb_state"](model, half=False)
    meta = dict(mode=mode, device=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", torch=torch.__version__,
                transformers=__import__("transformers").__version__, amp=str(model.amp_dtype), stage1_md5=s1_md5, lam=LAM, tau=TAU,
                proj_dim=PROJ_DIM, proj_seed=PROJ_SEED, smoke_steps=smoke_steps, stop_at=stop_at if math.isfinite(stop_at) else None)
    done, s1info = [], {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for k in folds:
        if time.time() > stop_at:
            break
        s1info[k] = stage1b_z(g, model, dtok, stage1_state, k, W)
    meta["stage1b"] = s1info
    order = [(n, s, k) for k in folds for n, s in arms] if mode == "p0" else [(n, s, k) for n, s in arms for k in folds]
    for name, seed, k in order:
        if time.time() > stop_at:
            say(f"멈춤: NTL_STOP_AT이 지나 {name}_{seed} fold {k}부터 하지 않습니다.")
            break
        info = run_arm(g, model, dtok, stage1_state, name, seed, k, smoke_steps, W)
        write_steps_csv(g, W / f"h37_steps_{FILE_TAG}.csv")
        if info is None:
            break
        done.append(f"{name}_{seed}_f{k}")
        if mode == "p0" and k == 0:
            merge_fold0(W, meta)
    say(f"끝난 군·fold: {done}")
    diff = train_diff(g["_cells"])
    say(f"h37_train_stage vs 노트북 deb_train_stage 줄 단위 diff ({sum(1 for l in diff if l[:1] in '+-' and l[:3] not in ('+++', '---'))}줄):")
    for l in diff:
        print("  " + l, flush=True)
    say(f"== H37 TRAIN DONE == {(time.time() - T_START) / 60:.1f}분")


def main_cells(dst):
    cells = load_cells()
    Path(dst).write_text(json.dumps(cells, ensure_ascii=False), encoding="utf-8")
    print(f"셀 {list(cells)} -> {dst} (md5 {md5(dst)})")


def main_assemble(p0_dir, main_dir, out_dir):
    """본 단계 OOF 조립 (설계 6장): fold 0 = P0 h37_fold0.npz 로짓, fold 1~4 = main 폴더의 h37_<군>_f<k>.npz. 형식은 ntl_deb_v11h4_oof.npz와 같음."""
    import numpy as np
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    v11 = np.load(ROOT / "out/v11/H4/ntl_deb_v11h4_oof.npz")
    fold, y, ids = v4["fold"], v4["y"], v11["ids"]
    p0 = np.load(Path(p0_dir) / "h37_fold0.npz")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for tag in [s.replace(":", "_") for s in MAIN_ARMS]:
        oof = np.full((len(y), 18), np.nan, dtype=np.float32)
        b0 = np.where(fold == 0)[0]
        assert (p0["rows"] == b0).all() and (p0["ids"] == ids[b0]).all()
        oof[b0] = p0[f"logits_{tag}"]
        for k in range(1, 5):
            z = np.load(Path(main_dir) / f"h37_{tag}_f{k}.npz")
            bk = np.where(fold == k)[0]
            assert (z["rows"] == bk).all() and (z["ids"] == ids[bk]).all() and (z["y"] == y[bk]).all()
            oof[bk] = z["logits"]
        assert np.isfinite(oof).all(), tag
        f = Path(out_dir) / f"ntl_deb_{FILE_TAG}_{tag}_oof.npz"
        np.savez(f, oof=oof, ids=ids, y=y, fold=fold)
        print(f"조립 {f} (md5 {md5(f)})", flush=True)
    print("== H37 ASSEMBLE DONE ==", flush=True)


if __name__ == "__main__":
    argv = sys.argv[1:]
    mode = argv[0] if argv else ""
    assert mode in ("p0", "main", "cells", "assemble"), mode
    try:
        if mode == "cells":
            main_cells(argv[1])
        elif mode == "assemble":
            main_assemble(*argv[1:4])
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
    except SystemExit as e:
        if e.code not in (0, None):
            print("== H37 FAIL ==", flush=True)
        raise
    except BaseException:
        traceback.print_exc()
        print("== H37 FAIL ==", flush=True)
        sys.exit(1)
