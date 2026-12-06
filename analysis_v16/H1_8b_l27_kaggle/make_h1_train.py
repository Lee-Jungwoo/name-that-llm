"""v16-H1: H3m 학습 스크립트(analysis_v15/H3_qwen8b_l24/train_h3.py) -> Kaggle T4×2 실행 사본 train_h1.py (design.md 1·2·6장).
원본은 고치지 않고 문자열 치환·함수 교체로 사본을 만듭니다. 치환은 모두 정확히 1번 맞아야 합니다. 바꾼 줄에는 "H1:" 주석.

바꾸는 것:
- 구조 L27A(앞 27층, 깊이 [3, 6, 9, 13, 18, 22, 27], q·k·v·o LoRA 108개), main 단계만.
- nf4 compute fp16 + fp16 autocast + GradScaler (T4), 메모리 상한 없음(탐침 상한 = GPU 전체 x 0.90).
- 데이터 병렬(torchrun, 손으로 기울기 all_reduce), 전역 배치 8행을 rank로 나눔, 탐침 후보 Q1~Q5(rank 몫 4행의 누적·checkpointing).
- 커널 시간 멈춤(NTL_STOP_AT, Stage 1 체크포인트 뒤 상태 "stop"), 배치 순서 해시 대조, Stage 2는 남은 시간 < 0.6h면 fold를 시작하지 않음.
- 발산 멈춤(곡선: NaN·두 점 연속 오름·50% > 25%; GradScaler 건너뜀 > 1%), fp16 넘침 점검 F1·F2.
- 끝 상태는 OUT_DIR/h1_status.json (done / stop / diverge / fp16), 표시 줄 "== H1 TRAIN DONE ==" 등. 모든 rank가 종료 코드 0(예외만 1).
사용: make_h1_train.py <train_h3.py> <실행 사본 .py>
"""
import ast
import hashlib
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8").read()
SRC_MD5 = hashlib.md5(s.encode()).hexdigest()
assert SRC_MD5 == "a5b905e57baf7d6596deee2fa08a9265", f"train_h3.py가 H3m·H3m2 판(커밋 087401f)과 다릅니다: {SRC_MD5}"


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:100])
    s = s.replace(old, new)


def replace_block(start, end, new):
    """start로 시작해 end 바로 앞까지를 new로 바꿈(start·end 모두 정확히 1번)."""
    global s
    assert s.count(start) == 1 and s.count(end) == 1, (s.count(start), s.count(end), start[:60], end[:60])
    i, j = s.index(start), s.index(end)
    assert i < j
    s = s[:i] + new + s[j:]


# 0. 머리말
s = ("# H1: v16-H1 Kaggle T4×2 실행 사본. analysis_v16/H1_8b_l27_kaggle/make_h1_train.py가 train_h3.py(md5 " + SRC_MD5 + ")에서 만듦. 직접 고치지 마세요.\n"
     "# 사용: torchrun --nproc_per_node 2 train_h1.py --stage main --struct L27A  (한 프로세스면 python train_h1.py ...)\n" + s)

# 1. ROOT, rank, 끝 표시
rep('ROOT = Path(__file__).resolve().parents[2]\nHERE',
    'ROOT = Path(os.environ.get("H1_ROOT") or Path(__file__).resolve().parents[2])  # H1: Kaggle은 /kaggle/working/h1root\n'
    'RANK, WORLD, LOCAL_RANK = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("LOCAL_RANK", "0"))  # H1: torchrun\n'
    'IS_MAIN = RANK == 0  # H1: 파일 쓰기·검증·예측은 rank 0만\n'
    'H1_STOP_AT = float(os.environ["NTL_STOP_AT"]) if os.environ.get("NTL_STOP_AT") else None  # H1: 커널 멈춤 시각(epoch 초, 설계 2.5)\n'
    'HERE')
rep('ap.add_argument("--struct", choices=["L24M", "L18A"], default=None)',
    'ap.add_argument("--struct", choices=["L24M", "L18A", "L27A"], default=None)  # H1: L27A')
rep('DONE_MARK = {"p0": "== H3 P0 GPU DONE ==", "main": "== H3 MAIN GPU DONE =="}[ARGS.stage]\nFAIL_MARK = "== H3 FAIL =="',
    'DONE_MARK = "== H1 TRAIN DONE =="  # H1\nFAIL_MARK = "== H1 FAIL =="  # H1\n'
    'assert ARGS.stage == "main" and ARGS.struct == "L27A", "H1은 main L27A만"  # H1')

# 2. 구조 L27A
rep('''                                n_trainable=8241170, missing=0, unexpected=18 * 11 + 1)),
}''', '''                                n_trainable=8241170, missing=0, unexpected=18 * 11 + 1)),
    # H1: 설계 1.1 L27A. 학습 파라미터 = 425,984 x 27 + 8,192 x 7 + 4,096 x 7 x 18 + 18 = 12,075,026, 남는 키 (36 - 27) x 11 + lm_head
    "L27A": dict(keep_layers=27, depths=[3, 6, 9, 13, 18, 22, 27], echo_input=True,
                 lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
                 h3_expect=dict(model_type="qwen3", hidden_size=4096, num_hidden_layers=36, keep=27, n_linear4bit=189, n_lora=108,
                                n_trainable=12075026, missing=0, unexpected=9 * 11 + 1)),
}''')
rep('os.environ.setdefault("NTL_WORK", str(ROOT / ("out/v15/H3/run_p0" if ARGS.stage == "p0" else "out/v15/H3/run_main")))\n'
    'os.environ.setdefault("NTL_BASE_MODEL", "/home/linux/jw/models/Qwen3-8B-Base")\n'
    'os.environ.setdefault("NTL_OUT", str(ROOT / "out/v15/H3"))  # H3: h3_p0_*.npz, h3_gpu_*.json, oof.npz',
    'os.environ.setdefault("NTL_WORK", str(ROOT / "out/v16/H1/run"))  # H1\n'
    'os.environ.setdefault("NTL_BASE_MODEL", "/kaggle/input/qwen-3/transformers/8b-base/1")  # H1: Kaggle 공식 모델\n'
    'os.environ.setdefault("NTL_OUT", str(ROOT / "out/v16/H1"))  # H1: h1_gpu_main.json, oof.npz, h1_status.json')
rep('Path(os.environ["NTL_OUT"]).mkdir(parents=True, exist_ok=True)\n',
    'Path(os.environ["NTL_OUT"]).mkdir(parents=True, exist_ok=True)\n'
    'if RANK > 0:  # H1: rank 1 이상은 출력을 작업 폴더의 rank<r>.log로 (rank 0 로그만 커널 로그에)\n'
    '    sys.stdout = sys.stderr = open(Path(os.environ["NTL_WORK"]) / f"rank{RANK}.log", "a", buffering=1)\n')

# 3. 설정 (NTL_CFG 앞에)
rep('CFG.update(STAGE_CFG)\n',
    'CFG.update(STAGE_CFG)\n'
    '# H1: 설계 2장. fp16 + GradScaler, 메모리 상한 없음, 전역 배치 8, 커널 이어 하기, 발산·fp16 멈춤, CPU 점검용 주입\n'
    'CFG.update(lora_file_tag="v16h1", gpu_mem_cap_gib=None, global_batch=8, head_dropout=0.1, h1_expect_hash="8b9c46e8121a",\n'
    '           h1_ddp_overhead=1.05, h1_stage2_min_left_h=0.6, h1_scaler_warm=200, h1_scaler_skip_max=0.01,\n'
    '           h1_fp16_check=True, h1_fp16_rows=32, h1_fp16_hmax=32768.0, h1_cpu_amp=False,\n'
    '           h1_smoke_nan_steps=None, h1_smoke_inf_grad_steps=None, h1_fake_val_losses=None, h1_fake_hmax=None)  # H1\n')

# 4. 장치(rank마다 GPU 하나), 머리 dropout
rep('''    if torch.cuda.is_available():
        return torch.device("cuda:0")''', '''    if torch.cuda.is_available():
        return torch.device(f"cuda:{LOCAL_RANK}")  # H1: rank마다 GPU 하나''')
rep('        self.drop = nn.Dropout(0.1)\n', '        self.drop = nn.Dropout(CFG["head_dropout"])  # H1: CPU 점검에서 0으로 (결과 비교)\n')
rep('''        ctx = torch.autocast("cuda", dtype=self.amp_dtype) if self.amp_dtype is not None else nullcontext()  # bf16 autocast''',
    '''        ctx = torch.autocast(input_ids.device.type, dtype=self.amp_dtype) if self.amp_dtype is not None else nullcontext()  # H1: fp16 autocast (CPU 점검은 cpu)''')

# 5. nf4 compute fp16, 임베딩 fp16
rep('''                                                         bnb_4bit_compute_dtype=torch.bfloat16),
                  dtype=torch.bfloat16, device_map={"": 0})''',
    '''                                                         bnb_4bit_compute_dtype=torch.float16),  # H1: T4 fp16
                  dtype=torch.float16, device_map={"": device.index or 0})  # H1: 임베딩·norm fp16, rank의 GPU''')
rep('''        assert torch.cuda.get_device_capability(0)[0] >= 8, "H3은 bf16 GPU(3060)를 전제로 합니다."
        amp = torch.bfloat16  # bf16 autocast, GradScaler 없음
    else:
        amp = None''', '''        amp = torch.float16  # H1: T4(capability 7.5) fp16 autocast + GradScaler (설계 2.2)
    else:
        amp = torch.float16 if CFG["h1_cpu_amp"] else None  # H1: CPU 점검은 cpu autocast fp16 + GradScaler("cpu")로 경로만 봄''')

# 6. 데이터 병렬 도구 (torch import 바로 뒤)
rep('''import torch
from torch import nn
from torch.nn import functional as F
''', '''import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist  # H1
from datetime import timedelta  # H1

# ---- H1: 데이터 병렬 (설계 2.3). 손으로 기울기 합치기(DDP 클래스 안 씀) ----
if WORLD > 1:
    if torch.cuda.is_available():
        torch.cuda.set_device(LOCAL_RANK)
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo", timeout=timedelta(minutes=90))
H1_DEV = torch.device(f"cuda:{LOCAL_RANK}") if torch.cuda.is_available() else torch.device("cpu")


def h1_barrier():
    if WORLD > 1:
        dist.barrier()


def h1_reduce(vals):
    """H1: 실수 목록을 모든 rank에서 더함(한 프로세스면 그대로)."""
    if WORLD == 1:
        return [float(v) for v in vals]
    t = torch.tensor([float(v) for v in vals], dtype=torch.float64, device=H1_DEV)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def h1_any(*flags):
    """H1: 한 rank라도 참이면 모두 참. rank 0만 정하는 일은 IS_MAIN and 조건으로 넘김."""
    return [v > 0 for v in h1_reduce([1.0 if f else 0.0 for f in flags])]


def h1_allreduce_grads(params):
    """H1: 학습 파라미터 기울기를 rank 합 / WORLD로 (기울기가 없는 rank는 0)."""
    if WORLD == 1:
        return
    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    flat = torch._utils._flatten_dense_tensors(grads)
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat /= WORLD
    for p, g in zip(params, torch._utils._unflatten_dense_tensors(flat, grads)):
        if p.grad is None:
            p.grad = g.clone()
        else:
            p.grad.copy_(g)


def h1_param_sum(model):
    return float(sum(p.detach().double().sum().item() for p in model.parameters() if p.requires_grad))

''')

# 7. 배치 만들기: 안정 정렬 (이어 하기에서 순서가 같게, H9와 같음)
rep('        order = order[np.argsort(lengths)]\n', '        order = order[np.argsort(lengths, kind="stable")]  # H1\n')
rep('        chunk = chunk[np.argsort(lengths[chunk])]\n', '        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]  # H1\n')

# 8. train_stage 교체
NEW_TRAIN_STAGE = '''def train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None, eval_fn=None, epoch_fn=None,
                frac=1.0):
    """H1: train_h3.py train_stage의 데이터 병렬·fp16 판 (설계 2.2~2.5, 6장).
    전역 배치 CFG["global_batch"](8)행을 make_batches로 만들고(안정 정렬), rank마다 np.array_split로 나눈 뒤 누적 CFG["grad_accum"]개로 다시 나눕니다.
    손실 = 행 가중 손실 합 / 전역 배치 행 수 x WORLD, 기울기 = rank 합 / WORLD (= H3m 8행 평균 손실의 기울기).
    전역 배치에 비정상 손실이 하나라도 있으면 모든 rank가 그 배치를 버리고(갱신 없이) 스텝만 셉니다.
    돌려줌: True(끝) / False(시간 예산) / "STOP"(커널 멈춤 시각·CPU 점검 끊기, 체크포인트 저장) / "DIVERGE"(발산, 체크포인트 저장)."""
    params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(model.head.parameters()) + list(model.norms.parameters())
    head_ids = {id(p) for p in head_params}
    optim = torch.optim.AdamW([{"params": [p for p in params if id(p) not in head_ids], "lr": lr},
                               {"params": head_params, "lr": lr * CFG["head_lr_mult"]}], weight_decay=0.01)
    ids_list, starts = tokenize_all(tok, texts, tag=name)
    lengths = np.array([len(s) for s in ids_list])
    GB, accum = CFG["global_batch"], CFG["grad_accum"]
    n_steps_full = epochs * math.ceil(len(texts) / GB)  # 가중치 갱신 횟수 (전역 배치 수)
    n_steps = n_steps_full if frac >= 1 else max(1, math.ceil(frac * n_steps_full))
    n_micro = n_steps  # H1: 건너뜀 1% 규칙의 분모 = 전역 배치 수
    warmup = max(1, n_steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / n_steps))))
    scaler = torch.amp.GradScaler(device.type, enabled=model.amp_dtype == torch.float16)  # H1: fp16이면 켬
    labels = torch.tensor(np.array(labels), dtype=torch.long)
    if weights is not None:
        weights = torch.tensor(np.asarray(weights, dtype=np.float32))
        assert len(weights) == len(labels)
    start, step, skipped, running = time.time(), 0, 0, 0.0
    sc_skips = 0  # GradScaler가 건너뛴 갱신 수
    t_prev = 0.0
    resume_epoch, resume_bi, step0 = 0, 0, 0
    resume_hash = None
    use_ckpt = ckpt_path is not None and CFG["stage1_ckpt_min"] > 0
    if use_ckpt and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ck["n_rows"] == len(texts) and ck["n_steps"] == n_steps, (
            f"{ckpt_path}는 행 {ck['n_rows']:,}개 / {ck['n_steps']}스텝 학습의 체크포인트인데 지금은 {len(texts):,}개 / {n_steps}스텝입니다.")
        assert ck.get("global_batch") == GB, f"체크포인트의 전역 배치 {ck.get('global_batch')}이 지금 {GB}과 다릅니다."
        assert ck.get("frac", 1.0) == frac, f"체크포인트의 stage1_frac {ck.get('frac')}이 지금 {frac}과 다릅니다."
        missing = model.load_state_dict(ck["state"], strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys
        optim.load_state_dict(ck["optim"])
        sched.load_state_dict(ck["sched"])
        if ck["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler"])
        resume_epoch, resume_bi = ck["epoch"], ck["bi"]
        step, skipped, running = ck["step"], ck["skipped"], ck["running"]
        sc_skips = int(ck.get("h1_scaler_skips", 0))
        resume_hash = ck.get("h1_batch_hash")
        step0 = step
        t_prev = float(ck.get("train_sec", 0.0))
        start = time.time() - t_prev
        print(f"[{name}] 체크포인트에서 이어 하기: {step}/{n_steps} 스텝 (epoch {resume_epoch}, 전역 배치 {resume_bi}부터), loss {running:.3f} | "
              f"GradScaler 스케일 {scaler.get_scale() if scaler.is_enabled() else '-'}, 건너뛴 갱신 {sc_skips} | 체크포인트 rank 수 {ck.get('world')} -> 지금 {WORLD} | "
              f"이어 한 시각 {time.strftime('%F %T')}", flush=True)
    last_ck = time.time()
    log_every = max(1, n_steps // (50 if use_ckpt else 10))
    P_ = CFG["lora_stage1_eval_points"] if eval_fn is not None else 0
    eval_steps = {math.ceil(n_steps * j / P_) for j in range(1, P_ + 1)} if P_ > 0 else set()
    first_gn = None
    eval_sec = 0.0
    PEAKS.clear()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def save_ckpt(epoch, next_bi, batches):  # H1: rank 0만 씀. 배치 순서 해시·GradScaler·rank 수를 넣음
        if not IS_MAIN:
            return
        torch.save({"state": trainable_state(model), "optim": optim.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "bi": next_bi, "step": step, "skipped": skipped,
                    "running": float(running), "train_sec": time.time() - start, "n_rows": len(texts), "n_steps": n_steps, "frac": frac, "n_steps_full": n_steps_full,
                    "global_batch": GB, "batch_size": CFG["batch_size"], "grad_accum": accum, "world": WORLD,
                    "h1_batch_hash": batch_order_hash(batches), "h1_scaler_skips": sc_skips, "rng_cpu": torch.get_rng_state()},
                   str(ckpt_path) + ".tmp")
        os.replace(str(ckpt_path) + ".tmp", ckpt_path)
        print(f"[{name}] 체크포인트 저장: {step}/{n_steps} 스텝 | {(time.time() - start) / 60:.1f}분", flush=True)

    batch_seed = CFG["seed"]
    hashes = {}
    if name.startswith("stage2"):
        batch_seed = CFG["lora_stage2_seed"]
        torch.manual_seed(batch_seed + 7919 * RANK)  # H1: rank마다 dropout 난수
        torch.cuda.manual_seed_all(batch_seed + 7919 * RANK)
        hashes = dict(seed42=batch_order_hash(make_batches(lengths, GB, True, seed=CFG["seed"])),
                      run=batch_order_hash(make_batches(lengths, GB, True, seed=batch_seed)))
        print(f"[{name}] 첫 epoch 배치 순서 해시: seed {CFG['seed']} {hashes['seed42']} / 실행 seed {batch_seed} {hashes['run']}", flush=True)
    else:  # H1: Stage 1 dropout 난수는 rank·이어 한 스텝으로 정함 (설계 2.3)
        torch.manual_seed(CFG["seed"] + 100003 * step + 7919 * RANK)
        torch.cuda.manual_seed_all(CFG["seed"] + 100003 * step + 7919 * RANK)

    def record(done):
        RUN_STATS[name] = dict(step=step, n_steps=n_steps, n_steps_full=n_steps_full, frac=frac, warmup=warmup, rows=len(texts), skipped=skipped, n_micro=n_micro, done=done,
                               minutes=round((time.time() - start) / 60, 2), eval_minutes=round(eval_sec / 60, 2), resumed_from=step0,
                               batch_size=CFG["batch_size"], grad_accum=accum, global_batch=GB, world=WORLD, grad_ckpt=CFG["lora_grad_ckpt"],
                               grad_ckpt_active=bool(getattr(model.trunk, "is_gradient_checkpointing", False)),
                               s_per_step=round((time.time() - start - t_prev - eval_sec) / max(1, step - step0), 4), prev_minutes=round(t_prev / 60, 2), lr=lr, epochs=epochs,
                               batch_seed=batch_seed, batch_hash=hashes, first_grad_norm=first_gn, scaler=bool(scaler.is_enabled()),
                               scaler_scale=float(scaler.get_scale()) if scaler.is_enabled() else None, scaler_skips=sc_skips,
                               amp=str(model.amp_dtype), weights_sum=None if weights is None else round(float(weights.sum()), 2),
                               gpu_peak_gib=round(max([torch.cuda.max_memory_allocated()] + PEAKS) / 2**30, 3) if device.type == "cuda" else None,
                               final_loss=float(running))
    model.train()
    optim.zero_grad(set_to_none=True)
    for epoch in range(resume_epoch, epochs):
        batches = make_batches(lengths, GB, True, seed=batch_seed + epoch)
        if name == "stage1":  # H1: 배치 순서 해시 (설계 1.2·2.5), 이어 하기면 체크포인트의 해시와 같아야 함
            hh = batch_order_hash(batches)
            print(f"[{name}] H1 epoch {epoch + 1} 배치 순서 해시 {hh} (기대 {CFG['h1_expect_hash']}, 같음 {hh == CFG['h1_expect_hash']})"
                  + (f" (체크포인트 {resume_hash})" if epoch == resume_epoch and resume_hash else ""), flush=True)
            CHECKS.setdefault("H1", {})["batch_hash"] = dict(got=hh, expect=CFG["h1_expect_hash"], same=hh == CFG["h1_expect_hash"])
            assert not (epoch == resume_epoch and resume_hash and hh != resume_hash), "H1: 이어 하기 배치 순서가 체크포인트와 다릅니다."
        for bi, batch in enumerate(batches):
            if epoch == resume_epoch and bi < resume_bi:
                continue
            if step >= n_steps:
                break
            # H1: 멈춤은 갱신 경계에서 rank 0이 정하고 모든 rank가 같이 (설계 2.5)
            smoke_cut = name == "stage1" and CFG["h3_smoke_stop_step"] is not None and step >= CFG["h3_smoke_stop_step"]  # CPU 점검 전용
            kstop = use_ckpt and H1_STOP_AT is not None and time.time() > H1_STOP_AT
            f_stop, f_budget = h1_any(IS_MAIN and (kstop or smoke_cut), IS_MAIN and time.time() - start > budget_h * 3600)
            if f_stop or f_budget:
                print(f"[{name}] {'커널 멈춤 시각(NTL_STOP_AT)' if f_stop else '시간 예산'} 도달, {step}/{n_steps} 스텝에서 중단", flush=True)
                if use_ckpt:
                    save_ckpt(epoch, bi, batches)
                h1_barrier()
                record(False)
                model.eval()
                return "STOP" if f_stop else False
            share = np.array_split(np.asarray(batch), WORLD)[RANK]
            micros = [m for m in np.array_split(share, accum) if len(m)]
            bad_local, loss_sum = False, 0.0
            for mb in micros:
                ids, mask, pool = collate(ids_list, starts, mb, CFG["pad_id"], device)
                per_row = F.cross_entropy(model(ids, mask, pool), labels[mb].to(device), label_smoothing=0.05, reduction="none")
                wsum = (per_row * weights[mb].to(device)).sum() if weights is not None else per_row.sum()
                loss = wsum / len(batch) * WORLD
                if CFG["h1_smoke_nan_steps"] and step in CFG["h1_smoke_nan_steps"] and RANK == WORLD - 1:  # CPU 점검: 마지막 rank만 NaN
                    loss = loss * float("nan")
                if torch.isfinite(loss):
                    scaler.scale(loss).backward()
                    loss_sum += float(wsum.item())
                else:
                    bad_local = True
                    break
            bad, loss_tot = h1_reduce([1.0 if bad_local else 0.0, loss_sum])
            if bad > 0:  # H1: 모든 rank가 이 전역 배치를 버림 (갱신 없이 스텝만 셈: 배치 위치·cosine을 원래 순서와 맞춤)
                optim.zero_grad(set_to_none=True)
                skipped += 1
                print(f"[{name}] 비정상 손실: 전역 배치 {step + 1}을 모든 rank가 버림 (누적 {skipped})", flush=True)
                if name == "stage1" and skipped > CFG["stage1_skip_max"] * n_micro:
                    record(False)
                    raise RuntimeError(f"4.1-4(c): 비정상 손실로 버린 전역 배치 {skipped}개가 Stage 1 전체 {n_micro}개의 "
                                       f"{CFG['stage1_skip_max']:.0%}를 넘었습니다.")
                sched.step()
                step += 1
            else:
                lm = loss_tot / len(batch)
                running = 0.98 * running + 0.02 * lm if running else lm
                h1_allreduce_grads(params)
                if CFG["h1_smoke_inf_grad_steps"] and step in CFG["h1_smoke_inf_grad_steps"]:  # CPU 점검: 기울기 넘침 주입(모든 rank 같게)
                    params[0].grad.view(-1)[0] = float("inf")
                scaler.unscale_(optim)
                # H1: T6은 기울기가 유한한 첫 갱신에서 봄. 처음 스케일 65536에서 fp16 역전파가 넘치면 GradScaler가 건너뛰고 스케일을 줄이는 것이 정상
                if first_gn is None and math.isfinite(lora_b_grad_norm(model)):
                    first_gn = lora_b_grad_norm(model)
                    gn_attn = lora_b_grad_norm(model, ATTN_T)
                    gn_mlp = lora_b_grad_norm(model, MLP_T) if any(t in MLP_T for t in CFG["lora_targets"]) else None
                    gc_on = bool(getattr(model.trunk, "is_gradient_checkpointing", False))
                    t6 = dict(fp16_autocast=model.amp_dtype == torch.float16 if device.type == "cuda" else True,  # H1
                              scaler_on=scaler.is_enabled() == (model.amp_dtype == torch.float16), grad_ckpt_as_cfg=gc_on == CFG["lora_grad_ckpt"],
                              grad_norm_pos=first_gn > 0, attn_pos=gn_attn > 0, mlp_pos=gn_mlp is None or gn_mlp > 0)
                    print(f"[{name}] T6 autocast {model.amp_dtype} | GradScaler {scaler.is_enabled()} (스케일 {scaler.get_scale() if scaler.is_enabled() else '-'}) | "
                          f"gradient checkpointing {gc_on} | 첫 갱신 LoRA B grad norm {first_gn:.3e} (> 0; attention {gn_attn:.3e}) | "
                          f"rank {WORLD}개 x 마이크로 배치 {CFG['batch_size']} x 누적 {accum} = 전역 {GB} | "
                          f"어텐션 {model.trunk.config._attn_implementation} | 패딩 id {CFG['pad_id']} -> {all(t6.values())}", flush=True)
                    CHECKS.setdefault("T6", {})[name] = dict(t6, first_grad_norm=first_gn, grad_norm_attn=gn_attn, grad_norm_mlp=gn_mlp,
                                                             ok=all(t6.values()))
                    assert all(t6.values()), f"T6 실패: {t6}"
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                sc0 = scaler.get_scale() if scaler.is_enabled() else None
                scaler.step(optim)
                scaler.update()
                if scaler.is_enabled() and scaler.get_scale() < sc0:  # H1: GradScaler가 이 갱신을 건너뜀
                    sc_skips += 1
                    print(f"[{name}] GradScaler 넘침: 갱신 {step + 1} 건너뜀, 스케일 {sc0:g} -> {scaler.get_scale():g} (누적 {sc_skips})", flush=True)
                sched.step()
                optim.zero_grad(set_to_none=True)
                step += 1
            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | 건너뜀 {skipped} | GradScaler "
                      + (f"스케일 {scaler.get_scale():g}, 건너뛴 갱신 {sc_skips}" if scaler.is_enabled() else "꺼짐")
                      + f" | {(time.time() - start) / 60:.1f}분"
                      + (f" | GPU 최대 {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB" if device.type == "cuda" else ""), flush=True)
                if name == "stage1" and step > step0:
                    h1_speed(step, step0, n_steps, time.time() - start - t_prev - eval_sec)
            # H1: fp16 발산 규칙 (설계 6장 4): 첫 200갱신 뒤 GradScaler 건너뜀 > 1%. 모든 rank가 같은 기울기라 같은 판단
            if scaler.is_enabled() and step > CFG["h1_scaler_warm"] and sc_skips > CFG["h1_scaler_skip_max"] * step:
                H1_DIVERGE.update(point=None, reason=f"GradScaler 건너뛴 갱신 {sc_skips} > {CFG['h1_scaler_skip_max']:.0%} x {step}")
                print(f"[{name}] 발산(fp16): {H1_DIVERGE['reason']}", flush=True)
                if use_ckpt:
                    save_ckpt(epoch, bi + 1, batches)
                h1_barrier()
                record(False)
                model.eval()
                return "DIVERGE"
            if step in eval_steps:
                te = time.time()
                r_ = eval_fn(step, n_steps) if IS_MAIN else None  # H1: 검증은 rank 0만, 나머지는 기다림
                (dv,) = h1_any(IS_MAIN and r_ == "DIVERGE")
                eval_sec += time.time() - te
                model.train()
                if dv:
                    if use_ckpt:
                        save_ckpt(epoch, bi + 1, batches)
                    h1_barrier()
                    record(False)
                    model.eval()
                    return "DIVERGE"
            if use_ckpt and IS_MAIN and time.time() - last_ck > CFG["stage1_ckpt_min"] * 60 and bi + 1 < len(batches) and step < n_steps:
                save_ckpt(epoch, bi + 1, batches)
                last_ck = time.time()
        if epoch_fn is not None and epoch + 1 < epochs and step < n_steps:  # Stage 2 epoch별 fold BA (rank 0만)
            te = time.time()
            if IS_MAIN:
                epoch_fn(epoch)
            h1_barrier()
            eval_sec += time.time() - te
            model.train()
        if step >= n_steps:
            break
    print(f"[{name}] 완료: {step}스텝{f' (전체 {n_steps_full}스텝의 앞 {frac:.0%})' if frac < 1 else ''}, 비정상 손실로 버림 {skipped}회, "
          f"GradScaler 건너뜀 {sc_skips}회, {(time.time() - start) / 60:.1f}분", flush=True)
    record(True)
    model.eval()
    return True


H1_DIVERGE = {}  # H1: 발산 멈춤 사유 (설계 6장)


def h1_speed(step, step0, n_steps, train_sec):
    """H1: Stage 1 실측 초/갱신으로 남은 Stage 1과 멈춤 시각까지 갈 스텝을 적음 (설계 3장, 기록만)."""
    sps = train_sec / max(1, step - step0)
    left_h = (n_steps - step) * sps / 3600
    stop_left = (H1_STOP_AT - time.time()) / 3600 if H1_STOP_AT else None
    print(f"H1 시간 | {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} x {WORLD} | Stage 1 {sps:.3f}초/갱신 (이번 판 {step - step0}갱신) | "
          f"남은 Stage 1 {left_h:.2f}시간" + (f" | 멈춤 시각까지 {stop_left:.2f}시간 = 약 {int(max(0, stop_left) * 3600 / sps):,}갱신" if stop_left is not None else ""),
          flush=True)
    RUN_STATS["h1_speed"] = dict(s_per_step=round(sps, 4), step=step, left_h=round(left_h, 3), time=time.strftime("%F %T"))


'''
replace_block("def train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name,", "BAD_LOGITS = {}  # T8", NEW_TRAIN_STAGE)

# 9. 파일 이름
rep('GPU_JSON = OUT_DIR / {"p0": "h3_gpu_p0.json", "main": "h3_gpu_main.json"}[ARGS.stage]',
    'GPU_JSON = OUT_DIR / "h1_gpu_main.json"  # H1\nSTATUS_JSON = OUT_DIR / "h1_status.json"  # H1: done / stop / diverge / fp16')

# 10. Stage 2 fold: 저장·예측은 rank 0만
rep('''        ok = train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                         CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], name, epoch_fn=ep_ba)
        assert ok, f"{name}가 시간 예산 {CFG['stage2_budget_h']}시간 안에 끝나지 않았습니다."''',
    '''        ok = train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                         CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], name, epoch_fn=ep_ba)
        assert ok is True, f"{name}가 끝나지 않았습니다({ok}, 시간 예산 {CFG['stage2_budget_h']}시간 또는 GradScaler 발산)."  # H1''')
rep('''        exp_steps = CFG["stage2_epochs"] * math.ceil(math.ceil(len(a) / CFG["batch_size"]) / CFG["grad_accum"])''',
    '''        exp_steps = CFG["stage2_epochs"] * math.ceil(len(a) / CFG["global_batch"])  # H1: 전역 배치 8''')
rep('''        torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS, "seed": seed, "fold": k}, wf)
    t = time.time()''', '''        if IS_MAIN:  # H1
            torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS, "seed": seed, "fold": k}, wf)
    h1_barrier()  # H1
    if not IS_MAIN:  # H1: 예측·조각은 rank 0만
        h1_barrier()
        return None, None
    t = time.time()''')
rep('''        print(f"{name}: fold {k} 단독 BA {ba:.4f} (epoch {CFG['stage2_epochs']}) | 예측 {(time.time() - t) / 60:.2f}분 | 조각 {piece_file(k, seed)} | {elapsed()}", flush=True)
    return oof, tst''', '''        print(f"{name}: fold {k} 단독 BA {ba:.4f} (epoch {CFG['stage2_epochs']}) | 예측 {(time.time() - t) / 60:.2f}분 | 조각 {piece_file(k, seed)} | {elapsed()}", flush=True)
    h1_barrier()  # H1: rank 1은 조각이 써진 뒤 다음 fold로
    return oof, tst''')
rep('''            print(f"{name}: 저장된 가중치·조각 {pf.name}를 씁니다. fold {k} 단독 BA {balanced_accuracy_score(y[b], z['oof'].argmax(1)):.4f}", flush=True)''',
    '''            print(f"{name}: 저장된 가중치·조각 {pf.name}를 씁니다(앞 판 출력). fold {k} 단독 BA {balanced_accuracy_score(y[b], z['oof'].argmax(1)):.4f}", flush=True)''')

# 11. Stage 1 행 파일은 rank 0만
rep('    np.savez(WORK_DIR / STAGE1_ROWS_FILE, md5=md5s, label=yl)\n',
    '    if IS_MAIN:  # H1\n        np.savez(WORK_DIR / STAGE1_ROWS_FILE, md5=md5s, label=yl)\n')

# 12. 탐침: rank 몫(전역 8 / WORLD행)의 누적·checkpointing 후보, 상한 = GPU 전체 x 0.90, rank 0 한 장에서 재고 x 1.05
rep('PROBE_CANDIDATES = [("P1", 2, 4, True), ("P2", 4, 2, True), ("P3", 8, 1, True), ("P4", 1, 8, True)]  # (이름, 마이크로 배치, 누적, checkpointing)\n'
    'PROBE_TIE_ORDER = ["P2", "P3", "P1", "P4"]\nPROBE_MAX_GIB, PROBE_TIE = 10.0, 0.05',
    '# H1: (이름, 누적, checkpointing). 마이크로 배치 = ⌈(전역 8 / WORLD) / 누적⌉ (설계 3.2)\n'
    'PROBE_CANDIDATES = [("Q1", 1, True), ("Q2", 2, True), ("Q3", 2, False), ("Q4", 4, False), ("Q5", 1, False)]\n'
    'PROBE_TIE_ORDER = ["Q4", "Q3", "Q5", "Q1", "Q2"]\n'
    'PROBE_MAX_GIB, PROBE_TIE = (round(0.90 * torch.cuda.get_device_properties(0).total_memory / 2**30, 2) if torch.cuda.is_available() else 10.0), 0.05  # H1')
rep('''        return 3.0 * bs * accum / max(s_per_step, 1e-9), "학습 속도 x 3 (추정)"''',
    '''        return 3.0 * CFG["global_batch"] / max(s_per_step * WORLD, 1e-9), "학습 속도 x 3 ÷ rank 수 (추정, 예측은 rank 0만)"  # H1''')
rep('''    n2 = CFG["stage2_epochs"] * math.ceil(math.ceil(STAGE2_ROWS_EST / bs) / ac)''',
    '''    n2 = CFG["stage2_epochs"] * math.ceil(STAGE2_ROWS_EST / CFG["global_batch"])  # H1''')
rep('''def stage1_n_steps(n_rows, batch_size, accum):
    return CFG["stage1_epochs"] * math.ceil(math.ceil(n_rows / batch_size) / accum)''',
    '''def stage1_n_steps(n_rows, batch_size, accum):
    return CFG["stage1_epochs"] * math.ceil(n_rows / CFG["global_batch"])  # H1: 전역 배치 8 (마이크로·누적과 무관)''')
rep('''    return pick, f"{pick['name']} (가장 빠른 {best:.3f} s/스텝의 5% 안 후보 {[r['name'] for r in near]} 중 P2 → P3 → P1 → P4 순서상 처음)"''',
    '''    return pick, f"{pick['name']} (가장 빠른 {best:.3f} s/스텝의 5% 안 후보 {[r['name'] for r in near]} 중 {' → '.join(PROBE_TIE_ORDER)} 순서상 처음)"  # H1''')

NEW_PROBE_ONE = '''def _probe_one(model, tok, device, ids_list, starts, lengths, labels_t, w_t, name, bs, accum, r):
    """H1: rank 0 한 장에서 rank 몫(전역 8 / WORLD행)을 누적 accum개로 나눠 잼. 손실 식은 train_stage와 같음."""
    if CFG["h3_fake_oom"] and name in CFG["h3_fake_oom"]:  # CPU 점검 전용
        raise torch.cuda.OutOfMemoryError(f"(가짜) {name} OOM")
    params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(model.head.parameters()) + list(model.norms.parameters())
    head_ids = {id(p) for p in head_params}
    optim = torch.optim.AdamW([{"params": [p for p in params if id(p) not in head_ids], "lr": CFG["stage1_lr"]},
                               {"params": head_params, "lr": CFG["stage1_lr"] * CFG["head_lr_mult"]}], weight_decay=0.01)
    scaler = torch.amp.GradScaler(device.type, enabled=model.amp_dtype == torch.float16)
    GB = CFG["global_batch"]
    rpr = math.ceil(GB / WORLD)

    def micro(mb):
        ids, mask, pool = collate(ids_list, starts, mb, CFG["pad_id"], device)
        per_row = F.cross_entropy(model(ids, mask, pool), labels_t[mb].to(device), label_smoothing=0.05, reduction="none")
        wsum = per_row.sum() if w_t is None else (per_row * w_t[mb].to(device)).sum()
        scaler.scale(wsum / GB * WORLD).backward()

    model.train()
    probe_reset_peak(device)
    longest = np.argsort(-lengths, kind="stable")[:rpr]  # (1) 가장 긴 지문으로만 채운 rank 몫
    r["longest_tokens"] = int(lengths[longest].min())
    for _ in range(3):
        for mb in np.array_split(longest, accum):
            micro(mb)
    _probe_sync(device)
    r["peak_gib"] = probe_peak_gib(name, device)
    optim.zero_grad(set_to_none=True)
    batches = make_batches(lengths, GB, True, seed=CFG["seed"] + 1000)  # (2) 무작위 전역 배치의 rank 0 몫으로 갱신 20번
    times = []
    for i in range(20):
        _probe_sync(device)
        t = time.time()
        for mb in [m for m in np.array_split(np.array_split(np.asarray(batches[i % len(batches)]), WORLD)[0], accum) if len(m)]:
            micro(mb)
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optim)
        scaler.update()
        optim.zero_grad(set_to_none=True)
        _probe_sync(device)
        times.append(time.time() - t)
    r["s_per_step_rank"] = float(np.mean(times[3:]))
    r["s_per_step"] = r["s_per_step_rank"] * (CFG["h1_ddp_overhead"] if WORLD > 1 else 1.0)  # H1: 전역 갱신 추정 = rank 몫 x 1.05
    if CFG["h3_fake_s_per_step"] is not None and name in CFG["h3_fake_s_per_step"]:  # CPU 점검 전용
        r["s_per_step"] = float(CFG["h3_fake_s_per_step"][name])
    r["peak_all_gib"] = probe_peak_gib(name, device)


'''
replace_block("def _probe_one(model, tok, device, ids_list, starts, lengths, labels_t, w_t, name, bs, accum, r):", "def mem_probe(", NEW_PROBE_ONE)
rep('''    for name, bs, accum, ckpt in PROBE_CANDIDATES:
        r = dict(''', '''    for name, accum, ckpt in PROBE_CANDIDATES:  # H1
        bs = math.ceil(math.ceil(CFG["global_batch"] / WORLD) / accum)
        r = dict(''')
rep('''        t7 = dict(cap_set=CHECKS.get("T7", {}).get("cap_set", device.type != "cuda"), peak_le_10=pick["peak_gib"] <= PROBE_MAX_GIB)''',
    '''        t7 = dict(peak_le_max=pick["peak_gib"] <= PROBE_MAX_GIB)  # H1: 메모리 상한 없음, 탐침 상한 = GPU 전체 x 0.90''')
rep('''              f"= 전체 {est['total_h']:.2f}시간 (x 실측 비 {CFG.get('h3_speed_ratio', 1.0)} = {out['est_total_h_x_ratio']:.2f}시간) | Stage 1 시간 예산 {CFG['stage1_budget_h']}시간 | T7 메모리 상한 설정 {t7['cap_set']}, 고른 후보 최대 메모리 {pick['peak_gib']:.2f}GiB "''',
    '''              f"= 전체 {est['total_h']:.2f}시간 (x 실측 비 {CFG.get('h3_speed_ratio', 1.0)} = {out['est_total_h_x_ratio']:.2f}시간) | Stage 1 시간 예산 {CFG['stage1_budget_h']}시간 | rank {WORLD}개 | 고른 후보 최대 메모리 {pick['peak_gib']:.2f}GiB "''')
rep('''               rule=f"OOM 없고 최대 메모리 <= {PROBE_MAX_GIB}GiB 중 s/스텝 최소, {PROBE_TIE:.0%} 안 동률이면 P2 > P3 > P1 > P4, "''',
    '''               rule=f"OOM 없고 최대 메모리 <= {PROBE_MAX_GIB}GiB 중 s/스텝 최소, {PROBE_TIE:.0%} 안 동률이면 {' > '.join(PROBE_TIE_ORDER)}, "  # H1''')
rep('''               fake=bool(CFG["h3_fake_probe"] or CFG["h3_fake_oom"] or CFG["h3_fake_s_per_step"]))''',
    '''               fake=bool(CFG["h3_fake_probe"] or CFG["h3_fake_oom"] or CFG["h3_fake_s_per_step"]), world=WORLD, global_batch=CFG["global_batch"])  # H1''')

# 13. run_stage1: 탐침은 rank 0만, 곡선 발산 규칙, 상태값
rep('''    if (WORK_DIR / STAGE1_CKPT).exists():
        assert apply_probe(find_saved(PROBE_FILE), model), "이어 하기에는 첫 실행의 probe.json이 필요합니다(같은 배치 설정)."
    elif CFG["lora_mem_probe"]:
        if mem_probe(model, tok, device, texts, labels, lora_w) is None:
            print(f"STAGE1 시작 안 함: 탐침 멈춤 규칙(설계 3장, {'4.1-4(a)' if ARGS.stage == 'p0' else '6.1-4(a)'})")
            return False''', '''    if (WORK_DIR / STAGE1_CKPT).exists():
        assert apply_probe(find_saved(PROBE_FILE), model), "이어 하기에는 첫 실행의 probe.json이 필요합니다(같은 배치 설정)."
    elif CFG["lora_mem_probe"]:  # H1: 탐침은 rank 0 한 장, 나머지는 probe.json을 읽음
        _pk = (mem_probe(model, tok, device, texts, labels, lora_w) is not None) if IS_MAIN else True
        (_no,) = h1_any(not _pk)
        if _no:
            print("STAGE1 시작 안 함: 탐침 멈춤 규칙(설계 3장)")
            return False
        if not IS_MAIN:
            assert apply_probe(find_saved(PROBE_FILE), model), "rank 0의 probe.json을 읽지 못했습니다."''')
rep('''        if peak is not None:  # 예측 메모리는 학습 최대 메모리 기록에 넣지 않음
            torch.cuda.reset_peak_memory_stats()
''', '''        if peak is not None:  # 예측 메모리는 학습 최대 메모리 기록에 넣지 않음
            torch.cuda.reset_peak_memory_stats()
        return h1_curve_rule(step, n_steps)  # H1: 발산 멈춤 규칙 (설계 6장)
''')
rep('''        loss = F.cross_entropy(torch.from_numpy(logits).float(), torch.from_numpy(y[val_idx]).long()).item()''',
    '''        _bad0 = BAD_LOGITS.get("stage1_val", 0)  # H1: 이 점에서 0으로 바꾼 행 수
        loss = F.cross_entropy(torch.from_numpy(logits).float(), torch.from_numpy(y[val_idx]).long()).item()
        _j = round(step / n_steps * CFG["lora_stage1_eval_points"])
        if CFG["h1_fake_val_losses"] and str(_j) in CFG["h1_fake_val_losses"]:  # CPU 점검 전용
            loss = float(CFG["h1_fake_val_losses"][str(_j)])
        H1_CURVE_BAD[_j] = BAD_LOGITS.get("stage1_val", 0) - _bad0''')
rep('''    done = train_stage(model, tok, device, texts, labels, CFG["stage1_epochs"], CFG["stage1_lr"], CFG["stage1_budget_h"], "stage1",
                       weights=lora_w, ckpt_path=WORK_DIR / STAGE1_CKPT, eval_fn=stage1_val, frac=CFG["stage1_frac"])
    if not done:''', '''    done = train_stage(model, tok, device, texts, labels, CFG["stage1_epochs"], CFG["stage1_lr"], CFG["stage1_budget_h"], "stage1",
                       weights=lora_w, ckpt_path=WORK_DIR / STAGE1_CKPT, eval_fn=stage1_val, frac=CFG["stage1_frac"])
    if done in ("STOP", "DIVERGE"):  # H1: 커널 멈춤 시각 / 발산 (체크포인트 저장됨)
        return done
    if not done:''')
rep('''    torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS}, WORK_DIR / STAGE1_FILE)
    # H3m''', '''    if IS_MAIN:  # H1
        torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS}, WORK_DIR / STAGE1_FILE)
    h1_barrier()  # H1
    # H3m''')
rep('''def save_gpu_json(extra=None):
    info = dict(''', '''H1_CURVE_BAD = {}  # H1: 곡선 점 j -> 0으로 바꾼 행 수


def h1_curve_rule(step, n_steps):
    """H1 설계 6장 1~3 (rank 0): NaN·inf·비정상 로짓, 두 점 연속 오름, 50% 점 > 25% 점. 멈추면 "DIVERGE"."""
    P = CFG["lora_stage1_eval_points"]
    pts = {round(d["step"] / d["n_steps"] * P): d for d in stage1_val_points() if d["n_steps"] == n_steps}
    j = round(step / n_steps * P)
    l = {k: v["val_loss"] for k, v in pts.items()}
    why = None
    if not math.isfinite(l.get(j, float("nan"))) or H1_CURVE_BAD.get(j, 0) > 0:
        why = f"검증 손실 {l.get(j)} 또는 비정상 로짓 {H1_CURVE_BAD.get(j, 0)}행"
    elif j >= 3 and all(k in l for k in (j - 2, j - 1)) and l[j - 2] < l[j - 1] < l[j]:
        why = f"검증 손실 두 점 연속 오름 {l[j - 2]:.4f} < {l[j - 1]:.4f} < {l[j]:.4f}"
    elif j == P // 2 and (P // 4) in l and l[j] > l[P // 4]:
        why = f"50% 점 검증 손실 {l[j]:.4f} > 25% 점 {l[P // 4]:.4f}"
    print(f"[stage1-val] H1 발산 규칙 점 {j}/{P}: " + (f"멈춤 ({why})" if why else "통과 (H3m 비교는 기록만)"), flush=True)
    if why:
        H1_DIVERGE.update(point=j, reason=why)
        return "DIVERGE"
    return None


def save_gpu_json(extra=None):
    if not IS_MAIN:  # H1
        return
    info = dict(''')

# 14. fp16 넘침 점검 (설계 2.4) + 끝내기 도구: merge_pieces 앞에 넣음
rep('''def merge_pieces(seed):''', '''@torch.no_grad()
def h1_fp16_check(model, tok, device, pool_texts):
    """H1 설계 2.4 (rank 0, 학습 전). F1: nf4-fp16 순전파의 27층 은닉 상태 NaN·inf 수와 층별 최대 |h| (패딩 자리 뺌).
    F2: 같은 행을 nf4-bf16(compute dtype만 바꿈)으로 순전파해 깊이 7개 풀링 값의 상대 차이(기록만). 넘치면 False."""
    t = time.time()
    pt = np.asarray(pool_texts, dtype=object)
    longest = np.argsort(-np.array([len(x) for x in pt]), kind="stable")[:CFG["h1_fp16_rows"]]  # 글자 수로 가장 긴 행
    f0 = cv_folds[0][1]
    f0s = np.random.default_rng(CFG["seed"]).choice(f0, size=min(CFG["h1_fp16_rows"], len(f0)), replace=False)
    texts = [str(x) for x in pt[longest]] + [str(x) for x in train.text.values[f0s]]
    ids_list, starts = tokenize_all(tok, texts)
    n_layers = len(model.trunk.layers)
    hmax = np.zeros(n_layers + 1)
    nonfin = 0
    model.eval()
    l4 = [m for m in model.trunk.modules() if hasattr(m, "compute_dtype") and type(m).__name__ == "Linear4bit"]

    def run(dtype, record):
        nonlocal nonfin
        feats = []
        for i in range(0, len(texts), 8):
            b = list(range(i, min(i + 8, len(texts))))
            ids, mask, pool = collate(ids_list, starts, b, CFG["pad_id"], device)
            use = device.type == "cuda" or CFG["h1_cpu_amp"]
            with (torch.autocast(device.type, dtype=dtype) if use else nullcontext()):
                out = model.trunk(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
            mk = mask.unsqueeze(-1).bool()
            if record:
                for li, h in enumerate(out.hidden_states):
                    hv = h.float().masked_select(mk)
                    nonfin += int((~torch.isfinite(hv)).sum())
                    fin = hv[torch.isfinite(hv)]
                    if fin.numel():
                        hmax[li] = max(hmax[li], float(fin.abs().max()))
            m = pool.unsqueeze(-1).float()
            feats.append(torch.stack([(out.hidden_states[d].float() * m).sum(1) / m.sum(1).clamp(min=1) for d in model.depths], 1).cpu())
        return torch.cat(feats)

    f16 = run(torch.float16, True)
    for m in l4:
        m.compute_dtype = torch.bfloat16
    fbf = run(torch.bfloat16, False)
    for m in l4:
        m.compute_dtype = torch.float16
    rel = [float((f16[:, k] - fbf[:, k]).norm() / fbf[:, k].norm().clamp(min=1e-12)) for k in range(len(model.depths))]
    hm = float(hmax.max()) if CFG["h1_fake_hmax"] is None else float(CFG["h1_fake_hmax"])  # CPU 점검 전용 가짜 값
    ok = nonfin == 0 and hm < CFG["h1_fp16_hmax"]
    print(f"H1 F1 fp16 넘침 점검: {len(texts)}행(가장 긴 {len(longest)} + fold 0 {len(f0s)}), Linear4bit {len(l4)}개 | 은닉 상태 NaN·inf {nonfin}개 | "
          f"층별 최대 |h| " + " ".join(f"{li}:{v:.0f}" for li, v in enumerate(hmax)) + f" | 최대 {hm:.1f} (기준 < {CFG['h1_fp16_hmax']:.0f}) -> {ok}", flush=True)
    print(f"H1 F2 fp16 대 bf16 풀링 상대 차이 (깊이 {model.depths}): " + " ".join(f"{v:.4f}" for v in rel) + f" (기록만) | {time.time() - t:.0f}초", flush=True)
    CHECKS["H1_fp16"] = dict(rows=len(texts), nonfinite=nonfin, hmax_by_layer=[round(float(v), 2) for v in hmax], hmax=hm, rel_diff=rel,
                             n_linear4bit=len(l4), ok=bool(ok), sec=round(time.time() - t, 1))
    return bool(ok)


def h1_finish(status, line, **extra):
    """H1: 끝 상태를 h1_status.json에 쓰고(rank 0) 표시 줄을 찍은 뒤 모든 rank가 종료 코드 0으로 끝냄."""
    if IS_MAIN:
        RUN_STATS["total_min"] = round((time.time() - T0) / 60, 2)
        RUN_STATS["peak_rss_gb"] = peak_rss_gb()
        save_gpu_json()
        st = dict(status=status, time=time.strftime("%F %T"), minutes=round((time.time() - T0) / 60, 2), world=WORLD, **extra)
        STATUS_JSON.write_text(json.dumps(st, ensure_ascii=False, default=str))
        print(f"{line} | 상태 {status} | {elapsed()}", flush=True)
    h1_barrier()
    if WORLD > 1:
        dist.destroy_process_group()
    sys.stdout.flush()
    sys.exit(0)


def merge_pieces(seed):''')

# 15. 셀 19 (실행 순서) 교체
NEW_MAIN = '''# ==== 셀 19 ==== (H1: 데이터 병렬·커널 이어 하기 판)
if GPU_JSON.exists():  # 이어 하기면 앞 판의 T 점검·단계 기록을 이어 받음 (이번 실행 값이 덮어씀)
    _prev = json.loads(GPU_JSON.read_text())
    CHECKS.update(_prev.get("checks", {}))
    RUN_STATS.update(_prev.get("run", {}))
    TOK_STATS.update(_prev.get("tok", {}))
    RUN_STATS.setdefault("resumes", []).append(time.strftime("%F %T"))
    print(f"앞 판 기록을 이어 받음: {GPU_JSON} (점검 {sorted(CHECKS)}, 단계 {sorted(RUN_STATS)}) | 이어 한 시각 {time.strftime('%F %T')}", flush=True)
if STATUS_JSON.exists() and IS_MAIN:
    print(f"앞 판 상태: {STATUS_JSON.read_text()}", flush=True)
import transformers  # noqa: E402
VERSIONS = dict(torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__, pandas=pd.__version__)
try:
    import bitsandbytes, accelerate  # noqa: E401
    VERSIONS.update(bitsandbytes=bitsandbytes.__version__, accelerate=accelerate.__version__)
except ImportError:
    pass
base_dir = find_base_model()
device = pick_device()
run_lora = CFG["use_lora"] and base_dir is not None and (device.type == "cuda" or CFG["force_lora"])
print(f"device={device} (rank {RANK}/{WORLD}), base={base_dir}, LoRA 실행={run_lora} | 버전 {VERSIONS} | 멈춤 시각 "
      f"{time.strftime('%F %T', time.localtime(H1_STOP_AT)) if H1_STOP_AT else '없음'}")
assert run_lora, "GPU 또는 백본(NTL_BASE_MODEL)이 없습니다."
if device.type == "cuda":  # H1 T7: 메모리 상한 없음(T4 전체), 기록만
    total = torch.cuda.get_device_properties(device).total_memory
    free0, _ = torch.cuda.mem_get_info(device)
    print(f"T7 GPU {torch.cuda.get_device_name(device)} 전체 {total / 2**30:.2f}GiB, 빈 {free0 / 2**30:.2f}GiB, 메모리 상한 없음 | 탐침 상한 {PROBE_MAX_GIB}GiB | "
          f"capability {torch.cuda.get_device_capability(device)} | 보이는 GPU {torch.cuda.device_count()}개", flush=True)
    CHECKS["T7"] = dict(CHECKS.get("T7", {}), cap_set=False, total_gib=round(total / 2**30, 2), free_gib=round(free0 / 2**30, 2),
                        n_gpu=torch.cuda.device_count(), world=WORLD)

model, tok = build_classifier(base_dir, device)
_ps = h1_param_sum(model)  # H1: rank마다 LoRA·머리 초기값이 같아야 함 (설계 2.3)
if WORLD > 1:
    _all = [None] * WORLD
    dist.all_gather_object(_all, _ps)
    print(f"H1 rank별 학습 파라미터 합 {_all} -> 같음 {len(set(_all)) == 1}", flush=True)
    assert len(set(_all)) == 1, f"H1: rank마다 초기값이 다릅니다 {_all}"
_sep_len = len(tok(CFG["echo_sep"], add_special_tokens=False)["input_ids"]) if CFG["echo_input"] else 0
_ids, _st = tokenize_all(tok, train.text.values, tag="train")
t5 = dict(train_trunc0=TOK_STATS["train"]["truncated"] == 0, prefix_first=TOK_STATS["train"]["bos_first"],
          pool_mask_ok=pool_mask_check(_ids, _st, sep_len=_sep_len))
print(f"T5 train {len(train):,}행: 사본당 383토큰 넘어 잘린 지문 {TOK_STATS['train']['truncated']}개 | 첫 토큰 {CFG['bos_id']} {t5['prefix_first']} | "
      f"풀링 마스크에 접두·패딩 없음, 두 번째 사본만 {t5['pool_mask_ok']} -> {all(t5.values())}", flush=True)
CHECKS["T5"] = dict(t5, prefix_inside_train=TOK_STATS["train"]["prefix_inside_tokens"], ok=all(t5.values()))
assert all(t5.values()), f"T5 실패: {t5}"
del _ids, _st

stage1_saved = stage1_source()
if stage1_saved is not None:
    print("저장된 Stage 1 가중치를 사용합니다(앞 판 출력):", stage1_saved)
    load_lora(model, stage1_saved)
    assert apply_probe(probe_source(), model), "탐침이 고른 설정(probe.json)이 없습니다."
else:
    lora_pool, lora_w = lora_stage1_pool()
    # H1 설계 2.4: fp16 넘침 점검은 첫 판(체크포인트 없음)에서 한 번, rank 0만
    if CFG["h1_fp16_check"] and not (WORK_DIR / STAGE1_CKPT).exists() and "H1_fp16" not in CHECKS:
        _f_ok = h1_fp16_check(model, tok, device, lora_pool.text.values) if IS_MAIN else True
        (_f_bad,) = h1_any(not _f_ok)
        if _f_bad:
            h1_finish("fp16", "== H1 FP16 STOP == 은닉 상태 NaN·inf 또는 최대 |h| 기준 넘음 (설계 2.4)", hmax=CHECKS.get("H1_fp16", {}).get("hmax"))
    lp_ids, _ = tokenize_all(tok, lora_pool.text.values, tag="stage1_data")
    CHECKS["T5"]["stage1_truncated"] = TOK_STATS["stage1_data"]["truncated"]
    CHECKS["T5"]["stage1_prefix_first"] = TOK_STATS["stage1_data"]["bos_first"]
    print(f"T5 Stage 1 데이터 {len(lora_pool):,}행: 잘린 지문 {TOK_STATS['stage1_data']['truncated']}개 (기록만)", flush=True)
    del lp_ids
    save_gpu_json()
    r1 = run_stage1(model, tok, device, lora_pool, lora_w)
    del lora_pool, lora_w
    gc.collect()
    if r1 == "STOP":
        st = RUN_STATS.get("stage1", {})
        h1_finish("stop", f"== H1 STOP == Stage 1 체크포인트 저장 뒤 멈춤 ({st.get('step')}/{st.get('n_steps')}스텝)", phase="stage1",
                  step=st.get("step"), n_steps=st.get("n_steps"))
    if r1 == "DIVERGE":
        st = RUN_STATS.get("stage1", {})
        h1_finish("diverge", f"== H1 CURVE STOP == 발산 점 {H1_DIVERGE.get('point')}: {H1_DIVERGE.get('reason')}", phase="stage1",
                  step=st.get("step"), n_steps=st.get("n_steps"), **H1_DIVERGE)
    if r1 is not True:
        save_gpu_json()
        print(f"{FAIL_MARK} LoRA 학습을 마치지 못했습니다(시간 예산 또는 탐침 멈춤). | {elapsed()}", flush=True)
        sys.exit(1)
save_gpu_json()
if device.type == "cuda":
    torch.cuda.empty_cache()
pool = None
TOK_CACHE.clear()
gc.collect()
stage1_state = {k: v.clone() for k, v in trainable_state(model).items()}
curve = stage1_val_points()
print("Stage 1 곡선 (fold 0 540행): " + " | ".join(f"{d['frac_point']:.1%} BA {d['val_ba']:.4f} 손실 {d['val_loss']:.4f}" for d in curve), flush=True)

seed = CFG["lora_stage2_seeds"][0]
for k in CFG["lora_fold_subset"]:
    if not (WORK_DIR / piece_file(k, seed)).exists():  # H1 설계 2.5: 남은 시간이 적으면 새 fold를 시작하지 않음
        _left = (H1_STOP_AT - time.time()) / 3600 if H1_STOP_AT else float("inf")
        (_short,) = h1_any(IS_MAIN and _left < CFG["h1_stage2_min_left_h"])
        if _short:
            h1_finish("stop", f"== H1 STOP == Stage 2 fold {k} 앞에서 멈춤 (남은 {_left:.2f}시간 < {CFG['h1_stage2_min_left_h']}시간)", phase="stage2", next_fold=k)
    stage2_fold(model, tok, device, k, seed, stage1_state, want_test=CFG["lora_test"] == "folds")
    save_gpu_json()
if IS_MAIN:
    oof, fold_of, piece_tests = merge_pieces(seed)
    test_m = np.mean([piece_tests[k] for k in range(CFG["n_folds"])], axis=0).astype(np.float32)
    print(f"테스트 로짓: fold 모델 {CFG['n_folds']}개 평균 (시드 {seed}), {test_m.shape}")
    check_t8(dict(oof=oof, test=test_m))
    np.savez(MAIN_OOF, oof=oof, test=test_m, y=y, fold=fold_of, ids=train.id.astype(str).values.astype("U"),
             test_ids=test.id.astype(str).values.astype("U"), labels=np.array(LABELS, dtype="U"))
    RUN_STATS.setdefault("ba", {})["oof"] = balanced_accuracy_score(y, oof.argmax(1))
    RUN_STATS["ba"]["oof_folds"] = [balanced_accuracy_score(y[b], oof[b].argmax(1)) for _, b in cv_folds]
    print(f"합친 OOF BA {RUN_STATS['ba']['oof']:.4f} | fold별 " + " ".join(f"{v:.4f}" for v in RUN_STATS["ba"]["oof_folds"])
          + f" | 저장: {MAIN_OOF} md5 {md5_file(MAIN_OOF)}")
    print(f"OOF fold = oof_v4 fold {bool((fold_of == FOLD_OF).all())}, ids = oof_v10 ids "
          f"{bool((train.id.astype(str).values == _v10['ids'].astype(str)).all())}, y = oof_v10 y {bool((y == _v10['y']).all())}, "
          f"labels = oof_v4 labels {list(_v4['labels']) == LABELS}", flush=True)
    print("T 요약: " + " | ".join(f"{k} {v.get('ok', all(x.get('ok', True) for x in v.values() if isinstance(x, dict)))}"
                                 for k, v in sorted(CHECKS.items()) if isinstance(v, dict)), flush=True)
del model
gc.collect()
h1_finish("done", DONE_MARK, oof_ba=RUN_STATS.get("ba", {}).get("oof"))
'''
i = s.index("# ==== 셀 19 ====")
s = s[:i] + NEW_MAIN

ast.parse(s)
open(dst, "w", encoding="utf-8").write(s)
print(f"만듦: {dst} (원본 md5 {SRC_MD5}, 사본 md5 {hashlib.md5(s.encode()).hexdigest()}, {s.count(chr(10))}줄)")
