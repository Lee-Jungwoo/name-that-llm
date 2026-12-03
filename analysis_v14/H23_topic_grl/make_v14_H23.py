"""name_that_llm_v11_H4.ipynb -> name_that_llm_v14_H23_train.ipynb (실험 14-H23: DeBERTa Stage 1b에 GRL 주제 헤드).

설계: analysis_v14/H23_topic_grl/design.md 4장. H4 노트북(md5 aeb225d1d56138d4ad50e2893922c05a, 읽기만)에서 바뀌는 것
(새 키를 기본값 deb_topic_grl=False로 두면 H4와 같은 학습 경로):
1. CFG(셀 8): deb_file_tag "v14h23", deb_val_points [6, 10](Stage 1b 검증 6점), 새 키 deb_topic_grl(True), deb_topic_file,
   deb_topic_k 64, deb_topic_hidden 256, deb_topic_lambda 0.1, deb_topic_lambda_end 0.5, deb_topic_log_every 288,
   deb_run_folds(None), deb_stop_steps(None, smoke 전용), deb_dump_grad(None, smoke 전용).
2. 데이터 셀(셀 10): 풀에서 id 열도 읽음(주제 군집을 id로 붙이려고). 행·순서는 그대로.
3. 4-2 함수 셀(셀 21):
   - GradReverse(순전파 그대로, 역전파 −λ×), topic_lambda(step < warmup 0 → ceil(n_steps × 0.5)까지 선형 → 0.1), deb_dist().
   - DebertaClassifier: n_topics > 0이면 topic_head = Linear(1024→256) → GELU → Dropout(0.1) → Linear(256→64)를 라벨 헤드와 같은 z
     (마스크 평균, dropout 전) 위 GRL 뒤에 붙임. forward(..., with_topic=True)일 때만 (라벨 로짓, 주제 로짓).
   - deb_train_stage(..., topics=None): 주제 CE(가중치·smoothing 없음) 더함, 주제 헤드는 라벨 헤드 lr 무리, clip은 H4와 같은 묶음
     (본체 + 라벨 헤드)과 주제 헤드를 따로 1.0. 288스텝마다 라벨 손실·주제 손실·주제 정확도·λ·overflow·건너뜀 기록.
     torch.distributed가 켜져 있으면 DDP: 한 갱신의 마이크로 배치(8행 × accum 2)를 rank마다 하나씩(같은 16행 묶음 순서, seed 43),
     손실 × world / accum으로 backward → DDP 평균 = 한 프로세스 누적과 같음. 마지막 갱신(마이크로 배치 1개)은 rank 1이 0 손실로 참여.
     검증·곡선·체크포인트는 rank 0만(DDP일 때 체크포인트 없음).
     루프는 '갱신 묶음' 단위로 다시 썼고, 한 프로세스에서는 H4와 같은 순서·같은 손실 정규화입니다.
   - save_deb: 주제 헤드 키를 빼고 저장(H4 형식 그대로 → Stage 2·H4 코드가 그대로 읽음). save_topic_head: 주제 헤드만.
     load_deb: 모델에 주제 헤드가 있으면 그 키만 빠져도 됨(다른 키는 strict).
   - deb_stage1_pool: deb_topic_grl이면 deb_topic_file(입력 폴더 또는 WORK_DIR)을 id로 붙여 c64 열(빠진 행 0이어야 함).
   - deb_make_stage1: 4-2 실행 셀의 Stage 1(b) 부분(시작 가중치 읽기 → Stage 1b → 저장)을 함수로 옮김(DDP 학습 스크립트도 부름).
   - deb_cv: deb_run_folds가 있으면 그 fold만 학습하고 부분 파일만 남김(OOF 파일·전체 모델 없음).
4. 4-2 실행 셀(셀 22): Stage 1(b) 부분을 deb_make_stage1 호출로, 학습 가능 점검에 시작 가중치·Stage 1 파일도 넣음,
   deb_run_folds면 끝 BA를 그 fold만 출력.
머리말(셀 0)에 v14-H23 문단을 넣습니다. 끝에 H4 노트북과의 코드 셀 줄 단위 diff를 출력합니다.

사용: .venv/bin/python analysis_v14/H23_topic_grl/make_v14_H23.py [--quiet]
"""
import ast, difflib, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "name_that_llm_v11_H4.ipynb"
DST = ROOT / "name_that_llm_v14_H23_train.ipynb"
SRC_MD5 = "aeb225d1d56138d4ad50e2893922c05a"
QUIET = "--quiet" in sys.argv

got = hashlib.md5(SRC.read_bytes()).hexdigest()
assert got == SRC_MD5, f"{SRC.name} md5 {got} (기대 {SRC_MD5})"
src = json.load(open(SRC, encoding="utf-8"))
nb = json.loads(json.dumps(src))
cells = nb["cells"]


def get(i):
    return "".join(cells[i]["source"])


def put(i, text):
    cells[i]["source"] = text.splitlines(keepends=True)


def sub(i, old, new, count=1):
    s = get(i)
    assert s.count(old) == count, (i, old[:70], s.count(old))
    put(i, s.replace(old, new))


def between(i, start, end):
    """셀 i에서 start로 시작해 end 바로 앞까지의 문자열 (둘 다 정확히 한 번)."""
    s = get(i)
    assert s.count(start) == 1 and s.count(end) == 1, (i, start[:50], end[:50])
    a = s.index(start)
    b = s.index(end, a)
    return s[a:b]


assert get(0).startswith("> **v11-H4")
assert get(8).startswith("import gc, glob, json")
assert get(10).startswith("COMP = locate_competition_dir()")
assert get(21).startswith("# v11-H4: 파일 이름을 deb_file_tag로")
assert get(22).startswith("deb_oof, deb_test = None, None")

# ------------------------------------------------------------------ 0. 머리말
put(0, """> **v14-H23 학습 노트북 · v11-H4 + DeBERTa Stage 1b에 주제 적대 헤드(gradient reversal)** · 학습 전
>
> v11-H4 노트북에서 **DeBERTa Stage 1b의 학습 목적 하나**를 바꾼 학습용 노트북입니다(`analysis_v14/H23_topic_grl/design.md`). Stage 1b에서 라벨 헤드와 같은 풀링 벡터 위에 **주제 군집(64개)을 맞히는 헤드**를 gradient reversal(GRL) 뒤에 붙입니다. 주제 헤드는 주제를 맞히도록 배우고, 인코더는 −λ × 기울기를 받아 주제 정보를 덜 담게 됩니다. λ는 warmup(721스텝)까지 0, 스텝 7,218까지 0.1로 선형, 그 뒤 0.1입니다. 주제 군집은 MiniLM 문장 임베딩의 프롬프트 묶음 평균을 KMeans로 묶은 것입니다(`topic_build.py`, `pool_topic.parquet`).
>
> - `deb_topic_grl`이 False면 v11-H4와 같은 학습 경로입니다. 데이터(230,950행), 시작 가중치(v10 Stage 1), lr·일정·배치 순서(seed 43)·정밀도, Stage 2는 그대로입니다.
> - Stage 1 가중치 파일에는 주제 헤드를 넣지 않습니다(H4 형식 그대로). 주제 헤드는 `ntl_deb_v14h23_topichead.pt`에 따로 저장합니다.
> - `torch.distributed`가 켜져 있으면(Kaggle T4 2대, `torchrun`) 같은 16행 묶음을 두 GPU에 8행씩 나눠 기울기를 평균합니다.
> - 노트북을 만든 스크립트는 `analysis_v14/H23_topic_grl/make_v14_H23.py`, DDP 학습 스크립트는 `analysis_v14/H23_topic_grl/h23_train.py`입니다.

아래는 v11-H4 노트북의 머리말입니다.

""" + get(0))

# ------------------------------------------------------------------ 1. CFG
sub(8, '''    deb_file_tag="v11h4",        # v11-H4: 파일 이름 ntl_deb_<tag>_*, 곡선 deb_curve_<tag>.csv (v10은 ntl_deb_v10_*). 대조군 C0는 "v11c0"''',
    '''    deb_file_tag="v14h23",       # v14-H23: 파일 이름 ntl_deb_<tag>_*, 곡선 deb_curve_<tag>.csv (v11-H4는 "v11h4"). 대조 H23r은 "v14h23r"''')
sub(8, '''    deb_skip_full=False,         # v11-H4: True면 fold OOF만 만들고 전체 학습 모델을 건너뜀(C0)''',
    '''    deb_skip_full=False,         # v11-H4: True면 fold OOF만 만들고 전체 학습 모델을 건너뜀(C0)
    deb_topic_grl=True,          # v14-H23: Stage 1b에 GRL 주제 헤드. False면 v11-H4와 같은 학습 경로
    deb_topic_file="pool_topic.parquet",  # v14-H23: 풀 id -> c64 (topic_build.py). 입력 폴더 또는 WORK_DIR에서 찾음
    deb_topic_k=64, deb_topic_hidden=256,  # v14-H23: 주제 군집 수, 주제 헤드 은닉 크기
    deb_topic_lambda=0.1,        # v14-H23: λ 최댓값 (고정)
    deb_topic_lambda_end=0.5,    # v14-H23: λ가 warmup 끝(0)에서 ceil(스텝 x 이 값)까지 선형으로 오르고 그 뒤 고정
    deb_topic_log_every=288,     # v14-H23: 라벨 손실·주제 손실·주제 정확도·λ 기록 간격(스텝)
    deb_run_folds=None,          # v14-H23: Stage 2에서 이 fold만 학습(예 [0]). None이면 전부. 지정하면 OOF 파일·전체 모델은 만들지 않음
    deb_stop_steps=None,         # v14-H23 smoke 전용: 이 스텝 수에서 멈추고 그때 가중치를 저장
    deb_dump_grad=None,          # v14-H23 smoke 전용: 첫 갱신의 (unscale 뒤, clip 전) 기울기를 이 경로에 저장(rank 0)''')
sub(8, '''    deb_val_points=[30, 10],     # v10: 학습 중 검증 손실을 재는 횟수 [Stage 1, Stage 2 fold]. Stage 1은 train 전체, fold는 그 fold의 검증 지문''',
    '''    deb_val_points=[6, 10],      # v10: 학습 중 검증 손실을 재는 횟수 [Stage 1, Stage 2 fold]. Stage 1은 train 전체, fold는 그 fold의 검증 지문. v14-H23: Stage 1b 6점(H4 30)''')

# ------------------------------------------------------------------ 2. 데이터 셀: id 열
sub(10, '''    pool_cols = ["text", "model", "match_weight"] + [c for c in ["prompt_group"] if c in pq.ParquetFile(pool_path).schema_arrow.names]''',
    '''    pool_cols = ["text", "model", "match_weight"] + [c for c in ["prompt_group", "id"] if c in pq.ParquetFile(pool_path).schema_arrow.names]  # v14-H23: id (주제 군집을 붙임)''')

# ------------------------------------------------------------------ 3. 4-2 함수 셀
sub(21, '''DEB_BASE_DIR = "ntl_deb_base"  # 토크나이저와 config만 (가중치 없음)
''', '''DEB_BASE_DIR = "ntl_deb_base"  # 토크나이저와 config만 (가중치 없음)
DEB_TOPICHEAD_FILE, DEB_TOPIC_LOG = f"ntl_deb_{_T}_topichead.pt", f"deb_topic_{_T}.csv"  # v14-H23: 주제 헤드만, 주제 기록


def deb_dist():
    """v14-H23: (rank, world). torch.distributed가 초기화돼 있지 않으면 (0, 1)."""
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


class GradReverse(torch.autograd.Function):
    """v14-H23: gradient reversal. 순전파는 그대로, 역전파는 -λ × 기울기."""

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = float(lam)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def topic_lambda(step, warmup, n_steps):
    """v14-H23 λ 일정: step < warmup이면 0, warmup(0) -> ceil(n_steps x deb_topic_lambda_end)(λ_max) 선형, 그 뒤 λ_max."""
    lam, mid = CFG["deb_topic_lambda"], int(math.ceil(n_steps * CFG["deb_topic_lambda_end"]))
    if step < warmup:
        return 0.0
    return lam * min(1.0, (step - warmup) / max(1, mid - warmup))
''')

sub(21, '''class DebertaClassifier(nn.Module):
    def __init__(self, backbone, n_classes, pooling, amp_dtype):
        super().__init__()
        self.backbone, self.pooling, self.amp_dtype = backbone, pooling, amp_dtype
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(backbone.config.hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):''', '''class DebertaClassifier(nn.Module):
    def __init__(self, backbone, n_classes, pooling, amp_dtype, n_topics=0, topic_hidden=256):
        super().__init__()
        self.backbone, self.pooling, self.amp_dtype = backbone, pooling, amp_dtype
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(backbone.config.hidden_size, n_classes)
        self.has_topic, self.grl_lambda = bool(n_topics), 0.0
        if n_topics:  # v14-H23: 주제 헤드. 라벨 헤드와 같은 z(dropout 전) -> GRL -> MLP
            with torch.random.fork_rng(devices=[]):  # 초기값을 seed로 고정(프로세스·rank마다 같게). 전역 난수 상태는 그대로 둠
                torch.manual_seed(CFG["seed"] + 23)
                self.topic_head = nn.Sequential(nn.Linear(backbone.config.hidden_size, topic_hidden), nn.GELU(), nn.Dropout(0.1),
                                                nn.Linear(topic_hidden, n_topics))

    def forward(self, input_ids, attention_mask, with_topic=False):''')
sub(21, '''            z = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(self.drop(z))
''', '''            z = (h * m).sum(1) / m.sum(1).clamp(min=1)
        out = self.head(self.drop(z))
        if with_topic:  # v14-H23: (라벨 로짓, 주제 로짓). 주제 쪽 역전파는 -λ x
            return out, self.topic_head(GradReverse.apply(z, self.grl_lambda))
        return out
''')
sub(21, '''    if CFG["deb_grad_ckpt"]:
        backbone.gradient_checkpointing_enable()
''', '''    if CFG["deb_grad_ckpt"]:
        if deb_dist()[1] > 1:  # v14-H23: DDP에서는 비재진입 checkpoint (값은 같음)
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            backbone.gradient_checkpointing_enable()
''')
sub(21, '''    model = DebertaClassifier(backbone, K, CFG["deb_pooling"], amp).to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"DeBERTa: {base_dir} | 파라미터 {n:,}개 (전부 학습) | 연산 정밀도 {amp or torch.float32} | 풀링 {CFG['deb_pooling']}")''',
    '''    model = DebertaClassifier(backbone, K, CFG["deb_pooling"], amp, n_topics=CFG["deb_topic_k"] if CFG["deb_topic_grl"] else 0,
                              topic_hidden=CFG["deb_topic_hidden"]).to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"DeBERTa: {base_dir} | 파라미터 {n:,}개 (전부 학습) | 연산 정밀도 {amp or torch.float32} | 풀링 {CFG['deb_pooling']}"
          + (f" | 주제 헤드 {CFG['deb_topic_k']}개 (은닉 {CFG['deb_topic_hidden']}, λ {CFG['deb_topic_lambda']})" if model.has_topic else ""))''')

# deb_train_stage 전체 교체
OLD_TRAIN = between(21, "def deb_train_stage(", "@torch.no_grad()\ndef deb_predict(")
NEW_TRAIN = '''def deb_train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None, val=None,
                    val_points=10, warmup_frac=None, seed_offset=0, topics=None):
    """한 단계를 학습합니다. 끝까지 학습하면 True, 시간 예산이나 NTL_STOP_AT에 걸려 멈추면 False를 돌려줍니다.
    v10: weights = 행마다 손실 가중치(None이면 모두 1). ckpt_path를 주면 CFG["deb_stage1_ckpt_min"]분마다(그리고 멈출 때) 저장하고,
    파일이 있으면 이어 합니다. val = (지문, 라벨)이면 val_points번 검증 손실을 재서 WORK_DIR/DEB_CURVE_FILE에 씁니다.
    v11-H4: warmup_frac(None이면 CFG["deb_warmup"]), 배치 순서 seed = CFG["seed"] + seed_offset + epoch.
    v14-H23: topics(행마다 주제 군집 번호)를 주면 GRL 주제 헤드를 함께 학습합니다. 손실 = 라벨 손실 + 주제 CE(가중치·smoothing 없음,
    행 평균), 인코더는 주제 쪽에서 -λ x 기울기(λ = topic_lambda). 주제 헤드는 라벨 헤드 lr 무리, clip은 H4와 같은 묶음(본체 + 라벨 헤드)과
    주제 헤드를 따로 1.0. 루프는 '갱신 묶음'(마이크로 배치 accum개) 단위입니다. torch.distributed가 켜져 있으면(DDP) 묶음 안 마이크로
    배치를 rank마다 나누고(rank r = r, r + world, ...) 손실 x world / accum으로 backward해 DDP 평균 = 한 프로세스 누적이 됩니다.
    마이크로 배치가 없는 rank(마지막 갱신)는 0 손실로 참여합니다. 검증·곡선·체크포인트는 rank 0만(DDP면 체크포인트 없음)."""
    import contextlib
    rank, world = deb_dist()
    has_topic = topics is not None
    if has_topic:
        assert model.has_topic, "topics를 주려면 deb_topic_grl=True로 만든 모델이어야 합니다."
    topic_params = list(model.topic_head.parameters()) if has_topic else []
    head_params = list(model.head.parameters()) + topic_params
    head_ids = {id(p) for p in head_params}
    body_params = [p for p in model.parameters() if id(p) not in head_ids]
    optim = torch.optim.AdamW([{"params": body_params, "lr": lr},
                               {"params": head_params, "lr": lr * CFG["deb_head_lr_mult"]}], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=model.amp_dtype == torch.float16)
    ids_list = deb_tokenize(tok, texts)
    lengths = np.array([len(s) for s in ids_list])
    bs, accum = CFG["deb_batch_size"], CFG["deb_grad_accum"]
    assert accum % world == 0, f"deb_grad_accum {accum}이 DDP world {world}로 나누어떨어지지 않습니다."
    n_steps = epochs * math.ceil(math.ceil(len(texts) / bs) / accum)  # 가중치 갱신 횟수
    warmup = max(1, int(n_steps * (CFG["deb_warmup"] if warmup_frac is None else warmup_frac)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / n_steps))))
    labels = torch.tensor(np.asarray(labels), dtype=torch.long)
    if weights is not None:
        weights = torch.tensor(np.asarray(weights, dtype=np.float32))
        assert len(weights) == len(labels)
    if has_topic:
        topics = torch.tensor(np.asarray(topics), dtype=torch.long)
        assert len(topics) == len(labels)
        topic_ids = {id(p) for p in topic_params}
        clip_main = [p for p in model.parameters() if id(p) not in topic_ids]
    net = model
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        net = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
    val_ids, val_y = (deb_tokenize(tok, val[0]), np.asarray(val[1])) if val is not None else (None, None)
    val_every = max(1, n_steps // max(1, val_points))
    print(f"[{name}] 행 {len(texts):,}개 | 스텝 {n_steps} (epoch {epochs}, 실효 배치 {bs * accum}) | warmup {warmup} | "
          f"최대 lr 본체 {lr:g} / 헤드 {lr * CFG['deb_head_lr_mult']:g} | 배치 seed {CFG['seed'] + seed_offset}(+epoch)", flush=True)
    if has_topic or world > 1:
        print(f"[{name}] v14-H23: 주제 헤드 {'있음' if has_topic else '없음'}"
              + (f" (군집 {int(topics.max()) + 1}개, λ 최대 {CFG['deb_topic_lambda']}, λ 0 -> 최대 스텝 {warmup} -> "
                 f"{int(math.ceil(n_steps * CFG['deb_topic_lambda_end']))})" if has_topic else "")
              + f" | DDP world {world} (rank {rank}, 마이크로 배치 {bs}행 x rank당 {accum // world}개)", flush=True)
    curve = WORK_DIR / DEB_CURVE_FILE
    tlog = WORK_DIR / DEB_TOPIC_LOG
    start, step, skipped, overflow, running = time.time(), 0, 0, 0, 0.0
    resume_epoch, resume_bi = 0, 0
    use_ckpt = ckpt_path is not None and CFG["deb_stage1_ckpt_min"] > 0 and world == 1
    stop_at = float(os.environ.get("NTL_STOP_AT", "inf"))
    tsum = torch.zeros(5, dtype=torch.float64)  # v14-H23: 라벨 손실 합, 주제 손실 합, 마이크로 배치 수, 주제 정답 수, 주제 행 수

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
        if rank == 0:
            if val is None:
                log_curve()
            else:
                vl, vb = deb_val_loss(model, tok, device, val_ids, val_y)
                model.train()
                log_curve(vl, vb)
                print(f"[{name}] val {step}/{n_steps}: loss {vl:.4f}, BA {vb:.4f} (train loss {running:.3f}) | {(time.time() - start) / 60:.1f}분", flush=True)
        if world > 1:
            torch.distributed.barrier()

    def topic_log(lam):
        """v14-H23: 지난 기록 뒤 라벨 손실·주제 손실 평균, 주제 헤드 학습 정확도(모든 rank 합), λ, overflow, 건너뜀."""
        nonlocal tsum
        t = tsum.clone()
        if world > 1:
            t = t.to(device)
            torch.distributed.all_reduce(t)
            t = t.cpu()
        tsum.zero_()
        if rank != 0:
            return
        n_mb, n_rows = max(1.0, float(t[2])), max(1.0, float(t[4]))
        new = not tlog.exists()
        with open(tlog, "a") as f:
            if new:
                f.write("stage,step,n_steps,label_loss,topic_loss,topic_acc,lam,overflow,skipped,minutes\\n")
            f.write(f"{name},{step},{n_steps},{t[0] / n_mb:.5f},{t[1] / n_mb:.5f},{t[3] / n_rows:.5f},{lam:.5f},{overflow},{skipped},"
                    f"{(time.time() - start) / 60:.2f}\\n")
        print(f"[{name}] 주제 {step}/{n_steps}: 라벨 손실 {t[0] / n_mb:.4f} | 주제 손실 {t[1] / n_mb:.4f} | 주제 헤드 학습 정확도 {t[3] / n_rows:.4f} "
              f"| λ {lam:.4f} | fp16 overflow {overflow}, 건너뜀 {skipped} | {(time.time() - start) / 60:.1f}분", flush=True)

    def stop_now():
        why = None
        if time.time() - start > budget_h * 3600:
            why = "시간 예산"
        elif time.time() > stop_at:
            why = "NTL_STOP_AT"
        elif CFG["deb_stop_steps"] is not None and step >= CFG["deb_stop_steps"]:
            why = "deb_stop_steps"
        if world > 1:  # 모든 rank가 같은 자리에서 멈추도록 rank 0의 판단을 따름
            flag = torch.tensor([0 if why is None else 1 + ["시간 예산", "NTL_STOP_AT", "deb_stop_steps"].index(why)], device=device)
            torch.distributed.broadcast(flag, 0)
            why = None if int(flag) == 0 else ["시간 예산", "NTL_STOP_AT", "deb_stop_steps"][int(flag) - 1]
        return why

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
    mid = int(math.ceil(n_steps * CFG["deb_topic_lambda_end"]))
    optim.zero_grad(set_to_none=True)
    for epoch in range(resume_epoch, epochs):
        batches = make_batches(lengths, bs, True, seed=CFG["seed"] + seed_offset + epoch)
        for g0 in range(0, len(batches), accum):  # 갱신 묶음 하나 = 마이크로 배치 batches[g0:g0 + accum]
            if epoch == resume_epoch and g0 < resume_bi:
                continue
            why = stop_now()
            if why is not None:
                # 누적 경계에서만 멈춥니다(gradient가 비어 있을 때). 체크포인트는 마이크로 배치 g0부터 이어 하도록 저장합니다.
                if use_ckpt:
                    save_ckpt(epoch, g0)
                    print(f"[{name}] {why} 도달: {step}/{n_steps} 스텝에서 체크포인트를 저장하고 멈춤 | {(time.time() - start) / 60:.1f}분", flush=True)
                else:
                    print(f"[{name}] {why} 도달, {step}/{n_steps} 스텝에서 중단 | {(time.time() - start) / 60:.1f}분", flush=True)
                model.eval()
                return False
            lam = topic_lambda(step, warmup, n_steps) if has_topic else 0.0
            model.grl_lambda = lam
            if has_topic and step in (0, warmup - 1, warmup, mid, n_steps - 1):
                print(f"[{name}] λ 점검: 스텝 {step} λ {lam:.6f}", flush=True)
            group = batches[g0:g0 + accum]
            mine = group[rank::world]
            dummy = not mine  # 이 rank에 마이크로 배치가 없음(마지막 갱신): 0 손실로 DDP에 참여
            if dummy:
                mine = group[:1]
            for j, batch in enumerate(mine):
                sync_ctx = net.no_sync() if world > 1 and j < len(mine) - 1 else contextlib.nullcontext()
                with sync_ctx:
                    ids, mask = deb_collate(ids_list, batch, tok.pad_token_id, device)
                    if has_topic:
                        out, tout = net(ids, mask, with_topic=True)
                    else:
                        out = net(ids, mask)
                    if weights is None:
                        loss = F.cross_entropy(out, labels[batch].to(device), label_smoothing=0.05)
                    else:  # 가중치 평균이 1이므로 배치 크기로만 나눕니다(LoRA v9와 같음).
                        per_row = F.cross_entropy(out, labels[batch].to(device), label_smoothing=0.05, reduction="none")
                        loss = (per_row * weights[batch].to(device)).mean()
                    total = loss
                    if has_topic:
                        tb = topics[batch].to(device)
                        tloss = F.cross_entropy(tout, tb)
                        total = loss + tloss
                    if dummy:
                        total = total * 0.0
                    if torch.isfinite(total):
                        scaler.scale(total * (world / accum)).backward()
                        if not dummy:
                            running = 0.98 * running + 0.02 * loss.item() if running else loss.item()
                            if has_topic:
                                tsum += torch.tensor([loss.item(), tloss.item(), 1.0, float((tout.argmax(1) == tb).sum()), float(len(batch))],
                                                     dtype=torch.float64)
                    else:
                        skipped += 1
                        if world > 1:  # DDP는 모든 rank가 backward해야 하므로 0 기울기로 참여(한 프로세스의 '건너뜀'과 같은 몫)
                            scaler.scale(sum(p.sum() for p in model.parameters() if p.requires_grad) * 0.0).backward()
            scaler.unscale_(optim)
            if CFG["deb_dump_grad"] and step == 0 and rank == 0:  # smoke 전용: 첫 갱신 기울기(unscale 뒤, clip 전)
                torch.save({n: p.grad.detach().float().cpu().clone() for n, p in model.named_parameters() if p.grad is not None},
                           CFG["deb_dump_grad"])
            if has_topic:
                torch.nn.utils.clip_grad_norm_(clip_main, 1.0)
                torch.nn.utils.clip_grad_norm_(topic_params, 1.0)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = scaler.get_scale() if scaler.is_enabled() else None
            scaler.step(optim)  # gradient에 inf/NaN이 있으면 갱신을 건너뛰고 scale을 줄임
            scaler.update()
            if scaler.is_enabled() and scaler.get_scale() < scale_before:
                overflow += 1
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0 and rank == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분 | 건너뜀 {skipped}, "
                      f"fp16 overflow {overflow}" + (f", scale {scaler.get_scale():.0f}" if scaler.is_enabled() else ""), flush=True)
            if has_topic and (step % CFG["deb_topic_log_every"] == 0 or step == n_steps):
                topic_log(lam)
            if step % val_every == 0 or step == n_steps:
                do_val()
            if use_ckpt and time.time() - last_ck > CFG["deb_stage1_ckpt_min"] * 60 and g0 + accum < len(batches):
                save_ckpt(epoch, g0 + accum)  # 가중치 갱신 직후라 누적 중간이 아님. 다음 실행은 마이크로 배치 g0 + accum부터
                last_ck = time.time()
                print(f"[{name}] 체크포인트 저장: {step}/{n_steps} 스텝 | {(time.time() - start) / 60:.1f}분", flush=True)
    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, fp16 overflow로 건너뛴 갱신 {overflow}회, "
          f"{(time.time() - start) / 60:.1f}분", flush=True)
    model.eval()
    return True


'''
sub(21, OLD_TRAIN, NEW_TRAIN)

sub(21, '''def save_deb(model, name):
    cfg = {k: v for k, v in CFG.items() if k.startswith("deb_")}
    torch.save({"state": deb_state(model), "cfg": cfg, "labels": LABELS}, WORK_DIR / name)
''', '''def save_deb(model, name):
    cfg = {k: v for k, v in CFG.items() if k.startswith("deb_")}
    state = {k: v for k, v in deb_state(model).items() if not k.startswith("topic_head.")}  # v14-H23: 주제 헤드는 따로 (H4 형식 그대로)
    torch.save({"state": state, "cfg": cfg, "labels": LABELS}, WORK_DIR / name)


def save_topic_head(model, name):
    """v14-H23: 주제 헤드만 저장 (fp16)."""
    state = {k[len("topic_head."):]: v for k, v in deb_state(model).items() if k.startswith("topic_head.")}
    torch.save({"state": state, "k": CFG["deb_topic_k"], "hidden": CFG["deb_topic_hidden"], "lambda": CFG["deb_topic_lambda"],
                "lambda_end": CFG["deb_topic_lambda_end"], "topic_file": CFG["deb_topic_file"]}, WORK_DIR / name)
''')
sub(21, '''    model.load_state_dict(ckpt["state"])  # 전부 학습했으므로 strict
''', '''    if getattr(model, "has_topic", False):  # v14-H23: Stage 1 파일에는 주제 헤드가 없음. 그 키만 빠져도 되고 나머지는 strict
        missing, unexpected = model.load_state_dict(ckpt["state"], strict=False)
        assert not unexpected and all(k.startswith("topic_head.") for k in missing), (missing[:5], unexpected[:5])
    else:
        model.load_state_dict(ckpt["state"])  # 전부 학습했으므로 strict
''')
sub(21, '''    for k, (a, b) in enumerate(cv_folds):
        if k in done:
            print(f"fold {k}: (저장된 OOF) DeBERTa BA {balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f}")
            continue
''', '''    for k, (a, b) in enumerate(cv_folds):
        if k in done:
            print(f"fold {k}: (저장된 OOF) DeBERTa BA {balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f}")
            continue
        if CFG["deb_run_folds"] is not None and k not in CFG["deb_run_folds"]:  # v14-H23: 이 fold는 이번 실행에서 안 함
            continue
''')
sub(21, '''    np.savez(WORK_DIR / DEB_OOF_FILE, oof=oof, ids=train.id.astype(str).values.astype("U"), y=y, fold=fold_of)
''', '''    if CFG["deb_run_folds"] is not None and sorted(done) != list(range(len(cv_folds))):  # v14-H23
        print(f"deb_run_folds {CFG['deb_run_folds']}: 끝난 fold {sorted(done)}. OOF 파일·전체 모델은 만들지 않습니다(부분 파일 {part}).")
        return oof, None
    np.savez(WORK_DIR / DEB_OOF_FILE, oof=oof, ids=train.id.astype(str).values.astype("U"), y=y, fold=fold_of)
''')
sub(21, '''    dp = dp.reset_index(drop=True)
    yl = dp.model.map(L2I).values''', '''    dp = dp.reset_index(drop=True)
    if CFG["deb_topic_grl"]:  # v14-H23: 풀 id로 주제 군집(c64)을 붙임. 빠진 행이 없어야 함
        tp = find_optional(CFG["deb_topic_file"])
        if tp is None and (WORK_DIR / CFG["deb_topic_file"]).exists():
            tp = WORK_DIR / CFG["deb_topic_file"]
        assert tp is not None, f"주제 군집 파일 {CFG['deb_topic_file']}을 {INPUT_ROOT} 아래나 {WORK_DIR}에서 찾지 못했습니다."
        assert "id" in dp.columns, "풀에 id 열이 없어 주제 군집을 붙일 수 없습니다."
        topic = pd.read_parquet(tp, columns=["id", "c64"])
        same_order = len(topic) == len(dp) and bool((topic["id"].astype(str).values == dp["id"].astype(str).values).all())
        c64 = dp["id"].astype(str).map(dict(zip(topic["id"].astype(str), topic["c64"].astype(int))))
        n_miss = int(c64.isna().sum())
        print(f"v14-H23 주제 군집: {tp} {len(topic):,}행 | 풀 행에서 빠진 행 {n_miss} | 풀과 같은 순서 {same_order} | "
              f"군집 {c64.nunique()}개 (행 최소 {c64.value_counts().min():,} / 최대 {c64.value_counts().max():,})")
        assert n_miss == 0, f"주제 군집이 없는 풀 행 {n_miss}개"
        dp["c64"] = c64.astype(np.int64).values
    yl = dp.model.map(L2I).values''')

# Stage 1(b) 부분을 함수로 (4-2 실행 셀에서 옮김)
sub(21, '''def deb_stage1_pool():''', '''def deb_make_stage1(model, dtok, device):
    """v14-H23: 4-2 실행 셀의 Stage 1(b) 부분(시작 가중치 -> Stage 1b -> 저장)을 함수로 옮김. 내용은 v11-H4 그대로이고
    주제 헤드(deb_topic_grl)·DDP(rank 0만 저장)·smoke 멈춤(deb_stop_steps)만 더했습니다. DDP 학습 스크립트(h23_train.py)도 부릅니다."""
    rank, world = deb_dist()
    init_path = None
    if CFG["deb_stage1_init"]:  # v11-H4: Stage 1(b)의 시작 가중치 (v10 Stage 1)
        init_path = find_optional(CFG["deb_stage1_init"])
        if init_path is None and (WORK_DIR / CFG["deb_stage1_init"]).exists():
            init_path = WORK_DIR / CFG["deb_stage1_init"]
        assert init_path is not None, f"시작 가중치 {CFG['deb_stage1_init']}를 {INPUT_ROOT} 아래나 {WORK_DIR}에서 찾지 못했습니다."
        import hashlib
        with open(init_path, "rb") as f:
            _md5 = hashlib.md5()
            for _blk in iter(lambda: f.read(1 << 24), b""):
                _md5.update(_blk)
        load_deb(model, init_path)
        print(f"DeBERTa Stage 1 시작 가중치: {init_path} (md5 {_md5.hexdigest()}) | Stage 1b {'함' if CFG['deb_stage1b'] else '안 함(C0)'}")
    if init_path is not None and not CFG["deb_stage1b"]:
        print("v11-H4 C0: 시작 가중치를 그대로 Stage 1 결과로 씁니다(Stage 1b 없음).")
        return
    deb_pool, deb_w = deb_stage1_pool()
    if deb_pool is None:
        return
    ck_in = find_optional(DEB_STAGE1_CKPT)  # Kaggle에서 이어 할 때: 입력 데이터셋의 체크포인트를 실행 폴더로 복사
    if ck_in is not None and not (WORK_DIR / DEB_STAGE1_CKPT).exists() and rank == 0:
        import shutil
        shutil.copy(ck_in, WORK_DIR / DEB_STAGE1_CKPT)
    finished = deb_train_stage(model, dtok, device, deb_pool.text.tolist(), deb_pool.model.map(L2I).values,
                               CFG["deb_stage1_epochs"], CFG["deb_stage1_lr"], CFG["deb_stage1_budget_h"], "deb-stage1",
                               weights=deb_w, ckpt_path=WORK_DIR / DEB_STAGE1_CKPT,
                               val=(train.text.tolist(), y), val_points=CFG["deb_val_points"][0],
                               warmup_frac=CFG["deb_stage1_warmup"], seed_offset=CFG["deb_stage1_seed_offset"],
                               topics=deb_pool["c64"].values if CFG["deb_topic_grl"] else None)
    if not finished and CFG["deb_stop_steps"] is not None:
        print(f"smoke: deb_stop_steps {CFG['deb_stop_steps']}에서 멈춘 가중치를 저장합니다(학습 결과로 쓰지 않음).", flush=True)
    elif not finished and (CFG["deb_stage1_ckpt_min"] > 0 or world > 1):
        raise SystemExit("DeBERTa Stage 1이 끝나지 않았습니다. 체크포인트(" + DEB_STAGE1_CKPT + ")에서 이어 하세요.")
    if rank == 0:
        save_deb(model, DEB_STAGE1_FILE)
        if CFG["deb_topic_grl"]:
            save_topic_head(model, DEB_TOPICHEAD_FILE)
    if world > 1:
        torch.distributed.barrier()
    load_deb(model, WORK_DIR / DEB_STAGE1_FILE)  # 이어 하기와 같게: 모든 fold가 저장된(fp16) Stage 1 가중치에서 시작
    if rank == 0:
        (WORK_DIR / DEB_STAGE1_CKPT).unlink(missing_ok=True)
    if device.type == "cuda":
        print(f"DeBERTa Stage 1 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
    del deb_pool, deb_w
    gc.collect()


def deb_stage1_pool():''')

# ------------------------------------------------------------------ 4. 4-2 실행 셀
OLD_S1 = between(22, "            init_path = None\n", "        s1 = deb_predict(model, dtok, device, train.text.values[holdout_idx])")
sub(22, OLD_S1, "            deb_make_stage1(model, dtok, device)  # v14-H23: 시작 가중치 -> Stage 1b(+ 주제 헤드) -> 저장 (4-2 함수 셀로 옮김)\n")
sub(22, '''        assert has_weights(deb_dir) or (WORK_DIR / DEB_STAGE1_CKPT).exists() or find_optional(DEB_STAGE1_CKPT) is not None, (
            f"{deb_dir}에 사전학습 가중치가 없어 학습할 수 없습니다.")''',
    '''        assert (has_weights(deb_dir) or (WORK_DIR / DEB_STAGE1_CKPT).exists() or find_optional(DEB_STAGE1_CKPT) is not None
                or find_optional(DEB_STAGE1_FILE) is not None or (WORK_DIR / DEB_STAGE1_FILE).exists()
                or (CFG["deb_stage1_init"] and (find_optional(CFG["deb_stage1_init"]) is not None or (WORK_DIR / CFG["deb_stage1_init"]).exists()))), (
            f"{deb_dir}에 사전학습 가중치가 없고 시작·Stage 1 가중치도 없어 학습할 수 없습니다.")  # v14-H23: 시작·Stage 1 가중치도 인정''')
sub(22, '''    print(f"DeBERTa OOF BA: {balanced_accuracy_score(y, deb_oof.argmax(1)):.4f} "
          f"(fold 0: {balanced_accuracy_score(y[holdout_idx], deb_oof[holdout_idx].argmax(1)):.4f}) | {elapsed()}")''',
    '''    if CFG["deb_run_folds"] is not None:  # v14-H23: 학습한 fold만
        for _k in CFG["deb_run_folds"]:
            _b = cv_folds[_k][1]
            print(f"DeBERTa fold {_k} BA: {balanced_accuracy_score(y[_b], deb_oof[_b].argmax(1)):.4f} | {elapsed()}")
    else:
        print(f"DeBERTa OOF BA: {balanced_accuracy_score(y, deb_oof.argmax(1)):.4f} "
              f"(fold 0: {balanced_accuracy_score(y[holdout_idx], deb_oof[holdout_idx].argmax(1)):.4f}) | {elapsed()}")''')

for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"], c["execution_count"] = [], None
with open(DST, "w", encoding="utf-8") as f:
    f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("저장:", DST.relative_to(ROOT), "md5", hashlib.md5(DST.read_bytes()).hexdigest())

if not QUIET:
    print("\n== v11-H4 노트북 대비 코드 셀 줄 단위 diff")
n = 0
for i, (a, b) in enumerate(zip(src["cells"], nb["cells"])):
    if a["cell_type"] != "code":
        continue
    d = list(difflib.unified_diff("".join(a["source"]).splitlines(), "".join(b["source"]).splitlines(), lineterm="", n=0))
    if d:
        if not QUIET:
            print(f"-- 셀 {i}")
            print("\n".join(d[2:]))
        n += sum(1 for l in d[2:] if l[:1] in "+-")
md = [i for i, (a, b) in enumerate(zip(src["cells"], nb["cells"])) if a["cell_type"] != "code" and a["source"] != b["source"]]
print(f"== 코드에서 바뀐 줄 {n}개(+/- 합), 바뀐 마크다운 셀 {md}, 셀 수 {len(src['cells'])} -> {len(nb['cells'])}")
