"""실험 14-H35 GPU 스크립트: name_that_llm_v11_H4.ipynb의 셀을 모듈처럼 exec해서 Stage 2를 다시 학습하고, 같은 학습 경로에서
마지막 가중치(C0)와 가중치 평균(EMA·SWA, 변형 EMA98·EMA995·SWA75)의 로짓을 함께 만듭니다.

설계: analysis_v14/H35_wavg/design.md 3.1(Stage 2), 3.2(가중치 평균 주 설정), 3.3(변형), 5.1(P0 실행), 5.2 B7(평평함 대리), 6장(본 단계).
틀: analysis_v14/H30_tta/h30_gpu.py (load_cells, run_cells, FOLD_CELL, 치환 3개, md5, say)를 복사하고 훅 치환 하나를 더했습니다.

모드
  p0   : fold 0 Stage 2를 시드 42 -> 1042 -> 2042 -> 3042 순서로 (훅 켬). 시드마다 C0·EMA·SWA 로짓, 시드 42·1042는 변형 3개와
         평평함 대리(B7, C0·EMA·SWA). 시작 + H35_BUDGET_H(기본 2.5)시간이 넘으면 끝난 시드까지 저장하고 멈춤. (설계 5.1)
  main : (P0 참 + 승인 뒤에만) 시드 42·1042 × fold 1~4 Stage 2 (훅 켬) -> C0·EMA·SWA OOF. fold 0은 P0 로짓 그대로. 이어 하기 가능. (설계 6장)
노트북 코드 치환 (각각 assert count == 1):
  - 설정 셀: import matplotlib.pyplot as plt -> plt = None
  - 데이터 셀: pool_path = None (풀 읽기 끔)
  - DeBERTa 함수 셀: amp를 float16으로 고정 (v11 T4와 같은 fp16 autocast + GradScaler)
  - DeBERTa 함수 셀 (H35 훅): "            step += 1\\n" 뒤에 "            _h35_hook(model, step, n_steps)\\n".
    _h35_hook은 exec 네임스페이스의 이름입니다(기본은 아무것도 안 함). 훅은 가중치를 읽기만 하고 난수를 쓰지 않습니다(selftest T4).
설정 덮어쓰기 (CFG): deb_grad_ckpt=True, deb_stage2_budget_h=2.0, deb_file_tag="v14h35". 가중치 파일은 저장하지 않습니다.
가중치 평균 (설계 3.2): θ_t = t번째 갱신 직후 named_parameters() 전부(434,030,610개)를 fp32로 누적(기본 CPU, H35_ACC=gpu면 GPU).
  EMA d: e_t = d·e_{t−1} + (1 − d)·θ_t (e_0 = 0), 끝에서 θ_EMA = e_T / (1 − d^T).  SWA s₀: θ_t (t ≥ s₀)의 고른 평균.
  주: EMA d 0.99, SWA s₀ = ⌊T/2⌋ + 1. 변형: EMA98 d 0.98, EMA995 d 0.995, SWA75 s₀ = ⌊3T/4⌋ + 1. 버퍼는 마지막 모델 것.
시드 s (설계 3.1): seed_offset = s − 42 (배치 순서 seed s, s + 1), 학습 직전 torch·cuda·numpy·random 시드 = s, Stage 1b 상태에서 다시 시작.
평평함 대리 (B7): θ ← θ ⊙ (1 + σ·ε), ε ~ N(0, 1), named_parameters() i번째 텐서의 ε는 CPU torch.Generator seed 35000 + 1000·draw + i,
  draw ∈ {0, 1}, σ ∈ {0.002, 0.005} (σ마다 같은 ε) -> fold 0 검증 CE(라벨 평활 없음) − 잡음 없는 CE, 두 draw 평균.
환경 변수 기본값: NTL_INPUT=data, NTL_WORK=out/v14/H35, NTL_DEB_MODEL=out/v11/H4/kaggle_ds/ntl_deb_base, NTL_FOLD_REF=analysis_v4/oof_v4.npz,
  H35_STAGE1=out/v11/H4/ntl_deb_v11h4_stage1.pt, H35_BUDGET_H(기본 2.5), H35_ACC(cpu | gpu, 기본 cpu),
  H35_DROP(변형을 빼는 개수 0~3, 설계 3.3 순서 SWA75 -> EMA995 -> EMA98, 기본 0; RAM이 모자라면 스스로 더 뺌), H35_SEEDS(점검용, 기본 42,1042,2042,3042).
끝 표시: "== H35 P0 GPU DONE ==" / "== H35 MAIN GPU DONE ==", 실패는 Traceback 또는 "== H35 FAIL ==".
"""
import builtins
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T_START = time.time()
STAGE1_MD5 = "7e8c71a25a23d3d0ec04957bab563d6c"
V11_OOF_MD5 = "0a60a248727c24690b0f29f8a5097108"
N_PARAMS = 434_030_610

CELL_KEYS = [("setup", "import gc, glob, json"), ("data", "COMP = locate_competition_dir()"), ("folds", "cv_folds = list("),
             ("lora_defs", "import torch\nfrom torch import nn"), ("deb_defs", "# v11-H4: 파일 이름을 deb_file_tag로")]

FOLD_CELL = '''cv_folds = list(StratifiedGroupKFold(CFG["n_folds"], shuffle=True, random_state=CFG["seed"]).split(train, y, groups))
# h35_gpu.py (h30_gpu.py와 같음): fold는 Kaggle 커널의 분할(oof_v4.npz의 fold)을 그대로 씁니다 (quick_cv는 하지 않음).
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
POOL_NEW = 'pool_path = None  # h35_gpu.py: 풀은 Stage 1에만 씀 (Stage 1b 가중치에서 시작)'
PLT_OLD = "import matplotlib.pyplot as plt\n"
PLT_NEW = "plt = None  # h35_gpu.py: 그림을 그리지 않음 (이 PC venv에 matplotlib 없음)\n"
AMP_OLD = "amp = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16"
AMP_NEW = "amp = torch.float16  # h35_gpu.py: v11(T4)과 같은 fp16 autocast + GradScaler로 고정"
STEP_OLD = "            step += 1\n"
STEP_NEW = "            step += 1\n            _h35_hook(model, step, n_steps)  # h35_gpu.py: 가중치 평균 훅 (읽기만)\n"
CFG_OVERRIDE = dict(deb_grad_ckpt=True, deb_stage2_budget_h=2.0, deb_file_tag="v14h35")

# 설계 3.2 주 설정과 3.3 변형. ("ema", d) 또는 ("swa", s₀ 규칙 이름)
SWA_RULES = {"half": lambda T: T // 2 + 1, "q3": lambda T: (3 * T) // 4 + 1, "last": lambda T: T}
MAIN_SPECS = {"EMA": ("ema", 0.99), "SWA": ("swa", "half")}
VAR_SPECS = {"EMA98": ("ema", 0.98), "EMA995": ("ema", 0.995), "SWA75": ("swa", "q3")}
DROP_ORDER = ["SWA75", "EMA995", "EMA98"]  # 메모리가 모자라면 이 순서로 뺌 (설계 3.3)
P0_SEEDS = [42, 1042, 2042, 3042]
JUDGE_SEEDS = (42, 1042)
FLAT_SIGMAS, FLAT_DRAWS, FLAT_SEED0 = (0.002, 0.005), (0, 1), 35000


def say(*a):
    print(f"[{(time.time() - T_START) / 60:6.1f}분]", *a, flush=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def _noop_hook(model, step, n_steps):
    return None


def set_env_defaults():
    d = dict(NTL_INPUT=str(ROOT / "data"), NTL_WORK=str(ROOT / "out/v14/H35"), NTL_DEB_MODEL=str(ROOT / "out/v11/H4/kaggle_ds/ntl_deb_base"),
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
    """노트북 셀을 차례로 exec. 설정 셀 뒤에 CFG를 덮어쓰고, 줄 4개를 치환합니다(h30_gpu.py 3개 + H35 훅)."""
    cells = load_cells()
    g = {"__name__": "__main__", "__builtins__": builtins, "_h35_hook": _noop_hook}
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
            assert src.count(STEP_OLD) == 1, "DeBERTa 셀 훅 치환 대상(step += 1)이 1개가 아님"
            src = src.replace(STEP_OLD, STEP_NEW)
        exec(compile(src, f"<{key}>", "exec"), g)
        if key == "setup":
            ov = dict(CFG_OVERRIDE if cfg_override is None else cfg_override)
            g["CFG"].update(ov)
            if verbose:
                print("h35_gpu.py CFG 덮어쓰기:", ov, flush=True)
    g["device"] = g["pick_device"]()
    g["holdout_idx"] = g["cv_folds"][0][1]
    return g


# ---------------------------------------------------------------- 가중치 평균 (설계 3.2)
class WAvg:
    """훅: 매 갱신(step += 1) 직후 named_parameters() 전부를 fp32 평평한 버퍼(buf)로 복사하고 누적기에 더합니다.
    specs: {이름: ("ema", d) | ("swa", SWA_RULES 키)}. 가중치를 읽기만 하고 난수를 쓰지 않습니다.
    마지막 호출 뒤 buf = θ_T (C0와 같은 가중치)."""

    def __init__(self, model, specs, device="cpu", keep_history=False):
        import torch
        self.torch = torch
        self.params = list(model.named_parameters())
        self.meta, off = [], 0
        for n, p in self.params:
            self.meta.append((n, off, p.numel(), tuple(p.shape)))
            off += p.numel()
        self.n = off
        self.dev = torch.device(device)
        self.src_cuda = self.params[0][1].is_cuda
        pin = self.src_cuda and self.dev.type == "cpu"
        self.buf = torch.empty(self.n, dtype=torch.float32, device=self.dev, pin_memory=pin)
        self.specs = dict(specs)
        self.acc = {k: torch.zeros(self.n, dtype=torch.float32, device=self.dev) for k in self.specs}
        self.count = {k: 0 for k in self.specs}      # EMA: 갱신 수, SWA: 누적 개수
        self.first = {k: None for k in self.specs}   # SWA: 처음 누적한 스텝
        self.calls, self.steps, self.T, self.secs = 0, [], None, 0.0
        self.final = {}
        self.history = [] if keep_history else None  # selftest(T3)용 θ_t 사본

    def gather(self):
        torch = self.torch
        with torch.no_grad():
            for (_, p), (_, o, k, _) in zip(self.params, self.meta):
                self.buf[o:o + k].copy_(p.detach().reshape(-1), non_blocking=True)
            if self.src_cuda:
                torch.cuda.synchronize()

    def __call__(self, model, step, n_steps):
        t = time.time()
        self.gather()
        self.calls += 1
        self.steps.append(int(step))
        self.T = int(n_steps)
        if self.history is not None:
            self.history.append(self.buf.clone())
        for name, (kind, v) in self.specs.items():
            a = self.acc[name]
            if kind == "ema":
                a.mul_(v).add_(self.buf, alpha=1.0 - v)
                self.count[name] += 1
            elif step >= SWA_RULES[v](n_steps):
                a.add_(self.buf)
                self.count[name] += 1
                if self.first[name] is None:
                    self.first[name] = int(step)
        self.secs += time.time() - t

    def s0(self, name):
        kind, v = self.specs[name]
        return SWA_RULES[v](self.T) if kind == "swa" else None

    def ema_wsum(self, name):
        """편향 보정 뒤 EMA 가중치 합 Σ_t w_t, w_t = (1 − d)·d^{T−t} / (1 − d^T) (호출 수 T, float64)."""
        d = self.specs[name][1]
        T = self.count[name]
        return float(sum((1 - d) * d ** (T - 1 - i) for i in range(T)) / (1 - d ** T))

    def finalize(self, name):
        """θ_X를 누적기 자리에서 만듭니다(한 번만). EMA: e_T / (1 − d^T), SWA: 합 / 개수."""
        if name in self.final:
            return self.final[name]
        kind, v = self.specs[name]
        a = self.acc[name]
        if kind == "ema":
            a.div_(1.0 - v ** self.count[name])
        else:
            assert self.count[name] > 0, f"{name}: SWA 누적 개수 0"
            a.div_(float(self.count[name]))
        self.final[name] = a
        return a

    def load_into(self, model, flat):
        """flat(fp32)을 모델 파라미터에 복사 (버퍼는 그대로 = 마지막 모델 것)."""
        with self.torch.no_grad():
            for (_, p), (_, o, k, shp) in zip(self.params, self.meta):
                p.copy_(flat[o:o + k].view(shp))

    def equals_model(self, flat):
        """모델 파라미터가 flat과 정확히 같은가 (최대 절대 차이)."""
        torch = self.torch
        mx = 0.0
        with torch.no_grad():
            for (_, p), (_, o, k, _) in zip(self.params, self.meta):
                mx = max(mx, float((p.detach().reshape(-1) - flat[o:o + k].to(p.device)).abs().max()))
        return mx

    def rel_dist(self, x, ref, chunk=1 << 25):
        """‖x − ref‖ / ‖ref‖ (float64 누적, 덩어리로)."""
        num = den = 0.0
        for i in range(0, self.n, chunk):
            r = ref[i:i + chunk].double()
            num += float(((x[i:i + chunk].double() - r) ** 2).sum())
            den += float((r ** 2).sum())
        return math.sqrt(num / den)

    def summary(self):
        out = dict(device=str(self.dev), calls=self.calls, T=self.T, steps_first_last=[self.steps[0], self.steps[-1]] if self.steps else None,
                   steps_consecutive=self.steps == list(range(1, self.calls + 1)), acc_secs=self.secs, specs={})
        for k, (kind, v) in self.specs.items():
            if kind == "ema":
                out["specs"][k] = dict(kind=kind, d=v, n=self.count[k], wsum=self.ema_wsum(k))
            else:
                out["specs"][k] = dict(kind=kind, rule=v, s0=self.s0(k), n=self.count[k], first=self.first[k])
        return out


def ce_of(logits, yv, np):
    """검증 CE (라벨 평활 없음, 온도 1, float64) = deb_val_loss와 같은 식."""
    lp = logits.astype(np.float64)
    lp = lp - lp.max(1, keepdims=True)
    lp -= np.log(np.exp(lp).sum(1, keepdims=True))
    return float(-lp[np.arange(len(yv)), yv].mean())


def flatness(g, model, avg, base, ids_val, yv, ce0, log=None, name=""):
    """B7 평평함 대리: θ ← base ⊙ (1 + σ·ε). 반환 {σ: dict(inc=[draw별 CE 증가], mean=평균)}. 끝나면 모델 = base."""
    torch, np = g["torch"], g["np"]
    dev = next(model.parameters()).device
    res = {str(s): dict(inc=[], ce=[]) for s in FLAT_SIGMAS}
    for draw in FLAT_DRAWS:
        eps = []
        for i, (_, p) in enumerate(avg.params):
            gen = torch.Generator().manual_seed(FLAT_SEED0 + 1000 * draw + i)
            eps.append(torch.randn(p.shape, generator=gen, dtype=torch.float32).to(dev))
        for s in FLAT_SIGMAS:
            avg.load_into(model, base)
            with torch.no_grad():
                for (_, p), e in zip(avg.params, eps):
                    p.mul_(1.0 + s * e)
            lg = g["deb_predict"](model, g["_dtok"], dev, None, ids_list=ids_val)
            ce = ce_of(lg, yv, np)
            res[str(s)]["inc"].append(ce - ce0)
            res[str(s)]["ce"].append(ce)
        del eps
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    avg.load_into(model, base)
    for s in FLAT_SIGMAS:
        res[str(s)]["mean"] = float(np.mean(res[str(s)]["inc"]))
    if log is not None:
        log(f"  [B7 {name}] 평평함 대리: CE(잡음 없음) {ce0:.5f} | " + " | ".join(
            f"σ {s}: CE 증가 draw0 {res[str(s)]['inc'][0]:+.5f}, draw1 {res[str(s)]['inc'][1]:+.5f}, 평균 {res[str(s)]['mean']:+.5f}"
            for s in FLAT_SIGMAS))
    return res


# ---------------------------------------------------------------- 공통 준비
def mem_avail_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return float("nan")


def set_all_seeds(s, torch, np):
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    np.random.seed(s)
    random.seed(s)


def model_checks(model, torch):
    """R6: _BatchNorm 개수, 부동소수 버퍼, LayerNorm 개수, 파라미터 수."""
    n_bn = sum(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
    n_ln = sum(isinstance(m, torch.nn.LayerNorm) for m in model.modules())
    bufs = [(n, str(b.dtype), list(b.shape)) for n, b in model.named_buffers()]
    fbufs = [n for n, b in model.named_buffers() if b.is_floating_point()]
    n_par = sum(p.numel() for p in model.parameters())
    return dict(n_batchnorm=int(n_bn), n_layernorm=int(n_ln), buffers=bufs, float_buffers=fbufs, n_params=int(n_par),
                n_param_tensors=len(list(model.parameters())))


def curve_last(g, name):
    """deb_curve_v14h35.csv에서 이 단계(name)의 마지막 줄 (skipped, overflow)."""
    p = g["WORK_DIR"] / g["DEB_CURVE_FILE"]
    last = None
    if p.exists():
        for line in open(p):
            if line.startswith(name + ","):
                last = line.strip().split(",")
    return None if last is None else dict(step=int(last[1]), skipped=int(last[7]), overflow=int(last[8]))


def prepare(torch, np):
    set_env_defaults()
    g = run_cells()
    g["np"], g["torch"] = np, torch
    assert g["device"].type == "cuda", "GPU가 필요합니다"
    assert g["CFG"]["seed"] == 42, g["CFG"]["seed"]
    return g


def build(g, torch):
    s1 = Path(os.environ.get("H35_STAGE1", ROOT / "out/v11/H4/ntl_deb_v11h4_stage1.pt"))
    s1_md5 = md5(s1)
    say(f"시작 가중치 {s1} md5 {s1_md5} (기대 {STAGE1_MD5}) -> {'같음' if s1_md5 == STAGE1_MD5 else '다름'}")
    assert s1_md5 == STAGE1_MD5
    model, dtok = g["build_deberta"](g["find_deberta"](), g["device"])
    g["_pad_id"], g["_dtok"] = dtok.pad_token_id, dtok
    g["load_deb"](model, s1)
    stage1_state = g["deb_state"](model, half=False)  # CPU fp32
    mc = model_checks(model, torch)
    say(f"R6 GPU 모델: _BatchNorm {mc['n_batchnorm']}개 | LayerNorm {mc['n_layernorm']}개 | 버퍼 {mc['buffers']} | 부동소수 버퍼 {mc['float_buffers']} "
        f"({len(mc['float_buffers'])}개) | 파라미터 {mc['n_params']:,}개 ({mc['n_param_tensors']}텐서, 기대 {N_PARAMS:,})")
    if mc["n_batchnorm"] != 0 or mc["float_buffers"]:
        raise SystemExit("R6 어긋남: BatchNorm 또는 부동소수 버퍼가 있음 (S2에 알림)")
    assert mc["n_params"] == N_PARAMS, mc["n_params"]
    return model, dtok, stage1_state, s1, s1_md5, mc


def pick_specs(seed, drop_env, n_par, acc_dev):
    """시드의 누적기 목록. 판정 시드는 변형 포함. H35_DROP과 RAM(누적기 수 + 1(buf)) × 1.62GiB + 3GiB 여유)으로 변형을 뺌."""
    specs = dict(MAIN_SPECS)
    dropped = []
    if seed in JUDGE_SEEDS:
        specs.update(VAR_SPECS)
        for name in DROP_ORDER[:drop_env]:
            specs.pop(name)
            dropped.append(name + "(H35_DROP)")
        if acc_dev == "cpu":
            gib = n_par * 4 / 2**30
            for name in DROP_ORDER:
                if name in specs and mem_avail_gib() < (len(specs) + 1) * gib + 3.0:
                    specs.pop(name)
                    dropped.append(name + "(RAM)")
    return specs, dropped


def train_seed(g, model, dtok, stage1_state, k, seed, specs, acc_dev, keep_history=False):
    """fold k Stage 2를 시드 seed로 (훅 켬). 반환: (avg, 학습 초, 마지막 곡선 줄)."""
    torch, np = g["torch"], g["np"]
    CFG, train, y = g["CFG"], g["train"], g["y"]
    a, b = g["cv_folds"][k]
    model.load_state_dict(stage1_state)
    avg = WAvg(model, specs, acc_dev, keep_history=keep_history)
    name = f"deb-stage2-fold{k}-s{seed}"
    g["_h35_hook"] = avg
    set_all_seeds(seed, torch, np)
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    try:
        fin = g["deb_train_stage"](model, dtok, g["device"], train.text.values[a].tolist(), y[a], CFG["deb_stage2_epochs"],
                                   CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], name,
                                   val=(train.text.values[b].tolist(), y[b]), val_points=CFG["deb_val_points"][1], seed_offset=seed - 42)
    finally:
        g["_h35_hook"] = _noop_hook
    secs = time.time() - t
    if not fin:
        raise SystemExit(f"Stage 2 fold {k} 시드 {seed}가 시간 예산에 걸려 끝나지 않았습니다.")
    gpu_peak = torch.cuda.max_memory_allocated() / 2**30
    gc.collect()
    torch.cuda.empty_cache()
    return avg, secs, gpu_peak, curve_last(g, name)


def r5_check(avg, T_expect=None):
    """R5: 호출 수 = T, 스텝 1..T 연속, SWA 개수 = T − s₀ + 1, EMA Σw = 1(±1e-6)."""
    s = avg.summary()
    T = avg.T
    ok = avg.calls == T and s["steps_consecutive"] and (T_expect is None or T == T_expect)
    for k, v in s["specs"].items():
        if v["kind"] == "ema":
            ok &= v["n"] == T and abs(v["wsum"] - 1) <= 1e-6
        else:
            ok &= v["n"] == T - v["s0"] + 1 and v["first"] == v["s0"]
    return bool(ok), s


# ---------------------------------------------------------------- P0 (설계 5.1)
def main_p0():
    import numpy as np
    import torch
    g = prepare(torch, np)
    CFG, device, train, y = g["CFG"], g["device"], g["train"], g["y"]
    W = g["WORK_DIR"]
    budget_h = float(os.environ.get("H35_BUDGET_H", "2.5"))
    acc_dev = os.environ.get("H35_ACC", "cpu")
    drop_env = int(os.environ.get("H35_DROP", "0"))
    seeds = [int(s) for s in os.environ.get("H35_SEEDS", ",".join(map(str, P0_SEEDS))).split(",")]
    say("GPU:", torch.cuda.get_device_name(0), "| cc", torch.cuda.get_device_capability(0), "| torch", torch.__version__, "| transformers",
        __import__("transformers").__version__, "| deb_amp", CFG["deb_amp"], "(치환: float16 고정) | grad ckpt", CFG["deb_grad_ckpt"],
        "| stage2 budget", CFG["deb_stage2_budget_h"], f"| 멈춤 {budget_h}시간 | 누적기 위치 {acc_dev} | H35_DROP {drop_env} | 시드 {seeds} "
        f"| RAM 여유 {mem_avail_gib():.1f}GiB | CPU 스레드 {torch.get_num_threads()}")
    say("훅 치환: DeBERTa 함수 셀 'step += 1' 뒤 '_h35_hook(model, step, n_steps)' 1곳 | 주 설정 EMA d 0.99, SWA s₀ = ⌊T/2⌋ + 1 | "
        "변형(시드 42·1042) EMA98 d 0.98, EMA995 d 0.995, SWA75 s₀ = ⌊3T/4⌋ + 1")
    v11p = ROOT / "out/v11/H4/ntl_deb_v11h4_oof.npz"
    assert md5(v11p) == V11_OOF_MD5
    zv = np.load(v11p)
    assert (zv["ids"] == train.id.astype(str).values).all() and (zv["y"] == y).all()
    k = 0
    a_idx, b_idx = g["cv_folds"][k]
    fref = np.load(os.environ["NTL_FOLD_REF"], allow_pickle=True)["fold"]
    assert (zv["fold"] == fref).all() and (np.where(fref == 0)[0] == b_idx).all(), "V11 OOF fold ≠ oof_v4 fold"
    bas = g["balanced_accuracy_score"]
    yv = y[b_idx]
    say(f"fold 0 = oof_v4 fold 0 = V11 OOF fold 0: {len(b_idx)}행 (학습 {len(a_idx)}행) | V11 fold 0 단독 BA {bas(yv, zv['oof'][b_idx].argmax(1)):.4f}")

    model, dtok, stage1_state, s1, s1_md5, mc = build(g, torch)
    ids_val = g["deb_tokenize"](dtok, train.text.values[b_idx])

    out_npz, out_json = W / "h35_fold0_logits.npz", W / "h35_gpu.json"
    info = dict(stage1=str(s1), stage1_md5=s1_md5, gpu=torch.cuda.get_device_name(0), acc_device=acc_dev, cfg_override=CFG_OVERRIDE,
                torch=torch.__version__, transformers=__import__("transformers").__version__, model_checks=mc, seeds={}, budget_h=budget_h,
                flat=dict(sigmas=FLAT_SIGMAS, draws=FLAT_DRAWS, seed0=FLAT_SEED0))
    arrs = dict(ids=train.id.astype(str).values[b_idx].astype("U"), y=yv, rows=b_idx)

    def save():
        np.savez(str(out_npz) + ".tmp.npz", **arrs)
        os.replace(str(out_npz) + ".tmp.npz", out_npz)
        out_json.write_text(json.dumps(info, ensure_ascii=False, indent=1))

    for seed in seeds:
        if time.time() - T_START > budget_h * 3600:
            say(f"멈춤: 시작 + {budget_h}시간이 넘어 시드 {seed}부터 하지 않습니다.")
            info["stopped_before"] = seed
            break
        t_seed = time.time()
        specs, dropped = pick_specs(seed, drop_env, N_PARAMS, acc_dev)
        say(f"== 시드 {seed}: 누적기 {list(specs)} ({acc_dev}, fp32, 각 {N_PARAMS * 4 / 2**30:.2f}GiB) | 뺀 변형 {dropped or '없음'} | "
            f"RAM 여유 {mem_avail_gib():.1f}GiB | seed_offset {seed - 42} (배치 seed {seed}, {seed + 1}) | torch·cuda·numpy·random 시드 {seed}")
        avg, secs, gpu_peak, cl = train_seed(g, model, dtok, stage1_state, k, seed, specs, acc_dev)
        r5, summ = r5_check(avg, None)
        say(f"[시드 {seed}] Stage 2 {secs / 60:.1f}분 (누적 {avg.secs / 60:.1f}분 포함) | GPU 최대 {gpu_peak:.2f}GiB | 곡선 마지막 {cl} | RAM 여유 {mem_avail_gib():.1f}GiB")
        say(f"[시드 {seed}] R5 훅: 호출 {avg.calls} (T {avg.T}, 스텝 {summ['steps_first_last']} 연속 {summ['steps_consecutive']}) | "
            + " | ".join(f"{n} n {v['n']}" + (f" Σw {v['wsum']:.9f}" if v["kind"] == "ema" else f" s₀ {v['s0']} 처음 {v['first']}")
                         for n, v in summ["specs"].items()) + f" -> {'맞음' if r5 else '틀림'}")
        if not r5:
            raise SystemExit(f"R5 어긋남 (시드 {seed})")
        si = dict(train_secs=secs, gpu_peak_train_gib=gpu_peak, curve_last=cl, dropped=dropped, hook=summ, r5=r5, rel_dist={}, flat={},
                  ba={}, ce={}, predict_secs={})
        # C0 = 학습 직후 메모리 모델 (H30 B0와 같음). buf = θ_T 확인
        dmax = avg.equals_model(avg.buf)
        say(f"[시드 {seed}] 훅 버퍼(마지막 호출) vs 모델 파라미터 최대 절대 차이 {dmax} (기대 0: buf = θ_T)")
        assert dmax == 0.0
        t = time.time()
        c0 = g["deb_predict"](model, dtok, device, None, ids_list=ids_val)
        si["predict_secs"]["C0"] = time.time() - t
        arrs[f"C0_{seed}"] = c0
        si["ba"]["C0"], si["ce"]["C0"] = float(bas(yv, c0.argmax(1))), ce_of(c0, yv, np)
        say(f"[시드 {seed}] C0: 단독 BA {si['ba']['C0']:.4f} | CE {si['ce']['C0']:.5f} | 예측 {si['predict_secs']['C0']:.1f}초 | "
            f"NaN/inf 행 {int((~np.isfinite(c0)).any(1).sum())}")
        t = time.time()
        if seed in JUDGE_SEEDS:
            si["flat"]["C0"] = flatness(g, model, avg, avg.buf, ids_val, yv, si["ce"]["C0"], say, f"C0_{seed}")
        for name in specs:
            flat = avg.finalize(name)
            si["rel_dist"][name] = avg.rel_dist(flat, avg.buf)
            avg.load_into(model, flat)
            tp = time.time()
            lg = g["deb_predict"](model, dtok, device, None, ids_list=ids_val)
            si["predict_secs"][name] = time.time() - tp
            arrs[f"{name}_{seed}"] = lg
            si["ba"][name], si["ce"][name] = float(bas(yv, lg.argmax(1))), ce_of(lg, yv, np)
            say(f"[시드 {seed}] {name}: 단독 BA {si['ba'][name]:.4f} ({si['ba'][name] - si['ba']['C0']:+.4f} vs C0) | CE {si['ce'][name]:.5f} | "
                f"‖θ_X − θ_T‖/‖θ_T‖ {si['rel_dist'][name]:.6f} | 1순위가 C0와 다른 행 {int((lg.argmax(1) != c0.argmax(1)).sum())} | "
                f"NaN/inf 행 {int((~np.isfinite(lg)).any(1).sum())}")
            if seed in JUDGE_SEEDS and name in MAIN_SPECS:
                si["flat"][name] = flatness(g, model, avg, flat, ids_val, yv, si["ce"][name], say, f"{name}_{seed}")
        si["post_secs"] = time.time() - t
        si["gpu_peak_all_gib"] = torch.cuda.max_memory_allocated() / 2**30
        si["seed_secs"] = time.time() - t_seed
        info["seeds"][str(seed)] = si
        save()
        say(f"[시드 {seed}] 끝: 시드 전체 {si['seed_secs'] / 60:.1f}분 (Stage 2 {secs / 60:.1f}분, 예측·평평함 {si['post_secs'] / 60:.1f}분) | "
            f"GPU 최대(예측 포함) {si['gpu_peak_all_gib']:.2f}GiB | 저장 {out_npz.name}")
        del avg, flat
        gc.collect()
        torch.cuda.empty_cache()
    info["total_minutes"] = (time.time() - T_START) / 60
    save()
    say(f"저장: {out_npz} (md5 {md5(out_npz)}), {out_json}")
    say(f"== H35 P0 GPU DONE == {(time.time() - T_START) / 60:.1f}분")


# ---------------------------------------------------------------- 본 단계 (설계 6장)
def main_main():
    """시드 42·1042 × fold 1~4 Stage 2 (훅 켬, 주 설정만) -> C0·EMA·SWA OOF. fold 0은 P0 로짓. P0 참 + 승인 뒤에만 돌립니다."""
    import numpy as np
    import torch
    g = prepare(torch, np)
    CFG, device, train, y = g["CFG"], g["device"], g["train"], g["y"]
    W = g["WORK_DIR"]
    acc_dev = os.environ.get("H35_ACC", "cpu")
    bas = g["balanced_accuracy_score"]
    say("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| transformers", __import__("transformers").__version__,
        f"| 누적기 위치 {acc_dev} | RAM 여유 {mem_avail_gib():.1f}GiB")
    p0 = np.load(W / "h35_fold0_logits.npz")
    N, K = len(y), g["K"]
    fold_of = np.zeros(N, dtype=int)
    for k, (_, b) in enumerate(g["cv_folds"]):
        fold_of[b] = k
    b0_rows = g["cv_folds"][0][1]
    assert (p0["rows"] == b0_rows).all()
    arms = [f"{a}_{s}" for s in JUDGE_SEEDS for a in ("C0", *MAIN_SPECS)]
    part = W / "h35_main_partial.npz"
    if part.exists():
        z = np.load(part)
        oof = {a: z[a].astype(np.float32) for a in arms}
        done = [str(v) for v in z["done"]]
        say("이어 하기: 끝난 (시드, fold)", done)
    else:
        oof = {a: np.zeros((N, K), dtype=np.float32) for a in arms}
        done = []
    for a in arms:
        oof[a][b0_rows] = p0[a]
    model, dtok, stage1_state, _, _, _ = build(g, torch)
    info = json.loads((W / "h35_main.json").read_text()) if (W / "h35_main.json").exists() else dict(runs={})
    for seed in JUDGE_SEEDS:
        for k in range(1, CFG["n_folds"]):
            key = f"{seed}_{k}"
            if key in done:
                continue
            t0 = time.time()
            avg, secs, gpu_peak, cl = train_seed(g, model, dtok, stage1_state, k, seed, MAIN_SPECS, acc_dev)
            r5, summ = r5_check(avg, None)
            if not r5:
                raise SystemExit(f"R5 어긋남 (시드 {seed}, fold {k}): {summ}")
            b = g["cv_folds"][k][1]
            ids_val = g["deb_tokenize"](dtok, train.text.values[b])
            assert avg.equals_model(avg.buf) == 0.0
            oof[f"C0_{seed}"][b] = g["deb_predict"](model, dtok, device, None, ids_list=ids_val)
            ri = dict(train_secs=secs, gpu_peak_train_gib=gpu_peak, curve_last=cl, hook=summ, rel_dist={}, ba={})
            ri["ba"]["C0"] = float(bas(y[b], oof[f"C0_{seed}"][b].argmax(1)))
            for name in MAIN_SPECS:
                flat = avg.finalize(name)
                ri["rel_dist"][name] = avg.rel_dist(flat, avg.buf)
                avg.load_into(model, flat)
                oof[f"{name}_{seed}"][b] = g["deb_predict"](model, dtok, device, None, ids_list=ids_val)
                ri["ba"][name] = float(bas(y[b], oof[f"{name}_{seed}"][b].argmax(1)))
            ri["secs"] = time.time() - t0
            info["runs"][key] = ri
            say(f"[시드 {seed} fold {k}] Stage 2 {secs / 60:.1f}분 | 전체 {ri['secs'] / 60:.1f}분 | GPU 최대 {gpu_peak:.2f}GiB | 단독 BA "
                + ", ".join(f"{n} {v:.4f}" for n, v in ri["ba"].items()) + " | ‖θ_X − θ_T‖/‖θ_T‖ "
                + ", ".join(f"{n} {v:.6f}" for n, v in ri["rel_dist"].items()) + f" | 곡선 마지막 {cl}")
            done.append(key)
            np.savez(str(part) + ".tmp.npz", done=np.array(done), **oof)
            os.replace(str(part) + ".tmp.npz", part)
            (W / "h35_main.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
            del avg, flat
            gc.collect()
            torch.cuda.empty_cache()
    ids = train.id.astype(str).values.astype("U")
    for a in arms:
        fn = W / f"ntl_deb_v14h35_{a}_oof.npz"
        np.savez(fn, oof=oof[a], ids=ids, y=y, fold=fold_of)
        say(f"{a}: OOF 단독 BA {bas(y, oof[a].argmax(1)):.4f} | 저장 {fn} (md5 {md5(fn)})")
    say(f"== H35 MAIN GPU DONE == {(time.time() - T_START) / 60:.1f}분")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    assert mode in ("p0", "main"), mode
    try:
        main_p0() if mode == "p0" else main_main()
    except BaseException:
        traceback.print_exc()
        print("== H35 FAIL ==", flush=True)
        sys.exit(1)
