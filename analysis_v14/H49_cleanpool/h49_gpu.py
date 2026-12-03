"""실험 14-H49 GPU 스크립트: name_that_llm_v11_H4.ipynb의 셀을 모듈처럼 exec해서, 군(H49 = nlm_pool_v5 정제, C = 우리 풀 무작위 N행)마다
사전학습 DeBERTa-v3-large에서 Stage 1 -> Stage 1b -> Stage 2 (fold 0, 시드 42·1042)를 학습합니다.

설계: analysis_v14/H49_cleanpool/design.md 3.1(레시피), 3.2·3.3(군 데이터 = p00_audit.py arms -> out/v14/H49/arms.npz), 3.4(순서), 5.1(산출물), 6장(본 단계).
틀: analysis_v14/H30_tta/h30_gpu.py · analysis_v14/H35_wavg/h35_gpu.py (load_cells, run_cells, FOLD_CELL, 치환 3개, Stage 2 시드 정의, md5, say).

모드
  p0   : H49 Stage 1 -> 1b -> Stage 2 fold 0 시드 42·1042 -> C 같은 순서 (설계 3.4절 2번). 이어 하기: 다시 실행하면 저장된 Stage 1·1b 가중치,
         체크포인트(…_ckpt.pt), 끝난 로짓(h49_fold0_logits.npz 안의 키)을 건너뜀. 끝 표시 "== H49 P0 GPU DONE ==".
  main : (S2 지시 뒤에만) 군마다 저장한 Stage 1b 가중치에서 Stage 2 fold 1~4 × 시드 42·1042 -> OOF (fold 0은 P0 로짓). 끝 "== H49 MAIN GPU DONE ==".
  실패: Traceback 또는 "== H49 FAIL ==".
노트북 코드 치환 (각각 assert count == 1, h30_gpu.py와 같음):
  - 설정 셀: import matplotlib.pyplot as plt -> plt = None
  - 데이터 셀: pool_path = None (풀 읽기 끔. 군 데이터를 exec 네임스페이스의 pool에 넣고 deb_stage1_pool()을 부름, 행 수 assert)
  - DeBERTa 함수 셀: amp를 float16으로 고정 (v11 T4와 같은 fp16 autocast + GradScaler)
설정 덮어쓰기 (CFG): deb_grad_ckpt=True, deb_stage1_ckpt_min=30, deb_stage1_budget_h=14, deb_stage2_budget_h=2.0, deb_val_points=[10, 10],
  deb_file_tag = 군마다 v14h49_H49 / v14h49_C (곡선 deb_curve_v14h49_<군>.csv, 가중치 ntl_deb_v14h49_<군>_stage1.pt / _stage1b.pt).
레시피 (설계 3.1): Stage 1 lr 2e-5 (헤드 ×20) warmup 0.1 seed_offset 0 / Stage 1b lr 1e-5 warmup 0.05 seed_offset 1 / 둘 다 군의 N행 1 epoch,
  라벨 균형 행 가중(deb_pool_balance), 검증 = train 2,699행 전체 10점, 체크포인트 30분마다(끝나면 지움). 단계마다 save_deb -> load_deb(fp16 반올림).
  Stage 2 = H35 3.1절: 학습 직전 torch·cuda·numpy·random 시드 s, seed_offset s − 42, Stage 1b 상태(fp32 CPU 사본)에서 다시 시작.
시작점: 군마다 모델을 만들기 직전 torch.manual_seed(42)·cuda.manual_seed_all(42)·np.random.seed(42)·random.seed(42) ->
  build_deberta(BUILD_DIR). BUILD_DIR = out/v14/H49/base/h49_build: 사전학습 폴더의 config.json·pytorch_model.bin과 v11 토크나이저
  (out/v11/H4/kaggle_ds/ntl_deb_base의 tokenizer.json·tokenizer_config.json)를 가리키는 심볼릭 링크 폴더. 가중치가 있으므로 from_pretrained.
  (사전학습 폴더의 spm.model은 이 venv에서 AutoTokenizer로 못 읽음: protobuf·tiktoken 없음.)
점검: R2 토크나이저(사전학습 spm.model을 sentencepiece로 직접 읽은 id vs v11 토크나이저 id, train 2,699행), R5 사전 점검(두 번 만든 시작 모델의
  가중치·train 검증 손실·BA가 같은지; 실제 R5는 두 군 곡선의 0스텝 줄), grad ckpt 확인(학습 모드 첫 forward에서 backbone의 gradient_checkpointing
  모듈 수·training 플래그를 기록).
환경 변수: NTL_INPUT=data, NTL_WORK=out/v14/H49, NTL_FOLD_REF=analysis_v4/oof_v4.npz, H49_ARMS(점검용, 기본 H49,C), H49_TOK_DIFF_OK(R2 토크나이저
  차이 허용 행 수, 기본 0 = 다르면 멈춤).
"""
import builtins
import gc
import hashlib
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
T_START = time.time()
BASE_DIR = ROOT / "out/v14/H49/base/deberta-v3-large"
BASE_MD5 = "917265658911f15661869fc4c06bb23c"
TOK_DIR = ROOT / "out/v11/H4/kaggle_ds/ntl_deb_base"
BUILD_DIR = ROOT / "out/v14/H49/base/h49_build"
V11_OOF_MD5 = "0a60a248727c24690b0f29f8a5097108"
ARMS = ["H49", "C"]
SEEDS = (42, 1042)
STAGES = [("stage1", dict(lr=2e-5, warmup=0.1, seed_offset=0)), ("stage1b", dict(lr=1e-5, warmup=0.05, seed_offset=1))]

CELL_KEYS = [("setup", "import gc, glob, json"), ("data", "COMP = locate_competition_dir()"), ("folds", "cv_folds = list("),
             ("lora_defs", "import torch\nfrom torch import nn"), ("deb_defs", "# v11-H4: 파일 이름을 deb_file_tag로")]

FOLD_CELL = '''cv_folds = list(StratifiedGroupKFold(CFG["n_folds"], shuffle=True, random_state=CFG["seed"]).split(train, y, groups))
# h49_gpu.py (h30_gpu.py와 같음): fold는 Kaggle 커널의 분할(oof_v4.npz의 fold)을 그대로 씁니다 (quick_cv는 하지 않음).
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
POOL_NEW = 'pool_path = None  # h49_gpu.py: 풀은 군 데이터(arms.npz)를 직접 넣음'
PLT_OLD = "import matplotlib.pyplot as plt\n"
PLT_NEW = "plt = None  # h49_gpu.py: 그림을 그리지 않음 (이 PC venv에 matplotlib 없음)\n"
AMP_OLD = "amp = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16"
AMP_NEW = "amp = torch.float16  # h49_gpu.py: v11(T4)과 같은 fp16 autocast + GradScaler로 고정"
CFG_OVERRIDE = dict(deb_grad_ckpt=True, deb_stage1_ckpt_min=30, deb_stage1_budget_h=14.0, deb_stage2_budget_h=2.0, deb_val_points=[10, 10],
                    deb_file_tag="v14h49_H49")


def say(*a):
    print(f"[{(time.time() - T_START) / 60:6.1f}분]", *a, flush=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def set_env_defaults(work=None):
    d = dict(NTL_INPUT=str(ROOT / "data"), NTL_WORK=str(work or ROOT / "out/v14/H49"), NTL_FOLD_REF=str(ROOT / "analysis_v4/oof_v4.npz"))
    for k, v in d.items():
        if k == "NTL_WORK" and work is not None:
            os.environ[k] = v
        else:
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
    """노트북 셀을 차례로 exec. 설정 셀 뒤에 CFG를 덮어쓰고, 줄 3개를 치환합니다(h30_gpu.py와 같음)."""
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
                print("h49_gpu.py CFG 덮어쓰기:", ov, flush=True)
    g["device"] = g["pick_device"]()
    g["holdout_idx"] = g["cv_folds"][0][1]
    return g


def set_all_seeds(s, torch, np):
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    np.random.seed(s)
    random.seed(s)


def set_arm(g, arm):
    """군의 파일 이름 (deb_file_tag, 곡선)."""
    tag = f"v14h49_{arm}"
    g["CFG"]["deb_file_tag"] = tag
    g["DEB_CURVE_FILE"] = f"deb_curve_{tag}.csv"
    W = g["WORK_DIR"]
    return dict(tag=tag, stage1=W / f"ntl_deb_{tag}_stage1.pt", stage1b=W / f"ntl_deb_{tag}_stage1b.pt",
                ck_stage1=W / f"ntl_deb_{tag}_stage1_ckpt.pt", ck_stage1b=W / f"ntl_deb_{tag}_stage1b_ckpt.pt", curve=W / f"deb_curve_{tag}.csv")


def make_build_dir():
    """사전학습 가중치·config + v11 토크나이저 심볼릭 링크 폴더 (새 폴더, 기존 파일은 건드리지 않음)."""
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    links = {"config.json": BASE_DIR / "config.json", "pytorch_model.bin": BASE_DIR / "pytorch_model.bin",
             "tokenizer.json": TOK_DIR / "tokenizer.json", "tokenizer_config.json": TOK_DIR / "tokenizer_config.json"}
    for n, tgt in links.items():
        p = BUILD_DIR / n
        if p.is_symlink() or p.exists():
            assert p.resolve() == tgt.resolve(), f"{p} -> {p.resolve()} (기대 {tgt})"
        else:
            p.symlink_to(tgt)
    return BUILD_DIR


def tok_check(dtok, texts, max_len):
    """R2 토크나이저: 사전학습 폴더 spm.model(sentencepiece 직접) id = [CLS] + encode[:max_len−2] + [SEP] vs v11 토크나이저 id."""
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(BASE_DIR / "spm.model"))
    b = dtok(list(texts), truncation=True, max_length=max_len)["input_ids"]
    cls_, sep_ = dtok.cls_token_id, dtok.sep_token_id
    a = [[cls_] + sp.encode(s)[:max_len - 2] + [sep_] for s in texts]
    diff_rows = [i for i, (x, z) in enumerate(zip(a, b)) if x != z]
    n_unk = sum(int((sum(1 for t in z if t == dtok.unk_token_id))) for z in b)
    # 다른 행에서 v11이 [UNK]로 낸 문자 (유니코드 이름만, 원문은 내보내지 않음)
    import collections
    import unicodedata
    chars = collections.Counter()
    for i in diff_rows:
        e = dtok(texts[i], truncation=True, max_length=max_len, return_offsets_mapping=True)
        for t, (s0, s1) in zip(e["input_ids"], e["offset_mapping"]):
            if t == dtok.unk_token_id:
                chars.update(f"U+{ord(c):04X} {unicodedata.name(c, '?')}" for c in texts[i][s0:s1])
    return dict(rows=len(texts), same=len(texts) - len(diff_rows), diff_rows=len(diff_rows), v11_unk_tokens=n_unk,
                diff_unk_chars=dict(chars.most_common()), spm_size=sp.get_piece_size(), v11_vocab=len(dtok), cls=cls_, sep=sep_,
                pad=dtok.pad_token_id)


def load_report(model, torch):
    """from_pretrained로 실제 사전학습 가중치를 읽었는지: pytorch_model.bin의 deberta.* 텐서와 backbone state_dict를 전부 비교."""
    sd = torch.load(BASE_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
    bb = {k: v for k, v in model.backbone.state_dict().items()}
    pre = {k[len("deberta."):]: v for k, v in sd.items() if k.startswith("deberta.")}
    missing = sorted(k for k in bb if k not in pre)            # backbone에 있는데 파일에 없음 (새로 초기화됐을 것)
    unused = sorted(k for k in pre if k not in bb)             # 파일에 있는데 backbone이 안 씀
    maxdiff = max(float((bb[k].float().cpu() - pre[k].float()).abs().max()) for k in bb if k in pre)
    other = sorted({k.split(".")[0] for k in sd if not k.startswith("deberta.")})
    head = [k for k in model.state_dict() if not k.startswith("backbone.")]
    del sd, pre
    gc.collect()
    r = dict(backbone_tensors=len(bb), matched=len(bb) - len(missing), missing=missing, unused_in_file=unused, max_abs_diff=maxdiff,
             file_other_prefixes=other, new_head=head)
    r["ok"] = bool(not missing and maxdiff == 0.0)
    return r


class CkptProbe:
    """backbone forward 직전 훅: 학습 모드 첫 호출에서 gradient checkpointing 상태를 기록합니다(읽기만)."""

    def __init__(self, model):
        self.cur, self.seen = None, {}
        self.h = model.backbone.register_forward_pre_hook(self)

    def __call__(self, mod, args):
        if self.cur is not None and mod.training and self.cur not in self.seen:
            mods = [m for m in mod.modules() if hasattr(m, "gradient_checkpointing")]
            on = [m for m in mods if bool(m.gradient_checkpointing)]
            r = dict(training=bool(mod.training), is_gradient_checkpointing=bool(getattr(mod, "is_gradient_checkpointing", False)),
                     n_modules=len(mods), n_on=len(on), on_types=sorted({type(m).__name__ for m in on}),
                     on_training=all(m.training for m in on))
            r["ok"] = bool(r["training"] and r["is_gradient_checkpointing"] and r["n_on"] > 0 and r["on_training"])
            self.seen[self.cur] = r
            say(f"[{self.cur}] grad ckpt 확인 (학습 모드 첫 forward): model.training {r['training']} | is_gradient_checkpointing "
                f"{r['is_gradient_checkpointing']} | gradient_checkpointing 켠 모듈 {r['n_on']}/{r['n_modules']} ({r['on_types']}), 모두 training "
                f"{r['on_training']} -> {'켬' if r['ok'] else '꺼짐(틀림)'}")


def curve_rows(path, name):
    rows = []
    if Path(path).exists():
        for line in open(path):
            if line.startswith(name + ","):
                p = line.strip().split(",")
                rows.append(dict(step=int(p[1]), n_steps=int(p[2]), train_loss=float(p[3]), val_loss=float(p[4]) if p[4] else None,
                                 val_ba=float(p[5]) if p[5] else None, minutes=float(p[6]), skipped=int(p[7]), overflow=int(p[8])))
    return rows


class Run:
    """P0 실행 상태 (로짓 npz, json). ctx로 경로·작은 점검 설정을 바꿀 수 있습니다(selftest_cpu.py)."""

    def __init__(self, ctx):
        import numpy as np
        import torch
        self.np, self.torch, self.ctx = np, torch, ctx
        set_env_defaults(ctx.get("work"))
        g = run_cells(ctx.get("cfg_override"))
        g["np"], g["torch"] = np, torch
        if ctx.get("device"):
            g["device"] = torch.device(ctx["device"])
        self.g = g
        self.W = g["WORK_DIR"]
        self.dev = g["device"]
        self.cuda = self.dev.type == "cuda"
        if ctx.get("require_cuda", True):
            assert self.cuda, "GPU가 필요합니다"
        assert g["CFG"]["seed"] == 42
        self.train, self.y = g["train"], g["y"]
        self.a0, self.b0 = g["cv_folds"][0]
        self.npz, self.json = self.W / "h49_fold0_logits.npz", self.W / "h49_gpu.json"
        self.arrs = dict(ids=self.train.id.astype(str).values[self.b0].astype("U"), y=self.y[self.b0], rows=self.b0)
        if self.npz.exists():
            z = np.load(self.npz)
            assert (z["rows"] == self.b0).all() and (z["y"] == self.y[self.b0]).all()
            self.arrs.update({k: z[k] for k in z.files if k not in ("ids", "y", "rows")})
            say(f"이어 하기: {self.npz.name}에 있는 로짓 {sorted(k for k in self.arrs if k not in ('ids', 'y', 'rows'))}")
        self.info = json.loads(self.json.read_text()) if self.json.exists() else dict(arms={}, runs=[])
        self.info["runs"].append(dict(start=time.strftime("%F %T"), mode=ctx.get("mode")))
        self.bas = g["balanced_accuracy_score"]
        self.val_n = ctx.get("val_n")      # selftest: Stage 1 검증 행 수 줄임 (본 실행 None = 2,699행 전체)
        self.s2_n = ctx.get("s2_n")        # selftest: Stage 2 학습 행 수 줄임 (본 실행 None = 2,159행)

    def save(self):
        np = self.np
        np.savez(str(self.npz) + ".tmp.npz", **self.arrs)
        os.replace(str(self.npz) + ".tmp.npz", self.npz)
        self.info["total_minutes_last_run"] = (time.time() - T_START) / 60
        self.json.write_text(json.dumps(self.info, ensure_ascii=False, indent=1, default=str))

    def build(self, arm):
        torch, np, g = self.torch, self.np, self.g
        set_all_seeds(42, torch, np)
        model, dtok = g["build_deberta"](str(self.ctx["build_dir"]), self.dev)
        g["_dtok"] = dtok
        say(f"[{arm}] 시작 모델: build_deberta({self.ctx['build_dir']}) 직전 torch·cuda·numpy·random 시드 42 | "
            f"헤드 가중치 합 {float(model.head.weight.detach().double().sum()):.10f} | 토크나이저 {type(dtok).__name__} pad {dtok.pad_token_id}")
        if self.ctx.get("check_base", True) and "load_report" not in self.info:
            lr = load_report(model, torch)
            self.info["load_report"] = lr
            say(f"LOAD REPORT: backbone 텐서 {lr['backbone_tensors']}개 중 pytorch_model.bin(deberta.*)과 이름이 맞는 텐서 {lr['matched']}개, "
                f"missing {lr['missing']}, 최대 절대 차이 {lr['max_abs_diff']} | 파일에만 있음(안 씀) {len(lr['unused_in_file'])}개 "
                f"{lr['unused_in_file'][:5]} + 다른 접두 {lr['file_other_prefixes']} | 새로 초기화 = 헤드 {lr['new_head']} -> "
                f"{'사전학습 가중치 읽음' if lr['ok'] else '틀림'}")
            self.save()
            if not lr["ok"]:
                raise SystemExit("LOAD REPORT 어긋남 (사전학습 가중치를 다 읽지 못함)")
        return model, dtok

    def predict_f0(self, model, dtok, key):
        np = self.np
        t = time.time()
        lg = self.g["deb_predict"](model, dtok, self.dev, None, ids_list=self.ids_val)
        self.arrs[key] = lg
        ba = float(self.bas(self.y[self.b0], lg.argmax(1)))
        say(f"[{key}] fold 0 단독 BA {ba:.4f} | NaN/inf 행 {int((~np.isfinite(lg)).any(1).sum())} | 예측 {time.time() - t:.1f}초")
        self.save()
        return ba

    def stage_data(self, arm, df, N):
        g = self.g
        g["pool"] = df
        dp, w = g["deb_stage1_pool"]()
        g["pool"] = None
        assert len(dp) == N, (len(dp), N)
        return dp.text.tolist(), dp.model.map(g["L2I"]).values, w

    def r5_precheck(self):
        """R5 사전 점검: 같은 시드로 시작 모델을 두 번 만들어 가중치와 train 검증 손실·BA가 같은지."""
        if "r5_pre" in self.info:
            say(f"R5 사전 점검: 이미 함 {self.info['r5_pre']}")
            return
        torch, g = self.torch, self.g
        vt, vy = self.val_texts()
        res, states = [], []
        for rep in ARMS:
            model, dtok = self.build(f"R5-{rep}")
            vl, vb = g["deb_val_loss"](model, dtok, self.dev, g["deb_tokenize"](dtok, vt), vy)
            res.append((vl, vb))
            states.append({k: v.detach().float().cpu() for k, v in model.state_dict().items()})
            del model
            gc.collect()
            if self.cuda:
                torch.cuda.empty_cache()
        dmax = max(float((states[0][k] - states[1][k]).abs().max()) if states[0][k].numel() else 0.0 for k in states[0])
        ok = abs(res[0][0] - res[1][0]) <= 1e-4 and abs(res[0][1] - res[1][1]) <= 1e-4 and dmax == 0.0
        self.info["r5_pre"] = dict(val=[list(r) for r in res], state_maxdiff=dmax, ok=bool(ok))
        say(f"R5 사전 점검: 시작 모델 두 번 (군 순서 {ARMS}) train 검증 {len(vy):,}행 손실 {res[0][0]:.6f} / {res[1][0]:.6f}, BA {res[0][1]:.5f} / "
            f"{res[1][1]:.5f} | 가중치 최대 절대 차이 {dmax} -> {'맞음' if ok else '틀림'}")
        del states
        gc.collect()
        self.save()
        if not ok:
            raise SystemExit("R5 사전 점검 어긋남 (S2에 알림)")

    def val_texts(self):
        t, y = self.train.text.tolist(), self.y
        if self.val_n:
            return t[:self.val_n], y[:self.val_n]
        return t, y

    def run_stage(self, arm, st, prm, model, dtok, texts, labels, w, paths, probe):
        torch, g = self.torch, self.g
        name = f"{arm}-{st}"
        probe.cur = name
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        t = time.time()
        fin = g["deb_train_stage"](model, dtok, self.dev, texts, labels, 1, prm["lr"], g["CFG"]["deb_stage1_budget_h"], name, weights=w,
                                   ckpt_path=paths[f"ck_{st}"], val=self.val_texts(), val_points=g["CFG"]["deb_val_points"][0],
                                   warmup_frac=prm["warmup"], seed_offset=prm["seed_offset"])
        probe.cur = None
        secs = time.time() - t
        if not fin:
            raise SystemExit(f"{name}이 시간 예산에 걸려 끝나지 않았습니다. 체크포인트 {paths[f'ck_{st}']}에서 이어 하세요.")
        peak = torch.cuda.max_memory_allocated() / 2**30 if self.cuda else None
        g["save_deb"](model, paths[st].name)
        g["load_deb"](model, paths[st])
        paths[f"ck_{st}"].unlink(missing_ok=True)
        cr = curve_rows(paths["curve"], name)
        rec = dict(secs_this_run=secs, gpu_peak_gib=peak, n_rows=len(texts), curve_first=cr[0] if cr else None, curve_last=cr[-1] if cr else None,
                   grad_ckpt=probe.seen.get(name), file=str(paths[st]), file_md5=md5(paths[st]))
        self.info["arms"].setdefault(arm, {})[st] = rec
        say(f"[{name}] 끝: 이번 실행 {secs / 60:.1f}분 | GPU 최대 {peak if peak is None else round(peak, 2)}GiB | 곡선 마지막 "
            f"{rec['curve_last']} | 저장 {paths[st].name} (md5 {rec['file_md5']}) -> load_deb (fp16 반올림) | 체크포인트 지움")
        self.save()
        return rec

    def run_arm(self, arm, df, N):
        torch, np, g = self.torch, self.np, self.g
        paths = set_arm(g, arm)
        t_arm = time.time()
        say(f"===== 군 {arm}: N {N:,} | 파일 태그 {paths['tag']} =====")
        need_s1b = not paths["stage1b"].exists()
        need_keys = [f"S1_{arm}", f"S1b_{arm}"] + [f"{arm}_{s}" for s in self.seeds]
        if not need_s1b and all(k in self.arrs for k in need_keys):
            say(f"[{arm}] 모두 끝남 (Stage 1b 가중치와 로짓 {need_keys}) -> 건너뜀")
            return
        model, dtok = self.build(arm)
        probe = CkptProbe(model)
        texts = labels = w = None
        if need_s1b:
            texts, labels, w = self.stage_data(arm, df, N)
            if paths["stage1"].exists():
                say(f"[{arm}] 저장된 Stage 1 가중치 사용: {paths['stage1']} (md5 {md5(paths['stage1'])})")
                g["load_deb"](model, paths["stage1"])
            else:
                self.run_stage(arm, "stage1", dict(STAGES)["stage1"], model, dtok, texts, labels, w, paths, probe)
            if f"S1_{arm}" not in self.arrs:
                self.predict_f0(model, dtok, f"S1_{arm}")
            self.run_stage(arm, "stage1b", dict(STAGES)["stage1b"], model, dtok, texts, labels, w, paths, probe)
        else:
            if f"S1_{arm}" not in self.arrs:
                g["load_deb"](model, paths["stage1"])
                self.predict_f0(model, dtok, f"S1_{arm}")
            say(f"[{arm}] 저장된 Stage 1b 가중치 사용: {paths['stage1b']} (md5 {md5(paths['stage1b'])})")
            g["load_deb"](model, paths["stage1b"])
        del texts, labels, w
        gc.collect()
        if f"S1b_{arm}" not in self.arrs:
            self.predict_f0(model, dtok, f"S1b_{arm}")
        s1b_state = g["deb_state"](model, half=False)
        CFG, train, y = g["CFG"], self.train, self.y
        a, b = self.a0, self.b0
        if self.s2_n:
            a = a[:self.s2_n]
        for seed in self.seeds:
            key = f"{arm}_{seed}"
            if key in self.arrs:
                say(f"[{key}] 저장된 로짓 있음 -> 건너뜀")
                continue
            name = f"{arm}-stage2-fold0-s{seed}"
            model.load_state_dict(s1b_state)
            set_all_seeds(seed, torch, np)
            probe.cur = name
            if self.cuda:
                torch.cuda.reset_peak_memory_stats()
            t = time.time()
            fin = g["deb_train_stage"](model, dtok, self.dev, train.text.values[a].tolist(), y[a], CFG["deb_stage2_epochs"], CFG["deb_stage2_lr"],
                                       CFG["deb_stage2_budget_h"], name, val=(train.text.values[b].tolist(), y[b]),
                                       val_points=CFG["deb_val_points"][1], seed_offset=seed - 42)
            probe.cur = None
            secs = time.time() - t
            if not fin:
                raise SystemExit(f"{name}이 시간 예산에 걸려 끝나지 않았습니다.")
            peak = torch.cuda.max_memory_allocated() / 2**30 if self.cuda else None
            ba = self.predict_f0(model, dtok, key)
            cr = curve_rows(paths["curve"], name)
            self.info["arms"][arm][f"stage2_s{seed}"] = dict(secs=secs, gpu_peak_gib=peak, curve_last=cr[-1] if cr else None, ba_f0=ba,
                                                              grad_ckpt=probe.seen.get(name))
            say(f"[{name}] Stage 2 {secs / 60:.1f}분 | GPU 최대 {peak if peak is None else round(peak, 2)}GiB | 곡선 마지막 {cr[-1] if cr else None}")
            self.save()
        self.info["arms"][arm]["arm_secs_last_run"] = time.time() - t_arm
        probe.h.remove()
        del model, s1b_state
        gc.collect()
        if self.cuda:
            torch.cuda.empty_cache()
        self.save()


def run_p0(ctx):
    """P0 (설계 3.4절 2번). ctx: build_dir, arms_frames(점검용, 없으면 arms.npz), arms 순서, seeds, work, device, val_n, s2_n, tok_check."""
    import numpy as np
    import torch
    import h49_data as HD
    R = Run(ctx)
    g = R.g
    R.seeds = tuple(ctx.get("seeds", SEEDS))
    CFG = g["CFG"]
    say("GPU:" if R.cuda else "장치:", torch.cuda.get_device_name(0) if R.cuda else R.dev, "| torch", torch.__version__, "| transformers",
        __import__("transformers").__version__, "| deb_amp", CFG["deb_amp"], "(치환: float16 고정) | grad ckpt", CFG["deb_grad_ckpt"],
        "| stage1 ckpt", CFG["deb_stage1_ckpt_min"], "분 | stage1 budget", CFG["deb_stage1_budget_h"], "| stage2 budget", CFG["deb_stage2_budget_h"],
        "| val points", CFG["deb_val_points"], "| 배치", CFG["deb_batch_size"], "× 누적", CFG["deb_grad_accum"], "| CPU 스레드", torch.get_num_threads(),
        "| PYTORCH_CUDA_ALLOC_CONF", os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
    if ctx.get("check_base", True):
        bm = md5(BASE_DIR / "pytorch_model.bin")
        say(f"사전학습 가중치 {BASE_DIR / 'pytorch_model.bin'} md5 {bm} (기대 {BASE_MD5}) -> {'같음' if bm == BASE_MD5 else '다름'}")
        assert bm == BASE_MD5
        make_build_dir()
        say(f"BUILD_DIR {BUILD_DIR}: " + ", ".join(f"{p.name} -> {p.resolve()}" for p in sorted(BUILD_DIR.iterdir())))
    if ctx.get("check_v11", True):
        v11p = ROOT / "out/v11/H4/ntl_deb_v11h4_oof.npz"
        assert md5(v11p) == V11_OOF_MD5
        zv = np.load(v11p)
        fref = np.load(os.environ["NTL_FOLD_REF"], allow_pickle=True)["fold"]
        assert (zv["ids"] == R.train.id.astype(str).values).all() and (zv["fold"] == fref).all() and (np.where(fref == 0)[0] == R.b0).all()
        say(f"fold 0 = oof_v4 fold 0 = V11 OOF fold 0: {len(R.b0)}행 (학습 {len(R.a0)}행) | V11 fold 0 단독 BA "
            f"{R.bas(R.y[R.b0], zv['oof'][R.b0].argmax(1)):.4f}")
    if "arms_frames" in ctx:
        frames, N = ctx["arms_frames"], ctx["N"]
    else:
        frames, N = HD.arm_frames(R.W / "arms.npz", tr=R.train, say=say)
    say("군 라벨별 행 수: " + " | ".join(f"{a} " + str(np.bincount(frames[a].model.map(g["L2I"]).values, minlength=g["K"]).tolist()) for a in frames))
    R.info["N"] = int(N)
    # 토크나이저 (R2)
    from transformers import AutoTokenizer
    dtok0 = AutoTokenizer.from_pretrained(str(ctx["build_dir"]))
    if ctx.get("tok_check", True):
        tc = tok_check(dtok0, R.train.text.tolist(), CFG["deb_max_len"])
        R.info["tok_check"] = tc
        allow = int(os.environ.get("H49_TOK_DIFF_OK", "0"))
        say(f"R2 토크나이저: train {tc['rows']:,}행 중 사전학습 spm.model(sentencepiece) id와 v11 토크나이저 id가 같은 행 {tc['same']:,}, 다른 행 "
            f"{tc['diff_rows']} (허용 {allow}) | v11 [UNK] 토큰 {tc['v11_unk_tokens']} | spm 조각 {tc['spm_size']:,}, v11 어휘 {tc['v11_vocab']:,} | "
            f"[CLS] {tc['cls']} [SEP] {tc['sep']} [PAD] {tc['pad']} | 다른 행에서 v11이 [UNK]로 낸 문자 {tc['diff_unk_chars']}")
        if tc["diff_rows"] > allow:
            raise SystemExit("R2 토크나이저 어긋남 (S2에 ask)")
    R.ids_val = g["deb_tokenize"](dtok0, R.train.text.values[R.b0])
    g["_dtok"] = dtok0
    if ctx.get("r5_pre", True):
        R.r5_precheck()
    for arm in ctx.get("arms", ARMS):
        R.run_arm(arm, frames[arm], N)
    # R5 (실제): 두 군 Stage 1 곡선 0스텝 줄
    r5 = {}
    for arm in ctx.get("arms", ARMS):
        cr = curve_rows(set_arm(g, arm)["curve"], f"{arm}-stage1")
        r5[arm] = cr[0] if cr else None
    if all(r5.get(a) for a in ARMS):
        d_l = abs(r5["H49"]["val_loss"] - r5["C"]["val_loss"])
        d_b = abs(r5["H49"]["val_ba"] - r5["C"]["val_ba"])
        ok = r5["H49"]["step"] == r5["C"]["step"] == 0 and d_l <= 1e-4 and d_b <= 1e-4
        R.info["R5"] = dict(H49=r5["H49"], C=r5["C"], d_loss=d_l, d_ba=d_b, ok=bool(ok))
        say(f"R5 두 군 Stage 1 0스텝 검증: H49 손실 {r5['H49']['val_loss']} BA {r5['H49']['val_ba']} | C 손실 {r5['C']['val_loss']} BA {r5['C']['val_ba']} "
            f"| 차이 {d_l:.2e} / {d_b:.2e} (≤ 1e-4) -> {'맞음' if ok else '틀림'}")
    R.info["total_minutes"] = (time.time() - T_START) / 60
    R.save()
    say(f"저장: {R.npz} (md5 {md5(R.npz)}), {R.json} | 키 {sorted(R.arrs)}")
    return R


def main_p0():
    run_p0(dict(mode="p0", build_dir=BUILD_DIR, arms=[a for a in os.environ.get("H49_ARMS", ",".join(ARMS)).split(",")]))
    say(f"== H49 P0 GPU DONE == {(time.time() - T_START) / 60:.1f}분")


def main_main():
    """설계 6장 (S2 지시 뒤에만): 군마다 저장한 Stage 1b에서 Stage 2 fold 1~4 × 시드 42·1042. fold 0은 P0 로짓. 이어 하기 가능."""
    import numpy as np
    import torch
    R = Run(dict(mode="main", build_dir=BUILD_DIR))
    g, W = R.g, R.W
    CFG, train, y = g["CFG"], R.train, R.y
    make_build_dir()
    p0 = np.load(R.npz)
    N, K = len(y), g["K"]
    fold_of = np.zeros(N, dtype=int)
    for k, (_, b) in enumerate(g["cv_folds"]):
        fold_of[b] = k
    assert (p0["rows"] == R.b0).all()
    keys = [f"{a}_{s}" for a in ARMS for s in SEEDS]
    part = W / "h49_main_partial.npz"
    if part.exists():
        z = np.load(part)
        oof = {k: z[k].astype(np.float32) for k in keys}
        done = [str(v) for v in z["done"]]
        say("이어 하기: 끝난 (군_시드, fold)", done)
    else:
        oof = {k: np.zeros((N, K), dtype=np.float32) for k in keys}
        done = []
    for k in keys:
        oof[k][R.b0] = p0[k]
    info = json.loads((W / "h49_main.json").read_text()) if (W / "h49_main.json").exists() else dict(runs={})
    for arm in ARMS:
        paths = set_arm(g, arm)
        model, dtok = R.build(arm)
        g["load_deb"](model, paths["stage1b"])
        say(f"[{arm}] Stage 1b {paths['stage1b']} md5 {md5(paths['stage1b'])}")
        s1b_state = g["deb_state"](model, half=False)
        for seed in SEEDS:
            for k in range(1, CFG["n_folds"]):
                key = f"{arm}_{seed}_{k}"
                if key in done:
                    continue
                a, b = g["cv_folds"][k]
                name = f"{arm}-stage2-fold{k}-s{seed}"
                model.load_state_dict(s1b_state)
                set_all_seeds(seed, torch, np)
                torch.cuda.reset_peak_memory_stats()
                t = time.time()
                fin = g["deb_train_stage"](model, dtok, R.dev, train.text.values[a].tolist(), y[a], CFG["deb_stage2_epochs"], CFG["deb_stage2_lr"],
                                           CFG["deb_stage2_budget_h"], name, val=(train.text.values[b].tolist(), y[b]),
                                           val_points=CFG["deb_val_points"][1], seed_offset=seed - 42)
                if not fin:
                    raise SystemExit(f"{name}이 시간 예산에 걸려 끝나지 않았습니다.")
                secs = time.time() - t
                oof[f"{arm}_{seed}"][b] = g["deb_predict"](model, dtok, R.dev, train.text.values[b])
                ba = float(R.bas(y[b], oof[f"{arm}_{seed}"][b].argmax(1)))
                info["runs"][key] = dict(secs=secs, gpu_peak_gib=torch.cuda.max_memory_allocated() / 2**30, ba=ba,
                                         curve_last=(curve_rows(paths["curve"], name) or [None])[-1])
                say(f"[{name}] {secs / 60:.1f}분 | 단독 BA {ba:.4f} | GPU 최대 {info['runs'][key]['gpu_peak_gib']:.2f}GiB")
                done.append(key)
                np.savez(str(part) + ".tmp.npz", done=np.array(done), **oof)
                os.replace(str(part) + ".tmp.npz", part)
                (W / "h49_main.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str))
        del model, s1b_state
        gc.collect()
        torch.cuda.empty_cache()
    ids = train.id.astype(str).values.astype("U")
    for k in keys:
        fn = W / f"ntl_deb_v14h49_{k}_oof.npz"
        np.savez(fn, oof=oof[k], ids=ids, y=y, fold=fold_of)
        say(f"{k}: OOF 단독 BA {R.bas(y, oof[k].argmax(1)):.4f} | 저장 {fn} (md5 {md5(fn)})")
    say(f"== H49 MAIN GPU DONE == {(time.time() - T_START) / 60:.1f}분")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    assert mode in ("p0", "main"), mode
    try:
        main_p0() if mode == "p0" else main_main()
    except BaseException:
        traceback.print_exc()
        print("== H49 FAIL ==", flush=True)
        sys.exit(1)
