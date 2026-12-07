"""v17-H1 커널 CPU 점검 (design.md 11.5): H9 + H11 + V17H1 제출 커널(틀)을 작은 가짜 모델로 처음부터 끝까지 돌립니다. v18-H2 smoke_ll.py 사본(Llama 자리 → 둘째 14B).

- 8B 자리(H9): (b″)·H7 점검과 같은 작은 무작위 Qwen3 18층(out/v12/H4/cpu_check/tiny_qwen3). 14B 자리 둘(H11·V17H1): 같은 작은 무작위 Qwen3 40층(hidden 32, seed 0).
  DeBERTa·교차 인코더: 작은 무작위 DeBERTa. 구조 assert는 NTL_H3K_CPU_CHECK=1로 이 점검에서만 끕니다. CPU라 계산은 fp32입니다.
- 4B 어댑터·H3m 어댑터는 입력에 두지 않습니다(커널이 읽지 않아야 함). H3m OOF 파일만 둡니다(fold 표).
- 가짜 H11 어댑터 5개(seed 14000+k)·가짜 V17H1 어댑터 5개(seed 17000+k, 데이터셋 ntl-v17-h1-weights), OOF = 진짜 H9 OOF 바탕에 fold 0·1 행만 그 어댑터로 계산.
경우: W(진짜 파일), A(전체: 14B 둘 다 fold 3 = R22), RP(바꾸기: h14_run False), R(V17H1 일치 미달), T(H11이 V17H1 몫을 남김 → H11 k=1), T0(시간 없음),
      E(V17H1 어댑터 없음), X(14B 몸통 없음 → 14B 둘 다 없음), Z(V17H1 test 비정상 fold 뺌), F(V17H1 스레드 실패), H(H9 없음), Z0(셋 다 없음 → 실패),
      B(몸통 찾기), D(채점 재실행 240행, 장치 하나)
사용: <torch가 있는 python> -I smoke_k.py <작업 폴더(새 폴더)>   (커널은 kernel_k_standin, NTL_K_KERNEL=real이면 kernel_k)
"""
import contextlib, hashlib, io, json, os, shutil, sys, threading, time
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
ROOT = Path(__file__).resolve().parents[3]
WORK = Path(sys.argv[1]).resolve()
KD = "kernel_k" if os.environ.get("NTL_K_KERNEL") == "real" else "kernel_k_standin"
NB = ROOT / f"analysis_v17/H1_14b_ep2/kernel/{KD}/ntl-v17-h1-k.ipynb"
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
os.environ["MPLBACKEND"] = "Agg"
MODEL = WORK / "tiny_qwen3"
shutil.copytree(ROOT / "out/v12/H4/cpu_check/tiny_qwen3", MODEL)
DEB = ROOT / "out/v11/H4/smoke/tiny_base"
INP = WORK / "input"
DS = INP / "datasets/blkbeansoymilk"
WDS = DS / "ntl-v15-h3k-weights"
XDS = DS / "ntl-v15-h3s-xenc"
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


class Tee(io.TextIOBase):
    def __init__(self, buf):
        self.buf = buf

    def write(self, s):
        sys.__stdout__.write(s)
        self.buf.write(s)
        return len(s)

    def flush(self):
        sys.__stdout__.flush()


def rss_gb():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM"):
            return int(line.split()[1]) / 2**20


nb = json.load(open(NB, encoding="utf-8"))
CODE = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}


def cell(prefix):
    hits = [i for i, s in CODE.items() if s.startswith(prefix)]
    assert len(hits) == 1, (prefix, hits)
    return hits[0]


IREAD, IRUN, IH9 = cell("# v15-H3s(H3k 판독기 셀"), cell("# v17-H1: H3m 실행 부분을 뺌"), cell("# v15-H3s(b″): H9 판독기 test 추론")
IH14, IH17, ISUM = cell("# v16-H7: 14B(H11) 판독기 test 추론"), cell("# v17-H1: 둘째 14B(V17H1) 판독기 test 추론"), cell("# v15-H3s: 요약")
IDEB, IXD, I4B = cell("# v11-H4 제출: DeBERTa 가중치만 H4로"), cell("# v15-B3k: X 슬롯 재분배 정의"), cell("# v17-H1: 4B(v9 LoRA) 추론을 뺌")
assert IRUN == IREAD + 1 and IH9 == IRUN + 2 and IH14 == IH9 + 2 and IH17 == IH14 + 2 and IDEB < IREAD and I4B < IDEB and CODE[18].startswith("import torch")
assert CODE[IH17] == (ROOT / "analysis_v17/H1_14b_ep2/kernel/k_cell_h17.py").read_text(encoding="utf-8")
SPLIT = {IH14: "\nh14_use = False\n", IH17: "\nh17_use = False\n"}
assert all(CODE[i].count(m) == 1 for i, m in SPLIT.items())
print(f"노트북 {NB.relative_to(ROOT)}: 셀 {len(nb['cells'])}개, 4B 자리 {I4B}, 판독기 {IREAD}, 준비 {IRUN}, H9 {IH9}, H11 {IH14}, V17H1 {IH17}, 요약 {ISUM} | md5 {hashlib.md5(NB.read_bytes()).hexdigest()}")

import torch  # noqa: E402
from transformers import Qwen3Config, Qwen3Model  # noqa: E402

cpu = torch.device("cpu")
# 작은 14B 자리: 40층 무작위 Qwen3 (hidden 32, seed 0), 토크나이저는 작은 18층과 같은 파일
TINY14 = WORK / "tiny14"
c0 = json.load(open(MODEL / "config.json"))
c0 = {k: v for k, v in c0.items() if k not in ("dtype", "transformers_version", "architectures")}
c0.update(num_hidden_layers=40, layer_types=["full_attention"] * 40, max_window_layers=40)
torch.manual_seed(0)
Qwen3Model(Qwen3Config(**c0)).save_pretrained(TINY14, safe_serialization=True)
for f in ("tokenizer.json", "tokenizer_config.json"):
    shutil.copy(MODEL / f, TINY14 / f)

# ================================================================ 입력 폴더
(INP / "competitions/name-that-llm").mkdir(parents=True)
for f in ["train.csv", "test.csv", "sample_submission.parquet"]:
    os.symlink(ROOT / "data/name-that-llm" / f, INP / "competitions/name-that-llm" / f)
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
train["text"] = train["text"].astype(str)
test_df = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
test_texts = test_df.text.fillna("").astype(str).values
px_all = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
size = px_all.groupby("prompt_key").size().sort_values(ascending=False, kind="stable")
keys_d, n = [], 0
for kk, v in size.items():   # 지문이 많은 프롬프트부터 약 240행 = D의 가짜 test
    if n >= 240:
        break
    keys_d.append(kk)
    n += v
dtest = px_all[px_all.prompt_key.isin(keys_d)].reset_index(drop=True)

os.environ.update(NTL_CFG=json.dumps(dict(force_lora=True, h3s_devices=["cpu", "cpu"])), NTL_INPUT=str(INP), NTL_BASE_MODEL=str(MODEL), NTL_DEB_MODEL=str(DEB),
                  NTL_H14_BASE=str(TINY14), NTL_H3K_CPU_CHECK="1", NTL_WORK=str(WORK / "prep"), CUDA_VISIBLE_DEVICES="")
(WORK / "prep").mkdir()
H11DS = DS / "ntl-v15-h11-weights"
H11DS.mkdir(parents=True)
TOK11 = ROOT / "out/v15/H9/smoke/tok8b"
for f_, (g_, m_) in {"ntl_v15h11_tokenizer.json": ("tokenizer.json", "3f99a313c3754208a7f3acfccadc53cd"),
                     "ntl_v15h11_tokenizer_config.json": ("tokenizer_config.json", "5a655ca7878bcd7dd398020de8f7df9b")}.items():
    assert hashlib.md5((TOK11 / g_).read_bytes()).hexdigest() == m_
    shutil.copy(TOK11 / g_, H11DS / f_)
P = {"__name__": "__prep__"}
with contextlib.redirect_stdout(io.StringIO()):
    for i in [8, 18, IDEB, IXD]:
        exec(compile(CODE[i], f"<prep cell {i}>", "exec"), P)
    P8 = dict(P)
    exec(compile(CODE[IREAD], "<prep reader>", "exec"), P8)
    pm, ptok, pinfo = P8["h3k_build"](str(MODEL), cpu, "cpu")
    PX = dict(P8, H3=dict(marks={}, notes=[]), h3k_mark=lambda *a: None, devs=[cpu, cpu], train=train)
    exec(compile(CODE[IH14].split(SPLIT[IH14], 1)[0], "<prep 14B defs>", "exec"), PX)
    m14, tok14, info14, _ = PX["h14_build"](str(TINY14), "cpu", [cpu])
    exec(compile(CODE[IH17].split(SPLIT[IH17], 1)[0], "<prep V17H1 defs>", "exec"), PX)
    m17, tok17, info17, _ = PX["h17_build"](str(TINY14), "cpu", [cpu])
CFGP, LABELS = P8["CFG"], P8["LABELS"]
C14, C17 = CFGP["h14"], CFGP["h17"]
L2I = {l: i for i, l in enumerate(LABELS)}
y = train.model.map(L2I).values
k14 = frozenset(n_ for n_, p in m14.named_parameters() if p.requires_grad)
k17 = frozenset(n_ for n_, p in m17.named_parameters() if p.requires_grad)
check("P1 작은 14B 판독기 둘 = L27A(남긴 층 27, LoRA 108, 깊이 8개), 학습 파라미터 이름 같음(trunk·norms·head); V17H1 설정 = H11 설정에서 file·oof_file만 다름",
      info14["keep"] == 27 and info14["n_lora"] == 108 and info17["keep"] == 27 and info17["n_lora"] == 108 and k14 == k17 and {n_.split(".")[0] for n_ in k14} == {"trunk", "norms", "head"}
      and {k: v for k, v in C17.items() if k not in ("file", "oof_file")} == {k: v for k, v in C14.items() if k not in ("file", "oof_file")}
      and C17["file"] == "ntl_lora_v17h1_fold{k}_s42.pt" and C17["oof_file"] == "ntl_lora_v17h1_oof.npz"
      and CFGP["r22_h14_folds"] == 3 and CFGP["r22_h17_folds"] == 3 and CFGP["h14_next"] == "h17" and CFGP["h17_next"] is None and CFGP["h17_run"] is True,
      f"H11 {info14['keep']}/{info14['n_lora']} V17H1 {info17['keep']}/{info17['n_lora']} h14_run {CFGP['h14_run']}")

# ================================================================ W. 진짜 파일
print("\n== W 점검 (진짜 가중치 파일) ==")
K14 = ("echo_input", "echo_sep", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id")
WANT14 = dict({k: CFGP[k] for k in K14}, **{k: C14[k] for k in ("struct", "keep_layers", "depths", "lora_pool_mode")})
for nm, pat in (("H11", "out/v15/H11/run_main/ntl_lora_v15h11_fold{k}_s42.pt"), ("V17H1", "out/v17/H1/run_main/ntl_lora_v17h1_fold{k}_s42.pt")):
    real = [ROOT / pat.format(k=k) for k in range(5)]
    if all(p.exists() for p in real):
        rr = []
        for k, p in enumerate(real):
            ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
            rr.append(frozenset(ck["state"]) == k14 and sum(v.numel() for v in ck["state"].values()) == C14["trainable"]
                      and {k_: ck["cfg"].get(k_) for k_ in WANT14} == WANT14 and list(ck["labels"]) == LABELS and (int(ck["seed"]), int(ck["fold"])) == (42, k))
            del ck
        check(f"W {nm} 진짜 어댑터 5개: 키 이름 = 커널 14B 판독기(작은 40층), 학습 파라미터 14,974,994, cfg(L27A·깊이·echo·full)·라벨·seed 42·fold = 커널이 보는 값", all(rr), str(rr))
    else:
        print(f"W {nm} 진짜 어댑터 아직 없음 (틀 점검): 건너뜀")

# ================================================================ 가짜 가중치
WDS.mkdir(parents=True)   # H3m: OOF 파일만 (fold 표). 어댑터는 두지 않음 (커널이 읽지 않아야 함)
os.symlink(ROOT / "out/v15/H3/oof.npz", WDS / "ntl_lora_v15h3m_s42_oof.npz")
os.symlink(ROOT / "out/v15/H3/s1042/oof_mean2.npz", WDS / "ntl_lora_v15h3m_mean2_oof.npz")
fold_pc = np.load(ROOT / "out/v15/H3/oof.npz")["fold"].astype(int)
CFG_KEYS = ("struct", "echo_input", "echo_sep", "keep_layers", "depths", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id", "lora_pool_mode")
# 가짜 H9 (b″·H7 점검과 같음)
H9DS = DS / "ntl-v15-h9-weights"
H9DS.mkdir(parents=True)
C9 = CFGP["h3s_h9"]
zb = np.load(ROOT / "out/v15/H3/s1042/oof.npz")
oof9 = zb["oof"].astype(np.float32).copy()
AD9 = {}
for k in range(5):
    g = torch.Generator().manual_seed(9000 + k)
    state = {n_: torch.randn(p.shape, generator=g) * 0.05 for n_, p in pm.named_parameters() if p.requires_grad}
    AD9[k] = H9DS / C9["file"].format(k=k)
    torch.save({"state": state, "cfg": {k_: CFGP[k_] for k_ in CFG_KEYS}, "labels": LABELS, "seed": 42, "fold": k}, AD9[k])
    with contextlib.redirect_stdout(io.StringIO()):
        P8["h3k_load_adapter"](pm, AD9[k], seed=42, fold=k)
        if k in (0, 1):
            oof9[fold_pc == k] = P8["predict_logits"](pm, ptok, cpu, train.text.values[fold_pc == k], tag="prep")
np.savez(H9DS / C9["oof_file"], oof=oof9, y=zb["y"], fold=zb["fold"], ids=zb["ids"], labels=zb["labels"])
z9r = np.load(ROOT / "out/v15/H9/ntl_lora_v15h9_oof.npz")
V17DS = DS / "ntl-v17-h1-weights"
V17DS.mkdir(parents=True)


def fake14(dsdir, cfgc, seed0, extra):
    """가짜 14B 어댑터 5개와 OOF (바탕 진짜 H9 OOF, fold 0·1 행만 그 어댑터로 계산), fold별 가짜 test·D test 로짓."""
    oof = z9r["oof"].astype(np.float32).copy()
    ad, ft, fd = {}, {}, {}
    for k in range(5):
        g = torch.Generator().manual_seed(seed0 + k)
        state = {n_: torch.randn(p.shape, generator=g) * 0.05 for n_, p in m14.named_parameters() if p.requires_grad}
        ad[k] = dsdir / cfgc["file"].format(k=k)
        torch.save({"state": state, "cfg": dict(WANT14, **extra), "labels": LABELS, "seed": 42, "fold": k}, ad[k])
        with contextlib.redirect_stdout(io.StringIO()):
            PX["h14_load_adapter"](m14, ad[k], fold=k)
            if k in (0, 1):
                oof[fold_pc == k] = P8["predict_logits"](m14, tok14, cpu, train.text.values[fold_pc == k], tag="prep")
            ft[k] = P8["predict_logits"](m14, tok14, cpu, test_texts, tag="prep")
            fd[k] = P8["predict_logits"](m14, tok14, cpu, dtest.text.astype(str).values, tag="prep")
    np.savez(dsdir / cfgc["oof_file"], oof=oof, test=np.zeros((3, 18), np.float32), y=z9r["y"], fold=z9r["fold"], ids=z9r["ids"], labels=z9r["labels"])
    return ad, ft, fd, oof.astype(np.float64)


AD14, FAKE_TEST14, FAKE_D14, H14_OOF = fake14(H11DS, C14, 14000, dict(main_budget_h=11.0))
AD17, FAKE_TEST17, FAKE_D17, H17_OOF = fake14(V17DS, C17, 17000, dict(main_budget_h=9.0, lora_file_tag="v17h1"))
D4 = DS / "ntl-deberta-v11h4"
D4.mkdir(parents=True)
torch.manual_seed(0)
with contextlib.redirect_stdout(io.StringIO()):
    dm, dtok = P["build_deberta"](str(DEB), cpu)
with torch.no_grad():
    dm.head.weight.normal_(0, 0.5)
torch.save({"state": P["deb_state"](dm), "cfg": {k: v for k, v in CFGP.items() if k.startswith("deb_")}, "labels": LABELS}, D4 / P["DEB_FULL_FILE"])
os.symlink(ROOT / "out/v11/H4/kaggle_ds/ntl_deb_v11h4_oof.npz", D4 / P["DEB_OOF_FILE"])
XDS.mkdir(parents=True)
os.symlink(ROOT / "out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet", XDS / CFGP["b3_x_table"])
for seed in CFGP["b3_x_seeds"]:
    torch.manual_seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        xm_, _ = P["build_deberta"](str(DEB), cpu)
    with torch.no_grad():
        for p in xm_.backbone.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    xe = P["H22XEnc"](xm_.backbone, torch.randn(4, xm_.backbone.config.hidden_size) * 0.5, None)
    torch.save({"state": {k: (v.half() if v.is_floating_point() else v) for k, v in xe.state_dict().items()},
                "cfg": dict(h22_max_len=640, h22_infer_batch=32), "pairs": {n_: list(P["PAIRS"][n_]) for n_ in P["NAMES"]}, "seed": seed}, XDS / CFGP["b3_x_file"].format(seed=seed))
del dm, pm, m14, m17, P, P8, PX
print(f"가짜 입력 폴더: {len([p for p in INP.rglob('*') if p.is_file() or p.is_symlink()])}개 파일 (4B·H3m 어댑터 없음) | {(time.time() - T0) / 60:.1f}분")

PATCH = {}


def run_cells(label, G, idxs, work):
    print(f"\n######## {label}: 셀 {idxs[0]} ~ {idxs[-1]} | 실행 폴더 {work.name} | {(time.time() - T0) / 60:.1f}분", flush=True)
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    buf = io.StringIO()
    err = None
    with contextlib.redirect_stdout(Tee(buf)):
        for i in idxs:
            try:
                if i in SPLIT and PATCH:
                    # 14B 셀: 정의 부분을 돌린 뒤 바꿔 끼우고 실행 부분을 돌림 (바꿔 끼울 함수가 셀 안에서 정의되므로)
                    a_, b_ = CODE[i].split(SPLIT[i], 1)
                    exec(compile(a_, f"<{label} cell {i} 정의>", "exec"), G)
                    G.update({k: v for k, v in PATCH.items() if k.startswith(("h14", "_h14")) == (i == IH14) or k == "find_optional"})
                    exec(compile(SPLIT[i].lstrip("\n") + b_, f"<{label} cell {i} 실행>", "exec"), G)
                else:
                    exec(compile(CODE[i], f"<{label} cell {i}>", "exec"), G)
            except Exception as e:  # noqa: BLE001
                err = e
                print(f"[smoke] {label} 셀 {i} 예외: {type(e).__name__}: {str(e)[:200]}")
                break
            print(f"[smoke] {label} 셀 {i} 끝 | {(time.time() - T0) / 60:.1f}분", flush=True)
    return buf.getvalue(), err


C3 = CFGP["h3s_cfgs"]


def lsm(x, t=1.0):
    x = x / t
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def mix_ok(G, w):
    """LoRA 자리 = lsm(Σ w · lsm(판독기, 각자 OOF 온도)) (H9 → H11 → V17H1, 몫 0은 뺌, 몫 1 하나면 그대로). 블렌드·게이트 입력이 이 값."""
    rd = []
    for k_, o_, t_, T_ in (("H9", "h9_oof", "h9_test", "T_H9"), ("H14", "h14_oof", "h14_test", "T_H14"), ("H17", "h17_oof", "h17_test", "T_H17")):
        if w[k_]:
            rd.append((w[k_], lsm(G[o_], G[T_]), lsm(G[t_], G[T_])))
    if len(rd) == 1 and rd[0][0] == 1:
        eo, et = rd[0][1], rd[0][2]
    else:
        eo, et = lsm(sum(a_ * b_ for a_, b_, _ in rd)), lsm(sum(a_ * c_ for a_, _, c_ in rd))
    return (np.abs(G["lora_lp"] - eo).max() < 1e-9 and np.abs(G["lora_test_lp"] - et).max() < 1e-9 and G["oof_lps"]["lora"] is G["lora_lp"]
            and G["gate_oof_lps"][1] is G["lora_lp"] and G["gate_test_lps"][1] is G["lora_test_lp"] and G["weights"] == {"ng": 0.2, "lora": 0.6, "deb": 0.2}
            and (G["T_H14"] is not None) == bool(w["H14"]) and (G["T_H17"] is not None) == bool(w["H17"]) and G["T_H3M"] is None)


def cfg_ok(cfg, R, tag):
    c = C3[tag]
    return (R["pick"]["cfg"] == tag and cfg["h3s_mix"] == c["mix"] and cfg["b3_x_T"] == c["T_full"] and cfg["h3s_expect"] == c["expect"]
            and R["x_test"]["T"] == c["T_full"] and R["oof_check"]["expect"]["sk"] == c["expect"]["sk"])


def state_ok(txt, err, R_, w_, tag, h14=(0, 1, 2), h17=(0, 1, 2), ref14=None, ref17=None):
    """끝까지 감, 구성 tag, H11·V17H1 씀 여부와 끝낸 fold, test 로짓 = 따로 계산한 fold 평균, 섞기 식, 제출 파일."""
    G_ = G
    r = (err is None and "== H3S DONE ==" in txt and "FAIL ==" not in txt and cfg_ok(G_["_cfg_end"], R_, tag) and mix_ok(G_, C3[tag]["mix"])
         and R_["h14"]["used"] is (h14 is not None) and R_["h17"]["used"] is (h17 is not None) and pd.read_parquet(w_ / "submission.parquet").shape[1] == 2)
    for key, folds, ref, oofv in (("h14", h14, ref14 or FAKE_TEST14, H14_OOF), ("h17", h17, ref17 or FAKE_TEST17, H17_OOF)):
        if folds is not None:
            refm = np.mean([ref[k] for k in folds], axis=0)
            r = r and R_[key]["folds_done"] == list(folds) and np.abs(G_[f"{key}_test"] - refm).max() < 1e-5 and np.abs(G_[f"{key}_oof"] - oofv).max() == 0
        else:
            r = r and G_[f"{key}_oof"] is None
    return bool(r)


MARKS = ["ngram", "deberta", "h3s_start", "prep8", "h9_start", "h9_ready", "h9", "h14_start", "h14_ready", "h14", "h17_start", "h17_ready", "h17", "gate", "xslot", "submission", "end"]
MAIN = "r_h9_h14_h17"
assert MAIN in C3, sorted(C3)
wa = WORK / "run_A"
os.environ["NTL_WORK"] = str(wa)
G = {"__name__": "__main__"}
txt, err = run_cells("A 전체", G, sorted(CODE), wa)
G["_cfg_end"] = dict(G["CFG"])
(WORK / "smoke_k_A_log.txt").write_text(txt, encoding="utf-8")
print("\n== A 점검 ==")
R = json.load(open(wa / "h3s_report.json"))
check("A1 모든 셀이 순서대로 끝남, 끝 표시, 실패 표시 없음", err is None and "== H3S DONE ==" in txt and "FAIL ==" not in txt and "FAILED" not in txt, str(err))
check("A2 구간 표시 순서 (준비 → H9 → H11 → V17H1 → 게이트)", list(R["marks"]) == MARKS, str(list(R["marks"])))
check("A3 4B·H3m 몸통·어댑터를 읽지 않음, lora_oof·lora_test = 0 자리 표시, 몸통 올림 = H9 둘·H11 하나·V17H1 하나",
      "v17-H1: 4B 추론 뺌" in txt and "v17-H1: H3m 추론 뺌" in txt and R["folds"] == [] and not np.any(G["lora_oof"]) and not np.any(G["lora_test"]) and G["h3m_oof"] is None
      and txt.count("[H3K] 판독기 올림") == 2 and txt.count("[H7] 14B 판독기 올림") == 1 and txt.count("[V17] 14B(V17H1) 판독기 올림") == 1
      and [sum(1 for k_ in R["build"] if f"_{n_}_" in k_) for n_ in ("h9", "h14", "h17")] == [2, 1, 1] and len(R["build"]) == 4, str(sorted(R.get("build", {}))))
r14, r17 = R["h14"], R["h17"]
check("A4 R22: H11·V17H1 둘 다 검증 일치 1.0·비정상 0 → 들어가는 fold 5개지만 k = 3 (fold 0·1·2), H11 k 규칙에 V17H1 몫 > 0, V17H1 k 규칙의 뒤 몫 0",
      all(x["used"] is True and x["folds_done"] == [0, 1, 2] and x["k_rule"]["k_fit"] == 5 and x["k_rule"]["k"] == 3 and x["k_rule"]["r22_cap"] == 3 and x["plan"] == {"0": [0, 1, 2]}
          and x["check"]["0"]["fold"] == 0 and x["check"]["0"]["re_top1_agree"] == 1.0 and x["check"]["0"]["re_zero_rows"] == 0 and x["check"]["0"]["re_h_nonfinite"] == 0
          and x["skipped"] == [] and x["dropped"] == [] for x in (r14, r17))
      and r14["k_rule"]["reserve_next_h"] > 0 and r17["k_rule"]["reserve_next_h"] == 0, f"H11 {r14.get('k_rule')} | V17H1 {r17.get('k_rule')}")
s14 = max(r14["k_rule"]["s_per_row"].values())
exp_rsv = (CFGP["r22_next_fixed_s"] + 3 * (3 * s14 + r14["check"]["0"]["load_s"])) / 3600
z17 = np.load(wa / "h7_h17_test_logits.npz")
check("A5 V17H1 fold별 test 로짓 = 따로 계산한 값(1e-5), H11 남긴 몫 = 300초 + 3 x (test 행 x H11 검증 초/행 + 읽기), 숨은 test fold 3개 예상 기록",
      [int(k) for k in z17["fold_k"]] == [0, 1, 2] and all(np.abs(z17["h17_folds"][j] - FAKE_TEST17[k]).max() < 1e-5 for j, k in enumerate((0, 1, 2)))
      and abs(r14["k_rule"]["reserve_next_h"] - exp_rsv) < 1e-9 and set(r14["rerun_est_h_r22"]) == {"4000", "6000"} and set(r17["rerun_est_h_r22"]) == {"4000", "6000"},
      f"남긴 몫 {r14['k_rule']['reserve_next_h'] * 3600:.1f}초 (따로 {exp_rsv * 3600:.1f}초)")
check("A6 구성 r_h9_h14_h17: 가중·X T·OOF 기대값이 CFG에, LoRA 자리 = lsm(w · H9 + w · H11 + w · V17H1), 제출 파일 (3, 2), 알림 없음, 요약 줄",
      state_ok(txt, err, R, wa, MAIN) and R["mix"]["w"] == C3[MAIN]["mix"] and pd.read_parquet(wa / "submission.parquet").shape == (3, 2)
      and R["notes"] == [] and "[H7] 14B: 씀 True" in txt and "[V17] 14B(V17H1): 씀 True" in txt and "[V17] 숨은 test 판독기 추론 합 예상" in txt,
      f"가중 {R['mix']} | OOF 점검 {R['oof_check'].get('ok')} (가짜 V17H1 OOF라 기대값과 다를 수 있음) | 알림 {R['notes']}")

TAIL = [i for i in sorted(CODE) if i >= IRUN]
REST = [i for i in TAIL if i >= IH14]


def reset(work):
    G.update(WORK_DIR=work)
    G["H3"].update(folds=[], skipped=[], notes=[], marks={k: v for k, v in G["H3"]["marks"].items() if k in ("ngram", "deberta")})
    for k in ("build", "folds_done", "oof_check", "oof_x", "test", "recheck", "oof", "env", "segments_s", "submission", "rerun_est_h", "x_test", "xenc",
              "peak_alloc_gib", "peak_alloc_gib_h9", "weights", "dtype_check", "pick", "est_h", "mix", "h9", "h14", "h17"):
        G["H3"].pop(k, None)
    for k in ("h9_oof", "h9_test", "T_H9", "h14_oof", "h14_test", "T_H14", "h17_oof", "h17_test", "T_H17"):
        G.pop(k, None)
    G["BAD_LOGITS"].clear()


def run_split(label, work, before_14=None, patch=None, before_h9=None):
    """준비·H9 실행 셀 → (설정 바꾸기) → H11 셀부터 끝(바꿔 끼우기). 설정·바꿔 끼운 것은 끝나고 되돌림."""
    reset(work)
    save = dict(G["CFG"])
    real_find_ = G["find_optional"]
    if before_h9:
        before_h9()
    t1, e1 = run_cells(label + " (준비·H9)", G, [IRUN, IH9], work)
    G["find_optional"] = real_find_
    if callable(before_14):
        before_14()
    elif before_14:
        G["CFG"].update(before_14)
    olds = {k: G[k] for k in (patch or {}) if k in G}
    PATCH.update(patch or {})
    t2, e2 = (run_cells(label + " (H11 ~ 끝)", G, REST, work) if e1 is None else ("", None))
    PATCH.clear()
    G.update(olds)
    G["_cfg_end"] = dict(G["CFG"])
    G["CFG"].clear()
    G["CFG"].update(save)
    R_ = json.load(open(work / "h3s_report.json")) if (work / "h3s_report.json").exists() else {}
    return t1 + t2, e1 or e2, R_


real_find = G["find_optional"]
real_h14_timed = G["h14_timed_predict"]
real_h17_timed = G["h17_timed_predict"]
print("\n== 경우 점검 ==")

# ---- RP: 바꾸기 (h14_run False) → H11 몸통을 올리지 않고 r_h9_h17
wRP = WORK / "run_RP"
txt, err, RRP = run_split("RP 바꾸기 h14_run False", wRP, before_14=dict(h14_run=False))
check("RP 바꾸기(h14_run False): H11 몸통·어댑터를 올리지 않고 V17H1 fold 3개로 구성 r_h9_h17, H11 남긴 몫 계산 없음, 알림은 'h14_run False' 하나",
      state_ok(txt, err, RRP, wRP, "r_h9_h17", h14=None) and not any("_h14_" in k_ for k_ in RRP["build"]) and "k_rule" not in RRP["h14"]
      and len(RRP["notes"]) == 1 and "h14_run False" in RRP["notes"][0], str(RRP.get("notes")))


# ---- R: V17H1 검증 일치 미달 → V17H1 없이 r_h9_h14
def scramble17(model, tok, device, texts, tag):
    out, s = real_h17_timed(model, tok, device, texts, tag)
    return (np.roll(out, 1, axis=1) if tag.startswith("h17_re") else out), s


wR = WORK / "run_R"
txt, err, RR = run_split("R V17H1 일치 미달", wR, patch=dict(h17_timed_predict=scramble17))
check("R V17H1 검증 일치가 기준 미만이면 V17H1 test 추론 없이 구성 r_h9_h14, H11은 fold 3개 그대로",
      state_ok(txt, err, RR, wR, "r_h9_h14", h17=None) and RR["h17"]["folds"] == [] and RR["h17"]["check"]["0"]["re_top1_agree"] < 0.98, f"{RR.get('pick')}")


# ---- T: H11 시간 규칙이 V17H1 몫을 남김 (H11 검증 속도를 1000초/행으로 부풀려 fold 하나 약 3000초; 남긴 몫을 뺀 시간 = fold 1.5개분 → H11 k = 1)
def slow14(model, tok, device, texts, tag):
    out, s = real_h14_timed(model, tok, device, texts, tag)
    return out, (s + 1000.0 * len(texts)) if tag.startswith("h14_re") else s


def budget_T():
    # H11 검증 뒤 남는 시간 = 남긴 몫(300 + 3 x 약 3000초) + fold 1.5개분. 검증 시간 자체(540행 x 1000초)는 경과에 들어가지 않음(부풀린 값은 기록만)
    G["CFG"]["h3s_budget_h"] = (time.time() - G["T0"]) / 3600 + G["CFG"]["h14_rest_h"] + (300.0 + 3 * 3000.0 + 1.5 * 3000.0) / 3600 + 0.05


wT = WORK / "run_T"
txt, err, RT = run_split("T H11이 V17H1 몫을 남김", wT, before_14=budget_T, patch=dict(h14_timed_predict=slow14))
kT = RT.get("h14", {}).get("k_rule", {})
check("T H11 남은 시간에서 V17H1 fold 3개 몫(H11 검증 속도로 잰 값)을 빼면 fold 1개만 들어감 → H11 fold 0만, V17H1은 자기 속도로 fold 3개, 구성 r_h9_h14_h17",
      kT.get("k_fit") == 1 and kT.get("k") == 1 and kT.get("reserve_next_h", 0) * 3600 > 9000 and state_ok(txt, err, RT, wT, MAIN, h14=(0,)),
      f"H11 k 규칙 {kT} | V17H1 k {RT.get('h17', {}).get('k_rule', {}).get('k')}")
# ---- T0: 시간 없음 → 14B 둘 다 없음 → r_h9
wT0 = WORK / "run_T0"
txt, err, RT0 = run_split("T0 시간 없음", wT0, before_14=lambda: G["CFG"].update(h3s_budget_h=(time.time() - G["T0"]) / 3600 - 0.01))
check("T0 남은 시간이 없으면 H11·V17H1 k = 0 → 둘 다 없이 구성 r_h9(H9 단독 + X), 끝까지 감",
      state_ok(txt, err, RT0, wT0, "r_h9", h14=None, h17=None) and RT0["h14"]["k_rule"]["k"] == 0 and RT0["h17"]["k_rule"]["k"] == 0, f"{RT0.get('pick')}")
# ---- E: V17H1 어댑터 하나 없음
wE = WORK / "run_E"
txt, err, RE = run_split("E V17H1 어댑터 없음", wE, patch=dict(find_optional=lambda n_: None if n_ == AD17[4].name else real_find(n_)))
check("E V17H1 어댑터 하나(fold 4)가 없으면 V17H1 몸통을 올리지 않고 구성 r_h9_h14, 알림 'V17 14B(V17H1) 쓰지 못함'",
      state_ok(txt, err, RE, wE, "r_h9_h14", h17=None) and not any("_h17_" in k_ for k_ in RE["build"]) and any("V17 14B(V17H1) 쓰지 못함" in s_ for s_ in RE["notes"]), str(RE.get("notes")))
# ---- X: 14B 몸통 없음 → H11·V17H1 둘 다 없이 r_h9
wX = WORK / "run_X"
os.environ["NTL_H14_BASE"] = str(WORK / "no_such_base")
txt, err, RX = run_split("X 14B 몸통 없음", wX)
os.environ["NTL_H14_BASE"] = str(TINY14)
check("X 14B 몸통이 없으면 H11·V17H1 둘 다 없이 구성 r_h9, 끝까지 감, 알림 둘(H11·V17H1 쓰지 못함)", state_ok(txt, err, RX, wX, "r_h9", h14=None, h17=None)
      and any("H7 14B 쓰지 못함" in s_ for s_ in RX["notes"]) and any("V17 14B(V17H1) 쓰지 못함" in s_ for s_ in RX["notes"]), f"{RX.get('notes')}")


# ---- Z: V17H1 test fold 2에 비정상 로짓 행
def bad17(model, tok, device, texts, tag):
    out, s = real_h17_timed(model, tok, device, texts, tag)
    if tag == "h17_test_fold2":
        G["BAD_LOGITS"][tag] = G["BAD_LOGITS"].get(tag, 0) + 1
        out = out.copy()
        out[0] = 0
    return out, s


wZ = WORK / "run_Z"
txt, err, RZ = run_split("Z V17H1 test 비정상 fold", wZ, patch=dict(h17_timed_predict=bad17))
check("Z V17H1 test 로짓에 비정상 행이 있는 fold 2는 평균에서 빼고 fold 0·1로 V17H1 test, 알림, 구성 r_h9_h14_h17",
      state_ok(txt, err, RZ, wZ, MAIN, h17=(0, 1)) and [d["fold"] for d in RZ["h17"]["dropped"]] == [2] and any("V17 14B(V17H1) fold 2 뺌" in s_ for s_ in RZ["notes"]), str(RZ["h17"].get("dropped")))


# ---- F: V17H1 스레드 실패 (단위 하나뿐이라 이어 돌릴 곳 없음) → 끝낸 fold 없음 → V17H1 없이
def fail17(model, tok, device, texts, tag):
    if threading.current_thread().name == "h17_unit0":
        raise RuntimeError("점검용 가짜 실패 (V17H1 단위 0)")
    return real_h17_timed(model, tok, device, texts, tag)


wF = WORK / "run_F"
txt, err, RF = run_split("F V17H1 스레드 실패", wF, patch=dict(h17_timed_predict=fail17))
check("F V17H1 test 스레드가 실패하면(단위 하나) 끝낸 fold가 없어 V17H1 없이 r_h9_h14, 알림 '모든 단위 실패'·'쓰지 못함', 끝까지 감",
      state_ok(txt, err, RF, wF, "r_h9_h14", h17=None) and any("V17 14B(V17H1) 모든 단위 실패" in s_ for s_ in RF["notes"]) and any("V17 14B(V17H1) 쓰지 못함" in s_ for s_ in RF["notes"]),
      str(RF.get("notes")))
# ---- H: H9 없음 → r_h14_h17
wH = WORK / "run_H"
txt, err, RH = run_split("H H9 없음", wH, before_h9=lambda: G.update(find_optional=lambda n_: None if n_ == AD9[3].name else real_find(n_)))
check("H H9를 못 쓰면 구성 r_h14_h17(H9 몫을 빼고 다시 정규화), H11·V17H1 fold 3개씩, 끝까지 감",
      state_ok(txt, err, RH, wH, "r_h14_h17") and RH["h9"]["used"] is False and C3["r_h14_h17"]["mix"]["H9"] == 0, f"{RH.get('pick')}")
# ---- Z0: 셋 다 없음 → 커널 실패
wZ0 = WORK / "run_Z0"
os.environ["NTL_H14_BASE"] = str(WORK / "no_such_base")
txt, err, RZ0 = run_split("Z0 셋 다 없음", wZ0, before_h9=lambda: G.update(find_optional=lambda n_: None if n_ == AD9[3].name else real_find(n_)))
os.environ["NTL_H14_BASE"] = str(TINY14)
check("Z0 H9·H11·V17H1을 모두 못 쓰면 블렌드 셀에서 '== H3S FAIL == (판독기 없음)'으로 멈춤, 제출 파일 없음",
      err is not None and "판독기가 없습니다" in str(err) and "== H3S FAIL == (판독기 없음)" in txt and not (wZ0 / "submission.parquet").exists(), f"{type(err).__name__}: {str(err)[:120]}")
# ---- B: 몸통 찾기 (14b-base·8b-base·4b-base가 함께 있을 때)
BI = WORK / "input_B"
for sub_ in ("qwen-3/transformers/14b-base/1", "qwen-3/transformers/4b-base/1", "qwen-3/transformers/8b-base/1"):
    (BI / "models" / sub_).mkdir(parents=True)
    (BI / "models" / sub_ / "config.json").write_text(json.dumps(dict(model_type="qwen3")))
save_env = {k: os.environ.pop(k, None) for k in ("NTL_BASE_MODEL", "NTL_H14_BASE")}
save_root = G["INPUT_ROOT"]
G["INPUT_ROOT"] = BI
got8, got14, got17 = G["h3k_find_base"](), G["h14_find_base"](), G["h17_find_base"]()
G["INPUT_ROOT"] = save_root
os.environ.update({k: v for k, v in save_env.items() if v is not None})
check("B 입력에 Qwen 4b·8b·14b-base가 함께 있으면 8B = 8b-base, H11·V17H1 = 같은 14b-base", got8.endswith("/8b-base/1") and got14.endswith("/14b-base/1") and got17 == got14,
      f"{got8} | {got14} | {got17}")
del G

# ---- D: 채점 재실행 길 (test 240행, 장치 하나)
INP_D = WORK / "input_D"
(INP_D / "competitions/name-that-llm").mkdir(parents=True)
os.symlink(ROOT / "data/name-that-llm/train.csv", INP_D / "competitions/name-that-llm/train.csv")
dtest[["id", "text"]].to_csv(INP_D / "competitions/name-that-llm/test.csv", index=False)
os.symlink(INP / "datasets", INP_D / "datasets")
wd = WORK / "run_D"
os.environ.update(NTL_INPUT=str(INP_D), NTL_WORK=str(wd), KAGGLE_IS_COMPETITION_RERUN="1", NTL_CFG=json.dumps(dict(force_lora=True)))
G = {"__name__": "__main__"}
txt, err = run_cells("D test 240행", G, sorted(CODE), wd)
G["_cfg_end"] = dict(G["CFG"])
(WORK / "smoke_k_D_log.txt").write_text(txt, encoding="utf-8")
RD = json.load(open(wd / "h3s_report.json")) if (wd / "h3s_report.json").exists() else {}
check("D1 끝까지 감, 장치 하나: H9 5 → H11 fold 3 → V17H1 fold 3, 구성 r_h9_h14_h17, test 240행, H11·V17H1 test = 따로 계산한 값",
      err is None and "== H3S DONE ==" in txt and "FAIL ==" not in txt and "FAILED" not in txt and RD.get("rerun") is True and RD["pick"]["cfg"] == MAIN
      and RD["h9"]["folds_done"] == [0, 1, 2, 3, 4] and RD["h14"]["folds_done"] == [0, 1, 2] and RD["h17"]["folds_done"] == [0, 1, 2]
      and all(f["test_rows"] == len(dtest) for f in RD["h17"]["folds"])
      and np.abs(G["h14_test"] - np.mean([FAKE_D14[k] for k in range(3)], axis=0)).max() < 1e-4
      and np.abs(G["h17_test"] - np.mean([FAKE_D17[k] for k in range(3)], axis=0)).max() < 1e-4, str(err))
subd = pd.read_parquet(wd / "submission.parquet")
check("D2 LoRA 자리 식(구성 r_h9_h14_h17) · X 슬롯 적용 · 중심화·Sinkhorn이 이어지고 submission.parquet (240행, 2)",
      mix_ok(G, C3[MAIN]["mix"]) and RD["x_test"]["x_total"] > 0 and subd.shape == (len(dtest), 2) and (subd.model.map(G["L2I"]).values == G["final_lp"].argmax(1)).all(),
      f"X {RD['x_test'].get('x_total')}개, 라벨 {subd.model.nunique()}종")
print(f"D 시간(초): {RD.get('segments_s')}")
print(f"\n최대 메모리(RSS) {rss_gb():.2f}GB")
print(f"== SMOKE K {'끝' if ok else '실패'} == {(time.time() - T0) / 60:.1f}분", flush=True)
sys.exit(0 if ok else 1)
