"""v16-H7 CPU 점검 (design.md 7장): H7 제출 커널(틀)을 작은 가짜 모델로 처음부터 끝까지 돌립니다.

- 8B 자리(H3m·H9)와 4B 자리: (b″) 점검과 같은 작은 무작위 Qwen3 18층(out/v12/H4/cpu_check/tiny_qwen3). 14B 자리: 이 점검이 만드는 작은 무작위 Qwen3 40층(hidden 32, seed 0).
  DeBERTa·교차 인코더: 작은 무작위 DeBERTa(out/v11/H4/smoke/tiny_base). 구조 assert는 NTL_H3K_CPU_CHECK=1로 이 점검에서만 끕니다. CPU라 계산은 fp32입니다.
- 장치: CFG h3s_devices=["cpu","cpu"](스레드 둘). 14B 방식 fp16-split은 단위 하나(장치 둘), nf4-fp16은 단위 둘(장치마다)로 흉내냅니다.
- 가짜 입력: 진짜 대회 데이터(test 3행), 가짜 H3m 어댑터 10개와 조각, 진짜 H3m OOF, 가짜 H9 어댑터 5개와 가짜 H9 OOF, 가짜 H11 어댑터 5개와 가짜 H11 OOF
  (바탕 진짜 H9 OOF, fold 0·1 행만 그 어댑터로 계산), 가짜 DeBERTa·교차 인코더·4B 어댑터.
경우: W(진짜 파일), A(전체), N(단위 둘), R(일치 미달), T(시간 규칙 k=2), T0(시간 없음), E1(어댑터 없음), E2(몸통 실패), Z(test 비정상 fold 뺌),
      F(단위 하나 실패 이어 돌림), H(H9 없음 + 14B), B(4B 베이스 찾기), D(채점 재실행 240행, 장치 하나)
사용: <torch가 있는 python> -I smoke_h7.py <작업 폴더(새 폴더)>   (커널은 kernel_h7_standin, NTL_H7_KERNEL=real이면 kernel_h7)
"""
import contextlib, hashlib, io, json, os, shutil, sys, threading, time
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
WORK = Path(sys.argv[1]).resolve()
KD = "kernel_h7" if os.environ.get("NTL_H7_KERNEL") == "real" else "kernel_h7_standin"
NB = ROOT / f"analysis_v16/H7_ens14b/{KD}/ntl-v16-h7.ipynb"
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
IREAD = next(i for i, s in CODE.items() if s.startswith("# v15-H3s(H3k 판독기 셀"))
IRUN = next(i for i, s in CODE.items() if s.startswith("# v15-H3s(b′): H3m 판독기 test 추론"))
IH9 = next(i for i, s in CODE.items() if s.startswith("# v15-H3s(b″): H9 판독기 test 추론"))
IH14 = next(i for i, s in CODE.items() if s.startswith("# v16-H7: 14B(H11) 판독기 test 추론"))
ISUM = next(i for i, s in CODE.items() if s.startswith("# v15-H3s: 요약"))
IDEB = next(i for i, s in CODE.items() if s.startswith("# v11-H4 제출: DeBERTa 가중치만 H4로"))
IXD = next(i for i, s in CODE.items() if s.startswith("# v15-B3k: X 슬롯 재분배 정의"))
assert IRUN == IREAD + 1 and IH9 == IRUN + 2 and IH14 == IH9 + 2 and IDEB < IREAD and CODE[18].startswith("import torch")
print(f"노트북 {NB.relative_to(ROOT)}: 셀 {len(nb['cells'])}개, 판독기 {IREAD}, H3m {IRUN}, H9 {IH9}, 14B {IH14}, 요약 {ISUM} | md5 {hashlib.md5(NB.read_bytes()).hexdigest()}")

import torch  # noqa: E402
from transformers import Qwen3Config, Qwen3Model  # noqa: E402

cpu = torch.device("cpu")
# 작은 14B 자리: 40층 무작위 Qwen3 (hidden 32, seed 0, 외부 가중치 없음), 토크나이저는 작은 18층과 같은 파일(Qwen3 토크나이저)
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
test_ids = test_df.id.astype(str).values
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
# 가짜 H11 데이터셋 폴더를 먼저 만들고 H11 학습 때 토크나이저 파일 두 개(HF 공식, md5 대조)를 넣음 → prep의 14B 토크나이저도 커널과 같은 길(데이터셋 파일)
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
    p4m, _ = P["build_classifier"](str(MODEL), cpu)
    P8 = dict(P)
    exec(compile(CODE[IREAD], "<prep reader>", "exec"), P8)
    pm, ptok, pinfo = P8["h3k_build"](str(MODEL), cpu, "cpu")
    # 14B 셀의 정의 부분만 (실행 부분 'h14_use = False' 앞까지)
    P14 = dict(P8, H3=dict(marks={}, notes=[]), h3k_mark=lambda *a: None, devs=[cpu, cpu], train=train)
    exec(compile(CODE[IH14].split("\nh14_use = False\n", 1)[0], "<prep 14B defs>", "exec"), P14)
    m14, tok14, info14, _ = P14["h14_build"](str(TINY14), "cpu", [cpu])
CFGP, LABELS = P8["CFG"], P8["LABELS"]
C14 = CFGP["h14"]
L2I = {l: i for i, l in enumerate(LABELS)}
y = train.model.map(L2I).values
print(f"작은 14B: 남긴 층 {info14['keep']} / LoRA {info14['n_lora']} / 깊이 {info14['depths']} / 학습 파라미터 {info14['trainable']:,} | 설정 h14 {C14}")
check("P1 작은 14B 판독기 = L27A 구조(앞 27층, LoRA 108, 깊이 8개), 이름 trunk·norms·head", info14["keep"] == 27 and info14["n_lora"] == 108
      and info14["depths"] == [2, 4, 6, 8, 12, 16, 20, 27] and {n_.split(".")[0] for n_, p in m14.named_parameters() if p.requires_grad} == {"trunk", "norms", "head"})

# ================================================================ W. 진짜 파일
print("\n== W 점검 (진짜 가중치 파일) ==")
CFG_KEYS = ("struct", "echo_input", "echo_sep", "keep_layers", "depths", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id", "lora_pool_mode")
K14_KEYS = ("echo_input", "echo_sep", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id")
WANT14 = dict({k: CFGP[k] for k in K14_KEYS}, **{k: C14[k] for k in ("struct", "keep_layers", "depths", "lora_pool_mode")})
tiny_keys = frozenset(n_ for n_, p in pm.named_parameters() if p.requires_grad)
tiny14_keys = frozenset(n_ for n_, p in m14.named_parameters() if p.requires_grad)
REAL14 = [ROOT / f"out/v15/H11/run_main/ntl_lora_v15h11_fold{k}_s42.pt" for k in range(5)]
if all(p.exists() for p in REAL14):
    r14 = []
    for k, p in enumerate(REAL14):
        ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
        r14.append(frozenset(ck["state"]) == tiny14_keys and sum(v.numel() for v in ck["state"].values()) == C14["trainable"]
                   and {k_: ck["cfg"].get(k_) for k_ in WANT14} == WANT14 and list(ck["labels"]) == LABELS and (int(ck["seed"]), int(ck["fold"])) == (42, k))
        del ck
    check("W14 진짜 H11 어댑터 5개: 키 이름 = 커널 14B 판독기(작은 40층), 학습 파라미터 14,974,994, cfg(L27A·깊이·echo·full)·라벨·seed 42·fold = 커널이 보는 값", all(r14), str(r14))
else:
    print("W14 진짜 H11 어댑터 아직 없음 (틀 점검): 건너뜀")

# ================================================================ 가짜 가중치
WDS.mkdir(parents=True)
os.symlink(ROOT / "out/v15/H3/oof.npz", WDS / "ntl_lora_v15h3m_s42_oof.npz")
os.symlink(ROOT / "out/v15/H3/s1042/oof_mean2.npz", WDS / "ntl_lora_v15h3m_mean2_oof.npz")
fold_pc = np.load(ROOT / "out/v15/H3/oof.npz")["fold"].astype(int)
AD, FAKE_TEST = {}, {}
for seed in (42, 1042):
    for k in range(5):
        g = torch.Generator().manual_seed(seed * 100 + k)
        state = {n_: torch.randn(p.shape, generator=g) * 0.05 for n_, p in pm.named_parameters() if p.requires_grad}
        AD[(seed, k)] = WDS / f"ntl_lora_v15h3_fold{k}_s{seed}.pt"
        torch.save({"state": state, "cfg": {k_: CFGP[k_] for k_ in CFG_KEYS}, "labels": LABELS, "seed": seed, "fold": k}, AD[(seed, k)])
        rows = np.where(fold_pc == k)[0] if k in (0, 1) else np.array([], dtype=int)
        with contextlib.redirect_stdout(io.StringIO()):
            P8["h3k_load_adapter"](pm, AD[(seed, k)], seed=seed, fold=k)
            o = P8["predict_logits"](pm, ptok, cpu, train.text.values[rows], tag="prep") if len(rows) else np.zeros((0, 18), np.float32)
            FAKE_TEST[(seed, k)] = P8["predict_logits"](pm, ptok, cpu, test_texts, tag="prep")
        np.savez(WDS / CFGP["h3k_piece"].format(k=k, seed=seed), oof=o, idx=rows, fold=k, seed=seed, test=FAKE_TEST[(seed, k)], test_ids=test_ids.astype("U"))
# 가짜 H9 (b″ 점검과 같음)
H9DS = DS / "ntl-v15-h9-weights"
H9DS.mkdir(parents=True)
C9 = CFGP["h3s_h9"]
zb = np.load(ROOT / "out/v15/H3/s1042/oof.npz")
oof9 = zb["oof"].astype(np.float32).copy()
AD9, FAKE_TEST9 = {}, {}
for k in range(5):
    g = torch.Generator().manual_seed(9000 + k)
    state = {n_: torch.randn(p.shape, generator=g) * 0.05 for n_, p in pm.named_parameters() if p.requires_grad}
    AD9[k] = H9DS / C9["file"].format(k=k)
    torch.save({"state": state, "cfg": {k_: CFGP[k_] for k_ in CFG_KEYS}, "labels": LABELS, "seed": 42, "fold": k}, AD9[k])
    with contextlib.redirect_stdout(io.StringIO()):
        P8["h3k_load_adapter"](pm, AD9[k], seed=42, fold=k)
        if k in (0, 1):
            oof9[fold_pc == k] = P8["predict_logits"](pm, ptok, cpu, train.text.values[fold_pc == k], tag="prep")
        FAKE_TEST9[k] = P8["predict_logits"](pm, ptok, cpu, test_texts, tag="prep")
np.savez(H9DS / C9["oof_file"], oof=oof9, y=zb["y"], fold=zb["fold"], ids=zb["ids"], labels=zb["labels"])
# 가짜 H11 (14B 자리): 어댑터 5개, OOF = 진짜 H9 OOF 바탕에 fold 0·1 행만 그 어댑터로 계산한 값
z9r = np.load(ROOT / "out/v15/H9/ntl_lora_v15h9_oof.npz")
oof14 = z9r["oof"].astype(np.float32).copy()
AD14, FAKE_TEST14, FAKE_D14 = {}, {}, {}
for k in range(5):
    g = torch.Generator().manual_seed(14000 + k)
    state = {n_: torch.randn(p.shape, generator=g) * 0.05 for n_, p in m14.named_parameters() if p.requires_grad}
    AD14[k] = H11DS / C14["file"].format(k=k)
    torch.save({"state": state, "cfg": dict(WANT14, main_budget_h=11.0), "labels": LABELS, "seed": 42, "fold": k}, AD14[k])
    with contextlib.redirect_stdout(io.StringIO()):
        P14["h14_load_adapter"](m14, AD14[k], fold=k)
        if k in (0, 1):
            oof14[fold_pc == k] = P8["predict_logits"](m14, tok14, cpu, train.text.values[fold_pc == k], tag="prep")
        FAKE_TEST14[k] = P8["predict_logits"](m14, tok14, cpu, test_texts, tag="prep")
        FAKE_D14[k] = P8["predict_logits"](m14, tok14, cpu, dtest.text.astype(str).values, tag="prep")
np.savez(H11DS / C14["oof_file"], oof=oof14, test=np.zeros((3, 18), np.float32), y=z9r["y"], fold=z9r["fold"], ids=z9r["ids"], labels=z9r["labels"])
H14_OOF = oof14.astype(np.float64)
REF14 = np.mean([FAKE_TEST14[k] for k in range(5)], axis=0)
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
A4 = DS / "ntl-lora-weights-v9-fullpool"
A4.mkdir(parents=True)
for j, f in enumerate(list(P["FOLD_FILES"]) + [P["FULL_FILE"]]):
    g = torch.Generator().manual_seed(100 + j)
    with torch.no_grad():
        for p in p4m.parameters():
            if p.requires_grad:
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    torch.save({"state": P["trainable_state"](p4m), "cfg": dict(echo_input=True, lora_pool_mode="full"), "labels": LABELS}, A4 / f)
del p4m, dm, pm, m14, P, P8, P14
print(f"가짜 입력 폴더: {len([p for p in INP.rglob('*') if p.is_file() or p.is_symlink()])}개 파일 | {(time.time() - T0) / 60:.1f}분")


def run_cells(label, G, idxs, work):
    print(f"\n######## {label}: 셀 {idxs[0]} ~ {idxs[-1]} | 실행 폴더 {work.name} | {(time.time() - T0) / 60:.1f}분", flush=True)
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    buf = io.StringIO()
    err = None
    with contextlib.redirect_stdout(Tee(buf)):
        for i in idxs:
            try:
                if i == IH14 and PATCH14:
                    # 4회차: h14_timed_predict·_h14_fwd는 14B 셀 안에서 정의되므로, 셀의 정의 부분을 돌린 뒤 바꿔 끼우고 실행 부분을 돌림
                    a_, b_ = CODE[i].split("\nh14_use = False\n", 1)
                    exec(compile(a_, f"<{label} cell {i} 정의>", "exec"), G)
                    G.update(PATCH14)
                    exec(compile("h14_use = False\n" + b_, f"<{label} cell {i} 실행>", "exec"), G)
                else:
                    exec(compile(CODE[i], f"<{label} cell {i}>", "exec"), G)
            except Exception as e:  # noqa: BLE001
                err = e
                print(f"[smoke] {label} 셀 {i} 예외: {type(e).__name__}: {str(e)[:200]}")
                break
            print(f"[smoke] {label} 셀 {i} 끝 | {(time.time() - T0) / 60:.1f}분", flush=True)
    return buf.getvalue(), err


C3 = CFGP["h3s_cfgs"]
PATCH14 = {}
assert CODE[IH14].count("\nh14_use = False\n") == 1


def lsm(x, t=1.0):
    x = x / t
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def mix_ok(G, w, with9, with14):
    """LoRA 자리 = lsm(Σ w · lsm(판독기, 각자 OOF 온도)) (ntl_eval --readers config()), 몫 0은 뺌. 블렌드·게이트 입력이 이 값."""
    rd = [(w["4B"], lsm(G["lora_oof"], G["T_LORA"]), lsm(G["lora_test"], G["T_LORA"])), (w["H3m"], lsm(G["h3m_oof"], G["T_H3M"]), lsm(G["h3m_test"], G["T_H3M"]))]
    if with9:
        rd.append((w["H9"], lsm(G["h9_oof"], G["T_H9"]), lsm(G["h9_test"], G["T_H9"])))
    if with14:
        rd.append((w["H14"], lsm(G["h14_oof"], G["T_H14"]), lsm(G["h14_test"], G["T_H14"])))
    nz = [r_ for r_ in rd if r_[0]]
    eo, et = lsm(sum(a_ * b_ for a_, b_, _ in nz)), lsm(sum(a_ * c_ for a_, _, c_ in nz))
    return (np.abs(G["lora_lp"] - eo).max() < 1e-9 and np.abs(G["lora_test_lp"] - et).max() < 1e-9 and G["oof_lps"]["lora"] is G["lora_lp"]
            and G["gate_oof_lps"][1] is G["lora_lp"] and G["gate_test_lps"][1] is G["lora_test_lp"] and G["weights"] == {"ng": 0.2, "lora": 0.6, "deb": 0.2}
            and (G["T_H14"] is not None) == with14)


def cfg_ok(cfg, R, tag):
    c = C3[tag]
    return (R["pick"]["cfg"] == tag and cfg["h3s_mix"] == c["mix"] and cfg["b3_x_T"] == c["T_full"] and cfg["h3s_expect"] == c["expect"]
            and R["x_test"]["T"] == c["T_full"] and R["oof_check"]["expect"]["sk"] == c["expect"]["sk"])


MARKS = ["ngram", "deberta", "h3s_start", "h3m_ready_fp16", "h3m_ready", "h3m", "h9_start", "h9_ready", "h9", "h14_start", "h14_ready", "h14", "gate", "xslot", "submission", "end"]
wa = WORK / "run_A"
os.environ["NTL_WORK"] = str(wa)
G = {"__name__": "__main__"}
txt, err = run_cells("A 전체", G, sorted(CODE), wa)
(WORK / "smoke_h7_A_log.txt").write_text(txt, encoding="utf-8")
print("\n== A 점검 ==")
check("A1 모든 셀이 순서대로 끝남, 끝 표시, 실패 표시 없음", err is None and "== H3S DONE ==" in txt and "FAIL ==" not in txt and "FAILED" not in txt)
R = json.load(open(wa / "h3s_report.json"))
check("A2 구간 표시 순서 (H3m → H9 → 14B → 게이트)", list(R["marks"]) == MARKS, str(list(R["marks"])))
h14 = R["h14"]
check("A3 H3m 구성 ii·H9 씀 뒤 14B(fp16-split 자리 = 단위 하나): 단위 0 fold 0 검증 일치 1.0·비정상 0·은닉 NaN 0 → fold 수 k = 5 → 14B 씀, 계획 {0: 0~4}, 구성 ii_h9_h14",
      R["pick"]["cfg"] == "ii_h9_h14" and R["h9"]["used"] is True and h14["used"] is True and h14["mode"] == "fp16-split" and h14["units"] == [["cpu", "cpu"]]
      and h14["plan"] == {"0": [0, 1, 2, 3, 4]} and h14["folds_done"] == [0, 1, 2, 3, 4] and h14["skipped"] == [] and h14["dropped"] == [] and h14["k_rule"]["k"] == 5
      and [(h14["check"]["0"]["fold"], h14["check"]["0"]["re_top1_agree"], h14["check"]["0"]["re_zero_rows"], h14["check"]["0"]["re_h_nonfinite"]) for _ in [0]] == [(0, 1.0, 0, 0)]
      and h14["check"]["0"]["re_h_maxabs"] > 0 and sum(1 for k_ in R["build"] if "_h14_" in k_) == 1 and txt.count("14B 판독기 올림") == 1,
      f"{R['pick']} | k 규칙 {h14.get('k_rule')} | 최대 |h| {h14['check']['0'].get('re_h_maxabs')}")
zt14 = np.load(wa / "h7_h14_test_logits.npz")
check("A4 14B fold별 test 로짓 = 점검 쪽에서 따로 계산한 값, 14B test = fold 평균, 14B OOF = 가짜 H11 OOF",
      [int(k) for k in zt14["fold_k"]] == [0, 1, 2, 3, 4] and all(np.abs(zt14["h14_folds"][k] - FAKE_TEST14[k]).max() < 1e-4 for k in range(5))
      and np.abs(G["h14_test"] - REF14).max() < 1e-5 and np.abs(G["h14_oof"] - H14_OOF).max() == 0)
check("A5 LoRA 자리 = lsm(w · 4B + w · H3m + w · H9 + w · 14B) (각자 OOF 온도), 게이트 입력이 이 값, 블렌드 가중 v15 그대로",
      mix_ok(G, C3["ii_h9_h14"]["mix"], True, True) and R["mix"]["w"] == C3["ii_h9_h14"]["mix"], f"가중 {R['mix']}")
check("A6 구성 ii_h9_h14의 가중·X T·OOF 기대값이 CFG에 들어감, 커널 안 OOF 점검(X 포함) 돎, 제출 파일 (3, 2), 알림 없음, 14B 기록 줄",
      cfg_ok(G["CFG"], R, "ii_h9_h14") and set(R["oof_check"]["expect"]) == {"blend", "gate", "sk_nox", "gate_x", "sk"}
      and pd.read_parquet(wa / "submission.parquet").shape == (3, 2) and R["notes"] == [] and "[H7] 14B: 씀 True" in txt and "[H7] 숨은 test 판독기 추론 합 예상" in txt,
      f"OOF 점검 {R['oof_check'].get('ok')} (가짜 H11 OOF라 기대값과 다를 수 있음) | 알림 {R['notes']}")

t14 = h14.get("tok") or {}
b14 = h14.get("batch") or {}
check("A7 14B 토크나이저 = 우리 데이터셋 H11 파일(md5 대조, 알림 없음), train 앞 200행 Kaggle 쪽과 id 비교 기록; 14B 예측마다 배치 기록(예산 16 x 640, OOM 쪼갬 0)",
      t14.get("source") == "dataset" and t14.get("cmp_rows") == 200 and t14.get("cmp_diff_rows") == 0 and t14["sep"]["used"] == t14["sep"]["kaggle"]
      and set(b14) == {"h14_re_fold0"} | {f"h14_test_fold{k}" for k in range(5)} and all(v["split_oom"] == 0 and v["budget"] == 16 * 640 and v["max_tokens"] <= 16 * 640 for v in b14.values())
      and "[H7] 14B 배치:" in txt, f"토크나이저 {t14} | 배치 {b14.get('h14_re_fold0')}")

TAIL = [i for i in sorted(CODE) if i >= IRUN]
REST = [i for i in TAIL if i >= IH14]


def reset(work):
    G.update(WORK_DIR=work)
    G["H3"].update(folds=[], skipped=[], notes=[], marks={k: v for k, v in G["H3"]["marks"].items() if k in ("ngram", "deberta")})
    for k in ("build", "folds_done", "oof_check", "oof_x", "test", "recheck", "oof", "env", "segments_s", "submission", "rerun_est_h", "x_test", "xenc",
              "peak_alloc_gib", "peak_alloc_gib_h9", "weights", "dtype_check", "pick", "est_h", "mix", "h9", "h14"):
        G["H3"].pop(k, None)
    for k in ("h9_oof", "h9_test", "T_H9", "h14_oof", "h14_test", "T_H14"):
        G.pop(k, None)
    G["BAD_LOGITS"].clear()   # 1회차: Z가 넣은 h14_test_fold2 비정상 수가 남아 F·H에서 fold 2가 빠졌음 (커널은 실행마다 새로 시작)


def run_split(label, work, before_h14=None, patch=None):
    """H3m·H9 실행 셀 → (설정 바꾸기·바꿔 끼우기) → 14B 셀부터 끝. 설정·바꿔 끼운 것은 끝나고 되돌림."""
    reset(work)
    save = dict(G["CFG"])
    t1, e1 = run_cells(label + " (H3m·H9)", G, [IRUN, IH9], work)
    if callable(before_h14):
        before_h14()
    elif before_h14:
        G["CFG"].update(before_h14)
    olds = {k: G[k] for k in (patch or {})}
    G.update(patch or {})
    PATCH14.update(patch or {})
    t2, e2 = (run_cells(label + " (14B ~ 끝)", G, REST, work) if e1 is None else ("", None))
    PATCH14.clear()
    G.update(olds)
    G["_cfg_end"] = dict(G["CFG"])
    G["CFG"].clear()
    G["CFG"].update(save)
    R_ = json.load(open(work / "h3s_report.json"))
    return t1 + t2, e1 or e2, R_


def fallback_ok(txt, err, R_, w_, tag, note=None):
    return (err is None and "== H3S DONE ==" in txt and "FAIL ==" not in txt and R_["h14"]["used"] is False and cfg_ok(G["_cfg_end"], R_, tag)
            and G["h14_oof"] is None and G["T_H14"] is None and mix_ok(G, C3[tag]["mix"], "_h9" in tag, False)
            and pd.read_parquet(w_ / "submission.parquet").shape == (3, 2) and (note is None or any(note in s_ for s_ in R_["notes"])))


def used_ok(txt, err, R_, w_, tag, folds):
    ref = np.mean([FAKE_TEST14[k] for k in folds], axis=0)
    return (err is None and "== H3S DONE ==" in txt and R_["h14"]["used"] is True and R_["h14"]["folds_done"] == folds and cfg_ok(G["_cfg_end"], R_, tag)
            and np.abs(G["h14_test"] - ref).max() < 1e-5 and mix_ok(G, C3[tag]["mix"], "_h9" in tag, True) and pd.read_parquet(w_ / "submission.parquet").shape == (3, 2))


real_timed = G["h14_timed_predict"]
print("\n== 14B 경우 점검 ==")
# ---- N: nf4 자리 = 단위 둘
wN = WORK / "run_N"
txt, err, RN = run_split("N 단위 둘", wN, before_h14=dict(h14=dict(C14, mode="nf4-fp16")))
check("N 14B nf4-fp16 자리(장치마다 단위 하나): 검증 단위 0 fold 0·단위 1 fold 1 일치 1.0, 계획 {0: [0, 2, 4], 1: [1, 3]}, fold 5개, A와 같은 14B test, 구성 ii_h9_h14",
      used_ok(txt, err, RN, wN, "ii_h9_h14", [0, 1, 2, 3, 4]) and RN["h14"]["plan"] == {"0": [0, 2, 4], "1": [1, 3]}
      and [(RN["h14"]["check"][u]["fold"], RN["h14"]["check"][u]["re_top1_agree"]) for u in ("0", "1")] == [(0, 1.0), (1, 1.0)] and txt.count("14B 판독기 올림") == 2,
      f"{RN['h14'].get('plan')}")
# ---- R: 일치 미달
wR = WORK / "run_R"
txt, err, RR = run_split("R 일치 미달", wR, before_h14=dict(h3s_fp16_min_agree=1.01))
check("R 14B 검증 일치가 기준 미만이면 14B test 추론 없이 구성 ii_h9(= (b″) 상수), 끝까지 감", fallback_ok(txt, err, RR, wR, "ii_h9") and RR["h14"]["folds"] == []
      and "→ 통과" not in txt.split("14B 일치·넘침 기준")[1][:40] and "14B 안 씀" in txt, f"{RR['pick']}")


# ---- T: 시간 규칙 (검증 속도를 100초/행으로 부풀려 fold 하나 약 300초, 남은 시간 750초 → k = 2)
def slow_timed(model, tok, device, texts, tag):
    out, s = real_timed(model, tok, device, texts, tag)
    return out, (s + 100.0 * len(texts)) if tag.startswith("h14_re") else s


def set_budget(extra_s):
    def f():
        G["CFG"]["h3s_budget_h"] = (time.time() - G["T0"]) / 3600 + G["CFG"]["h14_rest_h"] + extra_s / 3600
    return f


wT = WORK / "run_T"
txt, err, RT = run_split("T 시간 규칙 k=2", wT, before_h14=set_budget(750.0), patch=dict(h14_timed_predict=slow_timed))
check("T 남은 시간이 fold 2개분이면 k = 2: fold 0·1만 test 추론, 14B test = 두 fold 평균, 구성 ii_h9_h14", used_ok(txt, err, RT, wT, "ii_h9_h14", [0, 1])
      and RT["h14"]["k_rule"]["k"] == 2 and RT["h14"]["plan"] == {"0": [0, 1]}, f"k 규칙 {RT['h14'].get('k_rule')}")
wT0 = WORK / "run_T0"
txt, err, RT0 = run_split("T0 시간 없음", wT0, before_h14=set_budget(-60.0))
check("T0 남은 시간이 없으면 k = 0 < 1 → 14B 없이 구성 ii_h9, 끝까지 감", fallback_ok(txt, err, RT0, wT0, "ii_h9") and RT0["h14"]["k_rule"]["k"] == 0, f"k 규칙 {RT0['h14'].get('k_rule')}")
# ---- E1: 어댑터 하나 없음
wE1 = WORK / "run_E1"
real_find = G["find_optional"]
txt, err, RE1 = run_split("E1 14B 어댑터 없음", wE1, patch=dict(find_optional=lambda n_: None if n_ == AD14[3].name else real_find(n_)))
check("E1 14B 어댑터 하나(fold 3)가 없으면 14B 몸통을 올리지 않고 구성 ii_h9로 끝까지 감, 알림 'H7 14B 쓰지 못함'",
      fallback_ok(txt, err, RE1, wE1, "ii_h9", note="H7 14B 쓰지 못함") and not any("_h14_" in k_ for k_ in RE1["build"]), str(RE1["notes"]))
# ---- E2: 몸통 올리기 실패 (없는 베이스 경로)
wE2 = WORK / "run_E2"
os.environ["NTL_H14_BASE"] = str(WORK / "no_such_base")
txt, err, RE2 = run_split("E2 14B 몸통 실패", wE2)
os.environ["NTL_H14_BASE"] = str(TINY14)
check("E2 14B 몸통 올리기가 실패하면 14B 없이 구성 ii_h9로 끝까지 감, 알림", fallback_ok(txt, err, RE2, wE2, "ii_h9", note="H7 14B 쓰지 못함"), str(RE2["notes"]))


# ---- Z: test fold 2에 비정상 로짓 행
def bad_timed(model, tok, device, texts, tag):
    out, s = real_timed(model, tok, device, texts, tag)
    if tag == "h14_test_fold2":
        G["BAD_LOGITS"][tag] = G["BAD_LOGITS"].get(tag, 0) + 1
        out = out.copy()
        out[0] = 0
    return out, s


wZ = WORK / "run_Z"
txt, err, RZ = run_split("Z test 비정상 fold", wZ, patch=dict(h14_timed_predict=bad_timed))
check("Z test 로짓에 비정상 행이 있는 fold 2는 평균에서 빼고 fold 0·1·3·4로 14B test, 알림, 구성 ii_h9_h14",
      used_ok(txt, err, RZ, wZ, "ii_h9_h14", [0, 1, 3, 4]) and [d["fold"] for d in RZ["h14"]["dropped"]] == [2] and any("14B fold 2 뺌" in s_ for s_ in RZ["notes"]),
      str(RZ["h14"].get("dropped")))


# ---- F: nf4 자리에서 단위 1 스레드 실패 → 단위 0에서 이어 돌림
def fail_unit1(model, tok, device, texts, tag):
    if threading.current_thread().name == "h14_unit1":
        raise RuntimeError("점검용 가짜 실패 (14B 단위 1)")
    return real_timed(model, tok, device, texts, tag)


wF = WORK / "run_F"
txt, err, RF = run_split("F 단위 1 실패", wF, before_h14=dict(h14=dict(C14, mode="nf4-fp16")), patch=dict(h14_timed_predict=fail_unit1))
check("F 14B 단위 1 스레드가 실패하면 fold 1·3을 단위 0에서 이어 돌림, 14B test = 따로 계산한 값, 구성 ii_h9_h14",
      used_ok(txt, err, RF, wF, "ii_h9_h14", [0, 1, 2, 3, 4]) and sorted(f["fold"] for f in RF["h14"]["folds"] if f.get("rescued_from") == 1) == [1, 3]
      and any("H7 14B 이어 돌림" in s_ for s_ in RF["notes"]), str(RF["notes"]))
# ---- H: H9 없음 + 14B → ii_h14 (H9 어댑터 하나 숨김은 H9 셀 전에 해야 하므로 run_split 대신 직접)
wH = WORK / "run_H"
reset(wH)
save = dict(G["CFG"])
G["find_optional"] = lambda n_: None if n_ == AD9[3].name else real_find(n_)
t1, e1 = run_cells("H H9 없음 + 14B", G, TAIL, wH)
G["find_optional"] = real_find
G["_cfg_end"] = dict(G["CFG"])
G["CFG"].clear()
G["CFG"].update(save)
RH = json.load(open(wH / "h3s_report.json"))
check("H H9를 못 쓰고 14B를 쓰면 구성 ii_h14(H9 몫을 빼고 다시 정규화한 가중·X T·기대값), 끝까지 감",
      used_ok(t1, e1, RH, wH, "ii_h14", [0, 1, 2, 3, 4]) and RH["h9"]["used"] is False and C3["ii_h14"]["mix"]["H9"] == 0, f"{RH['pick']}")


# ---- S: 예산 쪼갬 + OOM 쪼갬 (예산 600토큰, 3행 넘는 배치는 가짜 OOM → 반으로 다시) → 같은 로짓
def oom_fwd(model, ids, mask, pool):
    if ids.shape[0] > 3:
        raise torch.OutOfMemoryError("점검용 가짜 OOM (14B, 3행 넘는 배치)")
    return model(ids, mask, pool)


wS = WORK / "run_S"
txt, err, RS = run_split("S 예산·OOM 쪼갬", wS, before_h14=dict(h14=dict(C14, tok_budget=600)), patch=dict(_h14_fwd=oom_fwd))
bS = RS["h14"].get("batch") or {}
check("S 14B 배치: 폭 x 행 수 > 예산이면 반으로 쪼개고, OOM 난 배치는 반으로 나눠 다시 → 끝까지 감, 14B test = 따로 계산한 값(1e-4), 구성 ii_h9_h14, OOM 알림",
      err is None and "== H3S DONE ==" in txt and RS["h14"]["used"] is True and RS["h14"]["folds_done"] == [0, 1, 2, 3, 4] and RS["pick"]["cfg"] == "ii_h9_h14"
      and np.abs(G["h14_test"] - REF14).max() < 1e-4 and bS["h14_re_fold0"]["split_budget"] > 0 and bS["h14_re_fold0"]["split_oom"] > 0
      and all(v["max_rows"] <= 3 for v in bS.values()) and RS["h14"]["check"]["0"]["re_top1_agree"] == 1.0
      and any("H7 14B OOM" in s_ for s_ in RS["notes"]), f"배치 {bS.get('h14_re_fold0')} | 최대 차이 {np.abs(G['h14_test'] - REF14).max():.2e}")
# ---- TK: 데이터셋 토크나이저 없음 → Kaggle 토크나이저 + 알림, 14B는 검증 일치로 판정(이 점검에서는 id가 같아 씀)
wTK = WORK / "run_TK"
txt, err, RTK = run_split("TK 토크나이저 없음", wTK, patch=dict(find_optional=lambda n_: None if n_.startswith("ntl_v15h11_tokenizer") else real_find(n_)))
check("TK 우리 데이터셋 토크나이저가 없으면 Kaggle 14B 토크나이저 + 알림, 검증 일치 통과면 14B 씀(구성 ii_h9_h14)",
      used_ok(txt, err, RTK, wTK, "ii_h9_h14", [0, 1, 2, 3, 4]) and RTK["h14"]["tok"]["source"] == "kaggle" and any("H7 14B 토크나이저" in s_ for s_ in RTK["notes"]),
      str(RTK["h14"].get("tok")))
# ---- B: 4B 베이스 찾기 (14b-base와 4b-base가 함께 있을 때)
BI = WORK / "input_B"
for sub_ in ("qwen-3/transformers/14b-base/1", "qwen-3/transformers/4b-base/1", "qwen-3/transformers/8b-base/1"):
    (BI / "models" / sub_).mkdir(parents=True)
    (BI / "models" / sub_ / "config.json").write_text(json.dumps(dict(model_type="qwen3")))
save_env = {k: os.environ.pop(k, None) for k in ("NTL_BASE_MODEL", "NTL_H14_BASE")}
save_root = G["INPUT_ROOT"]
G["INPUT_ROOT"] = BI
got4, got8, got14 = G["find_base_model"](), G["h3k_find_base"](), G["h14_find_base"]()
G["INPUT_ROOT"] = save_root
os.environ.update({k: v for k, v in save_env.items() if v is not None})
check("B 입력에 14b-base·4b-base·8b-base가 함께 있으면 4B 자리 = 4b-base, 8B = 8b-base, 14B = 14b-base (base_preference 경로 조각 경계)",
      got4.endswith("/4b-base/1") and got8.endswith("/8b-base/1") and got14.endswith("/14b-base/1"), f"{got4} | {got8} | {got14}")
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
(WORK / "smoke_h7_D_log.txt").write_text(txt, encoding="utf-8")
RD = json.load(open(wd / "h3s_report.json")) if (wd / "h3s_report.json").exists() else {}
check("D1 끝까지 감, 장치 하나: H3m 10 → H9 5 → 14B 단위 하나(장치 하나) 검증 fold 0 → fold 5개, 구성 ii_h9_h14, test 240행",
      err is None and "== H3S DONE ==" in txt and "FAIL ==" not in txt and "FAILED" not in txt and RD.get("rerun") is True and RD["pick"]["cfg"] == "ii_h9_h14"
      and RD["h14"]["units"] == [["cpu"]] and RD["h14"]["plan"] == {"0": [0, 1, 2, 3, 4]} and all(f["test_rows"] == len(dtest) for f in RD["h14"]["folds"])
      and len(RD["folds"]) == 10 and RD["h9"]["folds_done"] == [0, 1, 2, 3, 4] and RD["h14"]["folds_done"] == [0, 1, 2, 3, 4]
      and np.abs(G["h14_test"] - np.mean([FAKE_D14[k] for k in range(5)], axis=0)).max() < 1e-4)
subd = pd.read_parquet(wd / "submission.parquet")
check("D2 LoRA 자리 식(구성 ii_h9_h14) · X 슬롯 적용 · 중심화·Sinkhorn이 이어지고 submission.parquet (240행, 2)",
      mix_ok(G, C3["ii_h9_h14"]["mix"], True, True) and RD["x_test"]["x_total"] > 0 and subd.shape == (len(dtest), 2) and (subd.model.map(G["L2I"]).values == G["final_lp"].argmax(1)).all(),
      f"X {RD['x_test'].get('x_total')}개, 라벨 {subd.model.nunique()}종")
print(f"D 시간(초): {RD.get('segments_s')}")
print(f"\n최대 메모리(RSS) {rss_gb():.2f}GB")
print(f"== SMOKE H7 {'끝' if ok else '실패'} == {(time.time() - T0) / 60:.1f}분", flush=True)
sys.exit(0 if ok else 1)
