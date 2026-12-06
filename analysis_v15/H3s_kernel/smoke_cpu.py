"""v15-H3s CPU 점검 (design.md 5장 S1 ~ S5): 제출 커널 한 판(a 또는 b)을 작은 가짜 모델로 처음부터 끝까지 돌립니다.

- 모델: 작은 무작위 Qwen3(out/v12/H4/cpu_check/tiny_qwen3, 18층, hidden 32)를 8B 자리(와 (b)의 4B 자리)에, 작은 무작위 DeBERTa(out/v11/H4/smoke/tiny_base)를
  DeBERTa 분기와 교차 인코더에 씁니다. 8B 구조 assert는 NTL_H3K_CPU_CHECK=1로 이 점검에서만 끕니다. CPU라 추론 방식은 cpu(fp32)입니다.
- 두 GPU 대신 CFG h3s_devices=["cpu", "cpu"]로 스레드 둘을 띄워 fold 나누기·잠금·합치기를 봅니다.
- 가짜 입력: 대회 데이터(진짜 train, test 3행), 가짜 H3m seed 42 fold 어댑터 5개와 그 어댑터로 점검 쪽에서 따로 계산한 fold 조각, 진짜 PC seed 42 OOF,
  가짜 DeBERTa 가중치와 진짜 DeBERTa OOF, (a) 가짜 교차 인코더 세 개(seed 42·142·242)와 진짜 clean3 OOF 짝 점수 표, (b) 가짜 4B fold 어댑터.
실행:
  W. 진짜 파일: H3m seed 42 어댑터 5개의 키·cfg·라벨·seed·fold, (a) 진짜 clean3 교차 인코더 세 개의 키·쌍·seed·최대 길이 (파일만 읽음)
  A. 전체 셀, 커밋 실행과 같은 길(test 3행, 스레드 둘): 끝 표시, fold 나누기, 검증 행 다시 계산(스레드마다 첫 fold), fold별 로짓 = 한 스레드로 따로 계산한 값, 자리 연결, 출력 파일
  F. 둘째 스레드가 실패하면 그 fold를 첫 스레드 모델로 이어 돌림 (제출 파일 나옴, 알림 기록)
  C. 어댑터 하나가 없으면 "== H3S FAIL =="로 멈추고 제출 파일 없음
  D. 채점 재실행과 같은 길(test 240행, KAGGLE_IS_COMPETITION_RERUN, 장치 하나): 끝까지 감, 다시 계산 없음, (a) X 슬롯이 test에 적용되고 따로 계산한 값과 같음
  B2. ((b′)만) 계산 dtype 고르기: fp16 일치 기준을 못 넘기면 bf16 s42 5개, 예산을 넘기면 fp16 s42 5개; 판독기 앙상블 식 = ntl_eval --readers
사용: <torch가 있는 python> -I smoke_cpu.py <a|b|b2> <작업 폴더(새 폴더)>
"""
import contextlib, hashlib, io, json, os, shutil, sys, threading, time, types
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
V, WORK = sys.argv[1], Path(sys.argv[2]).resolve()
assert V in ("a", "b", "b2", "b3")
NB = ROOT / f"analysis_v15/H3s_kernel/kernel_{V}/ntl-v15-h3s-{V}.ipynb"
if V == "b3" and os.environ.get("H3S_B3_STANDIN") == "1":   # (b″) 틀(가짜 H9 상수)로 점검
    NB = ROOT / "analysis_v15/H3s_kernel/kernel_b3_standin/ntl-v15-h3s-b3.ipynb"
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
CONF = json.loads((ROOT / "analysis_v15/H3s_kernel/h3s_config.json").read_text(encoding="utf-8"))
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
IRUN = next(i for i, s in CODE.items() if s.startswith("# v15-H3s: H3m seed 42 fold 모델 test 추론") or s.startswith("# v15-H3s(b′): H3m 판독기 test 추론"))
ISUM = next(i for i, s in CODE.items() if s.startswith("# v15-H3s: 요약"))
IDEB = next(i for i, s in CODE.items() if s.startswith("# v11-H4 제출: DeBERTa 가중치만 H4로"))
ISUB = next(i for i, s in CODE.items() if s.startswith("submission = pd.DataFrame("))
IXD = next((i for i, s in CODE.items() if s.startswith("# v15-B3k: X 슬롯 재분배 정의")), None)
IH9 = next((i for i, s in CODE.items() if s.startswith("# v15-H3s(b″): H9 판독기 test 추론")), None)
assert IRUN == IREAD + 1 and ISUB < ISUM and (IXD is not None) == (V in ("a", "b2", "b3")) and (IH9 is not None) == (V == "b3") and (IH9 is None or IH9 == IRUN + 2)
assert (IREAD == 18 and IRUN < IDEB) if V == "a" else (IDEB < IREAD and CODE[18].startswith("import torch") and CODE[19].startswith("holdout_idx"))
print(f"노트북 {NB.name}: 셀 {len(nb['cells'])}개, 판독기 {IREAD}, 실행 {IRUN}, DeBERTa {IDEB}, X {IXD}, 제출 {ISUB}, 요약 {ISUM} | md5 {hashlib.md5(NB.read_bytes()).hexdigest()}")

import torch  # noqa: E402

cpu = torch.device("cpu")

# ================================================================ 입력 폴더
(INP / "competitions/name-that-llm").mkdir(parents=True)
for f in ["train.csv", "test.csv", "sample_submission.parquet"]:
    os.symlink(ROOT / "data/name-that-llm" / f, INP / "competitions/name-that-llm" / f)
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
train["text"] = train["text"].astype(str)
test_df = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
test_ids = test_df.id.astype(str).values
px_all = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
size = px_all.groupby("prompt_key").size().sort_values(ascending=False, kind="stable")
keys_d, n = [], 0
for kk, v in size.items():   # 지문이 많은 프롬프트부터 약 240행 = D의 가짜 test (묶음이 커서 X 슬롯이 생김)
    if n >= 240:
        break
    keys_d.append(kk)
    n += v
dtest = px_all[px_all.prompt_key.isin(keys_d)].reset_index(drop=True)

os.environ.update(NTL_CFG=json.dumps(dict(force_lora=True, h3s_devices=["cpu", "cpu"])), NTL_INPUT=str(INP), NTL_BASE_MODEL=str(MODEL), NTL_DEB_MODEL=str(DEB),
                  NTL_H3K_CPU_CHECK="1", NTL_WORK=str(WORK / "prep"), CUDA_VISIBLE_DEVICES="")
(WORK / "prep").mkdir()
P = {"__name__": "__prep__"}
with contextlib.redirect_stdout(io.StringIO()):
    for i in [8, 18, IDEB] + ([IXD] if V in ("a", "b2", "b3") else []):   # (a)의 셀 18 = H3m 판독기, (b)의 셀 18 = v15 4B 정의
        exec(compile(CODE[i], f"<prep cell {i}>", "exec"), P)
    if V in ("b", "b2", "b3"):
        p4m, _ = P["build_classifier"](str(MODEL), cpu)
        P8 = dict(P)
        exec(compile(CODE[IREAD], "<prep reader>", "exec"), P8)
    else:
        P8 = P
    pm, ptok, pinfo = P8["h3k_build"](str(MODEL), cpu, "cpu")
CFGP, LABELS = P8["CFG"], P8["LABELS"]
L2I = {l: i for i, l in enumerate(LABELS)}
y = train.model.map(L2I).values

# ================================================================ W. 진짜 파일
print("\n== W 점검 (진짜 가중치 파일) ==")
CFG_KEYS = ("struct", "echo_input", "echo_sep", "keep_layers", "depths", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id", "lora_pool_mode")
REAL = [ROOT / f"out/v15/H3/run_main/ntl_lora_v15h3_fold{k}_s42.pt" for k in range(5)]
tiny_keys = frozenset(n_ for n_, p in pm.named_parameters() if p.requires_grad)
rk, rn, rc, rl, rs = [], [], [], [], []
for p in REAL:
    ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
    rk.append(frozenset(ck["state"]))
    rn.append(sum(v.numel() for v in ck["state"].values()))
    rc.append({k: ck["cfg"].get(k) for k in CFG_KEYS})
    rl.append(list(ck["labels"]))
    rs.append((int(ck["seed"]), int(ck["fold"])))
    del ck
check("W1 진짜 H3m seed 42 어댑터 5개: 키 집합 같음, 학습 파라미터 8,241,170개, 키 이름 = 커널 판독기(작은 18층), cfg·라벨·seed·fold = 커널이 보는 값",
      len(set(rk)) == 1 and set(rn) == {CFGP["h3k_trainable"]} == {8241170} and rk[0] == tiny_keys and all(c == {k: CFGP[k] for k in CFG_KEYS} for c in rc)
      and all(l == LABELS for l in rl) and rs == [(42, k) for k in range(5)], f"키 {len(rk[0])}개")
KDS = (ROOT / "out/v15/H3k/kds_files.txt").read_text()
check("W2 커널이 찾는 H3m 파일 이름이 올린 데이터셋(ntl-v15-h3k-weights)에 있음", all(p.name in KDS for p in REAL) and CFGP["h3k_oof_file"] in KDS
      and all(CFGP["h3k_piece"].format(k=k, seed=42) in KDS for k in range(5)) and "bitsandbytes-0.50.2" in KDS)
if V in ("a", "b2", "b3"):
    XF = {s: ROOT / p for s, p in ((42, "out/v15/R8/weights/xenc_clean_seed42.pt"), (142, "out/v15/R11/weights/xenc_clean_seed142.pt"), (242, "out/v15/R12/weights/xenc_clean_seed242.pt"))}
    dk = torch.load(ROOT / "out/v11/H4/kaggle_ds/ntl_deb_v11h4_full.pt", map_location="cpu", weights_only=True, mmap=True)
    deb_bk = {k for k in dk["state"] if k.startswith("backbone.")}
    del dk
    rx = []
    for s, p in XF.items():
        ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
        rx.append(ck["seed"] == s and set(ck["state"]) == deb_bk | {"head.weight"} and tuple(ck["state"]["head.weight"].shape) == (4, 1024)
                  and ck["cfg"]["h22_max_len"] == CFGP["b3_x_max_len"] and ck["pairs"] == {n_: list(P["PAIRS"][n_]) for n_ in P["NAMES"]})
        del ck
    XDSF = (ROOT / "out/v15/H3s/xds_files.txt").read_text()
    check("W3 진짜 clean3 교차 인코더 3개: seed, 백본 키 = DeBERTa 가중치 백본 키, 머리 [4, 1024], 최대 길이 640, 쌍 = 커널 PAIRS; 파일 이름이 올린 데이터셋에 있음",
          all(rx) and [CFGP["b3_x_file"].format(seed=s) for s in CFGP["b3_x_seeds"]] == [p.name for p in XF.values()] and all(p.name in XDSF for p in XF.values())
          and CFGP["b3_x_table"] in XDSF, str(rx))

# ================================================================ 가짜 가중치
WDS.mkdir(parents=True)
os.symlink(ROOT / "out/v15/H3/oof.npz", WDS / "ntl_lora_v15h3m_s42_oof.npz")
os.symlink(ROOT / "out/v15/H3/s1042/oof_mean2.npz", WDS / "ntl_lora_v15h3m_mean2_oof.npz")
fold_pc = np.load(ROOT / "out/v15/H3/oof.npz")["fold"].astype(int)
AD, FAKE_TEST = {}, {}
for seed in ((42, 1042) if V in ("b2", "b3") else (42,)):
    for k in range(5):
        g = torch.Generator().manual_seed(seed * 100 + k)
        state = {n_: torch.randn(p.shape, generator=g) * 0.05 for n_, p in pm.named_parameters() if p.requires_grad}
        AD[(seed, k)] = WDS / f"ntl_lora_v15h3_fold{k}_s{seed}.pt"
        torch.save({"state": state, "cfg": {k_: CFGP[k_] for k_ in CFG_KEYS}, "labels": LABELS, "seed": seed, "fold": k}, AD[(seed, k)])
        rows = np.where(fold_pc == k)[0] if k in (0, 1) else np.array([], dtype=int)   # 조각은 검증 행을 다시 계산하는 fold 0·1만 실제 값 (나머지는 쓰지 않음)
        with contextlib.redirect_stdout(io.StringIO()):
            P8["h3k_load_adapter"](pm, AD[(seed, k)], seed=seed, fold=k)
            o = P8["predict_logits"](pm, ptok, cpu, train.text.values[rows], tag="prep") if len(rows) else np.zeros((0, 18), np.float32)
            FAKE_TEST[(seed, k)] = P8["predict_logits"](pm, ptok, cpu, test_df.text.fillna("").astype(str).values, tag="prep")
        np.savez(WDS / CFGP["h3k_piece"].format(k=k, seed=seed), oof=o, idx=rows, fold=k, seed=seed, test=FAKE_TEST[(seed, k)], test_ids=test_ids.astype("U"))
AD9, FAKE_TEST9 = {}, {}
if V == "b3":   # (b″): 가짜 H9 fold 어댑터 5개(데이터셋 ntl-v15-h9-weights 자리)와 가짜 H9 OOF(바탕은 진짜 H3m s1042 OOF, fold 0·1 행만 그 어댑터로 계산한 값)
    H9DS = DS / "ntl-v15-h9-weights"
    H9DS.mkdir(parents=True)
    C9 = CFGP["h3s_h9"]
    zb = np.load(ROOT / "out/v15/H3/s1042/oof.npz")
    oof9 = zb["oof"].astype(np.float32).copy()
    for k in range(5):
        g = torch.Generator().manual_seed(9000 + k)
        state = {n_: torch.randn(p.shape, generator=g) * 0.05 for n_, p in pm.named_parameters() if p.requires_grad}
        AD9[k] = H9DS / C9["file"].format(k=k)
        torch.save({"state": state, "cfg": {k_: CFGP[k_] for k_ in CFG_KEYS}, "labels": LABELS, "seed": 42, "fold": k}, AD9[k])
        with contextlib.redirect_stdout(io.StringIO()):
            P8["h3k_load_adapter"](pm, AD9[k], seed=42, fold=k)
            if k in (0, 1):
                oof9[fold_pc == k] = P8["predict_logits"](pm, ptok, cpu, train.text.values[fold_pc == k], tag="prep")
            FAKE_TEST9[k] = P8["predict_logits"](pm, ptok, cpu, test_df.text.fillna("").astype(str).values, tag="prep")
    np.savez(H9DS / C9["oof_file"], oof=oof9, y=zb["y"], fold=zb["fold"], ids=zb["ids"], labels=zb["labels"])
    H9_OOF = oof9.astype(np.float64)
    REAL9 = [ROOT / f"out/v15/H9/ntl_lora_v15h9_fold{k}_s42.pt" for k in range(5)]
    if all(p.exists() for p in REAL9):   # 진짜 H9 어댑터가 오면: 키·cfg·라벨·seed·fold가 커널이 보는 값 (H3m과 같은 구조)
        r9 = []
        for p in REAL9:
            ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
            r9.append(frozenset(ck["state"]) == tiny_keys and sum(v.numel() for v in ck["state"].values()) == 8241170 and {k_: ck["cfg"].get(k_) for k_ in CFG_KEYS} == {k_: CFGP[k_] for k_ in CFG_KEYS}
                      and list(ck["labels"]) == LABELS and (int(ck["seed"]), int(ck["fold"])) == (42, REAL9.index(p)))
            del ck
        check("W4 진짜 H9 어댑터 5개: 키 = 커널 판독기, 학습 파라미터 8,241,170, cfg·라벨·seed 42·fold = 커널이 보는 값", all(r9), str(r9))
    else:
        print("W4 진짜 H9 어댑터 아직 없음 (틀 점검): 건너뜀")
if V not in ("b2", "b3"):
    AD = {k: AD[(42, k)] for k in range(5)}
    FAKE_TEST = {k: FAKE_TEST[(42, k)] for k in range(5)}
D4 = DS / "ntl-deberta-v11h4"
D4.mkdir(parents=True)
torch.manual_seed(0)
with contextlib.redirect_stdout(io.StringIO()):
    dm, dtok = P["build_deberta"](str(DEB), cpu)
with torch.no_grad():
    dm.head.weight.normal_(0, 0.5)
torch.save({"state": P["deb_state"](dm), "cfg": {k: v for k, v in CFGP.items() if k.startswith("deb_")}, "labels": LABELS}, D4 / P["DEB_FULL_FILE"])
os.symlink(ROOT / "out/v11/H4/kaggle_ds/ntl_deb_v11h4_oof.npz", D4 / P["DEB_OOF_FILE"])
XW = {}
if V in ("a", "b2", "b3"):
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
        XW[seed] = XDS / CFGP["b3_x_file"].format(seed=seed)
        torch.save({"state": {k: (v.half() if v.is_floating_point() else v) for k, v in xe.state_dict().items()},
                    "cfg": dict(h22_max_len=640, h22_infer_batch=32), "pairs": {n_: list(P["PAIRS"][n_]) for n_ in P["NAMES"]}, "seed": seed}, XW[seed])
if V in ("b", "b2", "b3"):
    A4 = DS / "ntl-lora-weights-v9-fullpool"
    A4.mkdir(parents=True)
    for j, f in enumerate(list(P["FOLD_FILES"]) + [P["FULL_FILE"]]):
        g = torch.Generator().manual_seed(100 + j)
        with torch.no_grad():
            for p in p4m.parameters():
                if p.requires_grad:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.05)
        torch.save({"state": P["trainable_state"](p4m), "cfg": dict(echo_input=True, lora_pool_mode="full"), "labels": LABELS}, A4 / f)
    del p4m
del pm, dm, P, P8
print(f"가짜 입력 폴더: {sorted(str(p.relative_to(INP)) for p in INP.rglob('*') if p.is_file() or p.is_symlink())}")


def run_cells(label, G, idxs, work):
    print(f"\n######## {label}: 셀 {idxs[0]} ~ {idxs[-1]} | 실행 폴더 {work.name} | {(time.time() - T0) / 60:.1f}분", flush=True)
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    buf = io.StringIO()
    err = None
    with contextlib.redirect_stdout(Tee(buf)):
        for i in idxs:
            try:
                exec(compile(CODE[i], f"<{label} cell {i}>", "exec"), G)
            except Exception as e:  # noqa: BLE001
                err = e
                print(f"[smoke] {label} 셀 {i} 예외: {type(e).__name__}: {str(e)[:200]}")
                break
            print(f"[smoke] {label} 셀 {i} 끝 | {(time.time() - T0) / 60:.1f}분", flush=True)
    return buf.getvalue(), err


# ================================================================ (b″) 4B + H3m + H9 판: A·H9 대체 넷·F9·D (design.md 9.4)
if V == "b3":
    C3 = CFGP["h3s_cfgs"]

    def lsm(x, t=1.0):
        x = x / t
        x = x - x.max(1, keepdims=True)
        return x - np.log(np.exp(x).sum(1, keepdims=True))

    def ref_test(seeds):
        return np.mean([np.mean([FAKE_TEST[(s_, k)] for k in range(5)], axis=0) for s_ in seeds], axis=0)

    REF9 = np.mean([FAKE_TEST9[k] for k in range(5)], axis=0)
    M2 = np.load(ROOT / "out/v15/H3/s1042/oof_mean2.npz")["oof"]
    M1 = np.load(ROOT / "out/v15/H3/oof.npz")["oof"]
    MARKS = ["ngram", "deberta", "h3s_start", "h3m_ready_fp16", "h3m_ready", "h3m", "h9_start", "h9_ready", "h9", "gate", "xslot", "submission", "end"]

    def mix_ok(G, w, with9):
        """LoRA 자리 = lsm(Σ w · lsm(판독기, 각자 OOF 온도)) (ntl_eval --readers config()), 몫 0은 뺌. 블렌드·게이트 입력이 이 값."""
        rd = [(w["4B"], lsm(G["lora_oof"], G["T_LORA"]), lsm(G["lora_test"], G["T_LORA"])), (w["H3m"], lsm(G["h3m_oof"], G["T_H3M"]), lsm(G["h3m_test"], G["T_H3M"]))]
        if with9:
            rd.append((w["H9"], lsm(G["h9_oof"], G["T_H9"]), lsm(G["h9_test"], G["T_H9"])))
        nz = [r_ for r_ in rd if r_[0]]
        eo, et = lsm(sum(a_ * b_ for a_, b_, _ in nz)), lsm(sum(a_ * c_ for a_, _, c_ in nz))
        return (np.abs(G["lora_lp"] - eo).max() < 1e-9 and np.abs(G["lora_test_lp"] - et).max() < 1e-9 and G["oof_lps"]["lora"] is G["lora_lp"]
                and G["gate_oof_lps"][1] is G["lora_lp"] and G["gate_test_lps"][1] is G["lora_test_lp"] and G["weights"] == {"ng": 0.2, "lora": 0.6, "deb": 0.2})

    def cfg_ok(cfg, R, tag):
        """실행이 끝났을 때의 CFG(run_split은 되돌리기 전 사본)에 고른 구성 값이 들어갔는지."""
        c = C3[tag]
        return (R["pick"]["cfg"] == tag and cfg["h3s_mix"] == c["mix"] and cfg["b3_x_T"] == c["T_full"] and cfg["h3s_expect"] == c["expect"]
                and R["x_test"]["T"] == c["T_full"] and R["oof_check"]["expect"]["sk"] == c["expect"]["sk"])

    wa = WORK / "run_A"
    os.environ["NTL_WORK"] = str(wa)
    G = {"__name__": "__main__"}
    txt, err = run_cells("A 전체", G, sorted(CODE), wa)
    (WORK / "smoke_b3_A_log.txt").write_text(txt, encoding="utf-8")
    print("\n== A 점검 (b3) ==")
    check("A1 모든 셀이 순서대로 끝남, 끝 표시, 실패 표시 없음", err is None and "== H3S DONE ==" in txt and "FAIL ==" not in txt and "FAILED" not in txt)
    R = json.load(open(wa / "h3s_report.json"))
    check("A2 구간 표시 순서 (H3m 단계 → H9 단계 → 게이트)", list(R["marks"]) == MARKS, str(list(R["marks"])))
    h9 = R["h9"]
    check("A3 H3m fp16 구성 ii(모델 10개) 뒤 H9: GPU 0 fold 0·GPU 1 fold 1 검증 일치 1.0 → H9 씀, 나누기 GPU 0 = 0·2·4, GPU 1 = 1·3, fold 5개, 구성 ii_h9",
          R["pick"]["mode"] == "nf4-fp16" and R["pick"]["cfg"] == "ii_h9" and R["folds_done"] == {"42": [0, 1, 2, 3, 4], "1042": [0, 1, 2, 3, 4]}
          and h9["used"] is True and h9["plan"] == {"0": [0, 2, 4], "1": [1, 3]} and h9["folds_done"] == [0, 1, 2, 3, 4] and h9["skipped"] == []
          and [(h9["check"][g]["fold"], h9["check"][g]["re_top1_agree"], h9["check"][g]["re_zero_rows"]) for g in ("0", "1")] == [(0, 1.0, 0), (1, 1.0, 0)]
          and sum(1 for k_ in R["build"] if "_h9_" in k_) == 2 and txt.count("판독기 올림") == 4, f"{R['pick']} | H9 예상 {h9.get('est_h')}")
    zt9 = np.load(wa / "h3s_h9_test_logits.npz")
    check("A4 H9 fold별 test 로짓 = 점검 쪽에서 따로 계산한 값, H9 test = fold 평균, H9 OOF = 가짜 H9 OOF, H3m test·OOF = (b′)와 같음",
          [int(k) for k in zt9["fold_k"]] == [0, 1, 2, 3, 4] and all(np.abs(zt9["h9_folds"][k] - FAKE_TEST9[k]).max() < 1e-4 for k in range(5))
          and np.abs(G["h9_test"] - REF9).max() < 1e-5 and np.abs(G["h9_oof"] - H9_OOF).max() == 0
          and np.abs(G["h3m_test"] - ref_test([42, 1042])).max() < 1e-5 and np.abs(G["h3m_oof"] - M2).max() == 0)
    check("A5 LoRA 자리 = lsm(w4 · 4B + w8 · H3m + w9 · H9) (각자 OOF 온도, ntl_eval --readers 식), 게이트 입력이 이 값, 블렌드 가중 v15 그대로",
          mix_ok(G, C3["ii_h9"]["mix"], True) and R["mix"]["w"] == C3["ii_h9"]["mix"] and G["T_H9"] is not None, f"가중 {R['mix']}")
    check("A6 구성 ii_h9의 가중·X T·OOF 기대값이 CFG에 들어감, X 세 시드, 커널 안 OOF 점검(X 포함) 돎, 제출 파일 (3, 2), 알림 없음",
          cfg_ok(G["CFG"], R, "ii_h9") and R["xenc"]["seeds"] == [42, 142, 242] and set(R["oof_check"]["expect"]) == {"blend", "gate", "sk_nox", "gate_x", "sk"}
          and pd.read_parquet(wa / "submission.parquet").shape == (3, 2) and R["notes"] == [], f"OOF 점검 {R['oof_check'].get('ok')} (가짜 H9 OOF라 기대값과 다를 수 있음)")
    TAIL = [i for i in sorted(CODE) if i >= IRUN]
    T_H3M_CELL, T_REST = [IRUN], [i for i in TAIL if i > IRUN]

    def reset(work):
        G.update(WORK_DIR=work)
        G["H3"].update(folds=[], skipped=[], notes=[], marks={k: v for k, v in G["H3"]["marks"].items() if k in ("ngram", "deberta")})
        for k in ("build", "folds_done", "oof_check", "oof_x", "test", "recheck", "oof", "env", "segments_s", "submission", "rerun_est_h", "x_test", "xenc",
                  "peak_alloc_gib", "peak_alloc_gib_h9", "weights", "dtype_check", "pick", "est_h", "mix", "h9"):
            G["H3"].pop(k, None)
        for k in ("h9_oof", "h9_test", "T_H9"):
            G.pop(k, None)

    def run_split(label, work, before_h3m=None, before_h9=None, after=None):
        """H3m 실행 셀 → (설정 바꾸기) → 나머지 셀. 설정은 끝나고 되돌림."""
        reset(work)
        save = dict(G["CFG"])
        G["CFG"].update(before_h3m or {})
        t1, e1 = run_cells(label + " (H3m)", G, T_H3M_CELL, work)
        G["CFG"].update(before_h9 or {})
        t2, e2 = (run_cells(label + " (H9 ~ 끝)", G, T_REST, work) if e1 is None else ("", None))
        G["_cfg_end"] = dict(G["CFG"])
        G["CFG"].clear()
        G["CFG"].update(save)
        R_ = json.load(open(work / "h3s_report.json"))
        return t1 + t2, e1 or e2, R_

    def fallback_ok(txt, err, R_, w_, tag, h3m_seeds, oof_ref, note=None):
        return (err is None and "== H3S DONE ==" in txt and "FAIL ==" not in txt and R_["h9"]["used"] is False and cfg_ok(G["_cfg_end"], R_, tag)
                and G["h9_oof"] is None and G["T_H9"] is None and mix_ok(G, C3[tag]["mix"], False) and np.abs(G["h3m_oof"] - oof_ref).max() == 0
                and np.abs(G["h3m_test"] - ref_test(h3m_seeds)).max() < 1e-5 and pd.read_parquet(w_ / "submission.parquet").shape == (3, 2)
                and (note is None or any(note in s_ for s_ in R_["notes"])))

    # ---- H9-1: H9 검증 일치 기준 미달 → H9 없이 (b′) 구성 ii
    w1 = WORK / "run_H9_1"
    txt, err, R1 = run_split("H9-1 H9 일치 미달", w1, before_h9=dict(h3s_fp16_min_agree=1.01))
    print("\n== H9 대체 점검 ==")
    check("H9-1 H9 검증 일치가 기준 미만이면 H9 fold test 추론 없이 구성 ii(= (b′): 4B 0.2 / H3m 0.8, (b′) X T·기대값), 끝까지 감",
          fallback_ok(txt, err, R1, w1, "ii", [42, 1042], M2) and R1["h9"]["folds"] == [] and "H9 일치 기준 1.01 → 못 미침" in txt, f"{R1['pick']}")
    # ---- H9-2: 시간 예산을 넘기면 H9 없이
    w2 = WORK / "run_H9_2"
    txt, err, R2 = run_split("H9-2 예산 넘김", w2, before_h9=dict(h3s_budget_h=0.0))
    check("H9-2 H9 시간 예상이 예산을 넘으면 H9 없이 구성 ii, 끝까지 감", fallback_ok(txt, err, R2, w2, "ii", [42, 1042], M2) and R2["h9"]["folds"] == []
          and "→ H9 안 씀" in txt, f"H9 예상 {R2['h9'].get('est_h')}")
    # ---- H9-3: H9 어댑터 하나 없음 → H9 없이 (멈추지 않음, 알림)
    w3 = WORK / "run_H9_3"
    real_find = G["find_optional"]
    G["find_optional"] = lambda n_: None if n_ == AD9[3].name else real_find(n_)
    txt, err, R3 = run_split("H9-3 H9 어댑터 없음", w3)
    G["find_optional"] = real_find
    check("H9-3 H9 어댑터 하나(fold 3)가 없으면 H9 몸통을 올리지 않고 구성 ii로 끝까지 감, 알림 'H3S H9 쓰지 못함'",
          fallback_ok(txt, err, R3, w3, "ii", [42, 1042], M2, note="H3S H9 쓰지 못함") and not any("_h9_" in k_ for k_ in R3["build"]), str(R3["notes"]))
    # ---- H9-4: H3m fp16 미달(bf16 s42 5개) + H9 씀 → 구성 i_h9
    w4 = WORK / "run_H9_4"
    txt, err, R4 = run_split("H9-4 H3m bf16 + H9", w4, before_h3m=dict(h3s_fp16_min_agree=1.01), before_h9=dict(h3s_fp16_min_agree=0.98))
    check("H9-4 H3m fp16 기준 미달 → bf16 s42 5개, 그 뒤 H9 씀 → 구성 i_h9(가중·X T·기대값), LoRA 자리 식, 끝까지 감",
          err is None and "== H3S DONE ==" in txt and R4["pick"]["mode"] == "nf4-bf16" and R4["h9"]["used"] is True and cfg_ok(G["_cfg_end"], R4, "i_h9")
          and mix_ok(G, C3["i_h9"]["mix"], True) and np.abs(G["h3m_oof"] - M1).max() == 0 and np.abs(G["h9_test"] - REF9).max() < 1e-5
          and pd.read_parquet(w4 / "submission.parquet").shape == (3, 2), f"{R4['pick']}")
    # ---- H9-5: H9 단계 안에서 예외(몸통 올리기 실패) → H9 없이
    w5 = WORK / "run_H9_5"
    real_build = G["h3k_build"]
    calls = []

    def build_fail_h9(base_dir, dev, mode):
        calls.append(mode)
        if G["H3"]["marks"].get("h9_start") is not None:
            raise RuntimeError("점검용 가짜 실패 (H9 몸통 올리기)")
        return real_build(base_dir, dev, mode)

    G["h3k_build"] = build_fail_h9
    txt, err, R5 = run_split("H9-5 H9 몸통 실패", w5)
    G["h3k_build"] = real_build
    check("H9-5 H9 몸통 올리기가 실패하면 H9 없이 구성 ii로 끝까지 감, 알림", fallback_ok(txt, err, R5, w5, "ii", [42, 1042], M2, note="H3S H9 쓰지 못함"), str(R5["notes"]))
    # ---- F9: H9 둘째 스레드 실패 → GPU 0에서 이어 돌림
    wf = WORK / "run_F9"
    real_load = G["h3k_load_adapter"]

    def load_fail_h9gpu1(model, path, seed=None, fold=None):
        if threading.current_thread().name == "h9_gpu1":
            raise RuntimeError("점검용 가짜 실패 (H9 GPU 1)")
        return real_load(model, path, seed=seed, fold=fold)

    G["h3k_load_adapter"] = load_fail_h9gpu1
    txt, err, RF = run_split("F9 H9 둘째 스레드 실패", wf)
    G["h3k_load_adapter"] = real_load
    check("F9 H9 검증은 통과, H9 GPU 1 스레드가 실패하면 fold 1·3을 GPU 0에서 이어 돌림, H9 test = 따로 계산한 값, 구성 ii_h9, 제출 파일",
          err is None and "== H3S DONE ==" in txt and RF["h9"]["used"] is True and RF["pick"]["cfg"] == "ii_h9" and RF["h9"]["folds_done"] == [0, 1, 2, 3, 4]
          and sorted(f["fold"] for f in RF["h9"]["folds"] if f.get("rescued_from") == 1) == [1, 3] and np.abs(G["h9_test"] - REF9).max() < 1e-5
          and any("H3S H9 이어 돌림" in s_ for s_ in RF["notes"]) and pd.read_parquet(wf / "submission.parquet").shape == (3, 2), str(RF["notes"]))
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
    (WORK / "smoke_b3_D_log.txt").write_text(txt, encoding="utf-8")
    RD = json.load(open(wd / "h3s_report.json")) if (wd / "h3s_report.json").exists() else {}
    check("D1 끝까지 감, 장치 하나: H3m 모델 10개 → H9 검증(fold 0) → H9 fold 5개 모두 장치 0, 구성 ii_h9, test 240행",
          err is None and "== H3S DONE ==" in txt and "FAIL ==" not in txt and "FAILED" not in txt and RD.get("rerun") is True and RD["pick"]["cfg"] == "ii_h9"
          and RD["h9"]["plan"] == {"0": [0, 1, 2, 3, 4]} and list(RD["h9"]["check"]) == ["0"] and all(f["test_rows"] == len(dtest) for f in RD["h9"]["folds"])
          and len(RD["folds"]) == 10 and RD["h9"]["folds_done"] == [0, 1, 2, 3, 4])
    subd = pd.read_parquet(wd / "submission.parquet")
    check("D2 LoRA 자리 식(구성 ii_h9) · X 슬롯 적용 · 중심화·Sinkhorn이 이어지고 submission.parquet (240행, 2)",
          mix_ok(G, C3["ii_h9"]["mix"], True) and RD["x_test"]["x_total"] > 0 and subd.shape == (len(dtest), 2) and (subd.model.map(G["L2I"]).values == G["final_lp"].argmax(1)).all(),
          f"X {RD['x_test'].get('x_total')}개, 라벨 {subd.model.nunique()}종")
    print(f"D 시간(초): {RD.get('segments_s')}")
    print(f"\n최대 메모리(RSS) {rss_gb():.2f}GB")
    print(f"== SMOKE {V} {'끝' if ok else '실패'} == {(time.time() - T0) / 60:.1f}분", flush=True)
    sys.exit(0 if ok else 1)


# ================================================================ (b′) 판독기 앙상블 판: A·B2·F·C·D (이 블록 뒤는 a·b 판 점검)
if V == "b2":
    C2 = CFGP["h3s_cfgs"]

    def lsm(x, t=1.0):
        x = x / t
        x = x - x.max(1, keepdims=True)
        return x - np.log(np.exp(x).sum(1, keepdims=True))

    def ref_test(seeds):
        return np.mean([np.mean([FAKE_TEST[(s_, k)] for k in range(5)], axis=0) for s_ in seeds], axis=0)

    M2 = np.load(ROOT / "out/v15/H3/s1042/oof_mean2.npz")["oof"]
    M1 = np.load(ROOT / "out/v15/H3/oof.npz")["oof"]
    wa = WORK / "run_A"
    os.environ["NTL_WORK"] = str(wa)
    G = {"__name__": "__main__"}
    txt, err = run_cells("A 전체", G, sorted(CODE), wa)
    (WORK / "smoke_b2_A_log.txt").write_text(txt, encoding="utf-8")
    print("\n== A 점검 (b2) ==")
    check("A1 모든 셀이 순서대로 끝남, 끝 표시, 실패 표시 없음", err is None and "== H3S DONE ==" in txt and "FAIL ==" not in txt and "FAILED" not in txt)
    R = json.load(open(wa / "h3s_report.json"))
    check("A2 구간 표시 순서", list(R["marks"]) == ["ngram", "deberta", "h3s_start", "h3m_ready_fp16", "h3m_ready", "h3m", "gate", "xslot", "submission", "end"], str(list(R["marks"])))
    P_II = {"0": [f"s42_f{k}" for k in range(5)], "1": [f"s1042_f{k}" for k in range(5)]}
    dc = R.get("dtype_check", {})
    check("A3 fp16 검증: GPU 0 = s42 fold 0, GPU 1 = s1042 fold 0, 일치 1.0 → fp16 구성 ii, 나누기 GPU 0 = s42 다섯, GPU 1 = s1042 다섯, 모델 10개, bf16 다시 계산 없음",
          R["pick"]["mode"] == "nf4-fp16" and R["pick"]["cfg"] == "ii" and R["env"]["plan"] == P_II and R["folds_done"] == {"42": [0, 1, 2, 3, 4], "1042": [0, 1, 2, 3, 4]}
          and [(dc[g]["seed"], dc[g]["fold"], dc[g]["re_top1_agree"]) for g in ("0", "1")] == [(42, 0, 1.0), (1042, 0, 1.0)] and all(f["re_rows"] == 0 for f in R["folds"])
          and R["skipped"] == [] and set(R["est_h"]) == {"ii", "i"} and "[H3S] 고른 구성: nf4-fp16 / ii" in txt, f"{R['pick']} | 예상 {R['est_h']}")
    zt = np.load(wa / "h3s_test_logits.npz")
    per = {(int(s_), int(k)): v for s_, k, v in zip(zt["fold_seed"], zt["fold_k"], zt["h3m_folds"])}
    check("A4 모델별 test 로짓 = 점검 쪽에서 따로 계산한 값, H3m test = 시드별 fold 평균의 평균, H3m OOF = PC 두 시드 평균 OOF",
          set(per) == set(FAKE_TEST) and all(np.abs(per[j] - FAKE_TEST[j]).max() < 1e-4 for j in FAKE_TEST)
          and np.abs(G["h3m_test"] - ref_test([42, 1042])).max() < 1e-5 and np.abs(G["h3m_oof"] - M2).max() == 0 and R["oof"]["file"] == "ntl_lora_v15h3m_mean2_oof.npz")
    ex_oof = lsm(0.2 * lsm(G["lora_oof"], G["T_LORA"]) + 0.8 * lsm(G["h3m_oof"], G["T_H3M"]))
    ex_tst = lsm(0.2 * lsm(G["lora_test"], G["T_LORA"]) + 0.8 * lsm(G["h3m_test"], G["T_H3M"]))
    check("A5 LoRA 자리 = lsm(0.2 · lsm(4B, T) + 0.8 · lsm(H3m, T')) (ntl_eval --readers 식), 블렌드·게이트 입력이 이 값, 블렌드 가중 v15 그대로",
          np.abs(G["lora_lp"] - ex_oof).max() < 1e-9 and np.abs(G["lora_test_lp"] - ex_tst).max() < 1e-9 and G["oof_lps"]["lora"] is G["lora_lp"]
          and G["gate_oof_lps"][1] is G["lora_lp"] and G["gate_test_lps"][1] is G["lora_test_lp"] and G["weights"] == {"ng": 0.2, "lora": 0.6, "deb": 0.2}
          and R["mix"]["w8"] == 0.8 and np.abs(G["lora_test"] - G["h3m_test"]).max() > 1e-3, f"H3m 온도 {G['T_H3M']}, 4B 온도 {G['T_LORA']}")
    oc = R.get("oof_check", {})
    check("A6 구성 ii의 X T·OOF 기대값이 CFG에 들어감, X 슬롯 세 시드, 커널 안 OOF 점검(X 포함) 돎, 제출 파일 (3, 2), 알림 없음",
          G["CFG"]["b3_x_T"] == C2["ii"]["T_full"] and G["CFG"]["h3s_expect"] == C2["ii"]["expect"] and R["x_test"]["T"] == C2["ii"]["T_full"]
          and R["xenc"]["seeds"] == [42, 142, 242] and set(oc.get("expect", {})) == {"blend", "gate", "sk_nox", "gate_x", "sk"} and oc["expect"]["sk"] == C2["ii"]["expect"]["sk"]
          and pd.read_parquet(wa / "submission.parquet").shape == (3, 2) and R["notes"] == [], f"T {G['CFG']['b3_x_T']} | 기대 SK {oc.get('expect', {}).get('sk')}")
    TAIL = [i for i in sorted(CODE) if i >= IRUN]

    def reset(work):
        G.update(WORK_DIR=work)
        G["H3"].update(folds=[], skipped=[], notes=[], marks={k: v for k, v in G["H3"]["marks"].items() if k in ("ngram", "deberta")})
        for k in ("build", "folds_done", "oof_check", "oof_x", "test", "recheck", "oof", "env", "segments_s", "submission", "rerun_est_h", "x_test", "xenc",
                  "peak_alloc_gib", "weights", "dtype_check", "pick", "est_h", "mix"):
            G["H3"].pop(k, None)

    # ---- B2-1: fp16 일치 기준을 못 넘기면 bf16 s42 5개
    w1 = WORK / "run_B2_1"
    reset(w1)
    G["CFG"]["h3s_fp16_min_agree"] = 1.01
    txt, err = run_cells("B2-1 fp16 기준 못 넘김", G, TAIL, w1)
    G["CFG"]["h3s_fp16_min_agree"] = 0.98
    print("\n== B2-1 점검 ==")
    R1 = json.load(open(w1 / "h3s_report.json"))
    fd = sorted(R1["folds"], key=lambda f: f["fold"])
    check("B2-1 일치 기준 미달 → bf16 구성 i: s42 5개(GPU 0: 0·2·4, GPU 1: 1·3), GPU마다 첫 fold 검증 행 다시 계산(일치 1.0), OOF = s42, X T·기대값 = 구성 i, 끝까지 감",
          err is None and "== H3S DONE ==" in txt and R1["pick"]["mode"] == "nf4-bf16" and R1["pick"]["cfg"] == "i"
          and R1["env"]["plan"] == {"0": ["s42_f0", "s42_f2", "s42_f4"], "1": ["s42_f1", "s42_f3"]} and R1["folds_done"] == {"42": [0, 1, 2, 3, 4]}
          and [f["fold"] for f in fd if f["re_rows"] > 0] == [0, 1] and all(f["re_top1_agree"] == 1.0 for f in fd if f["re_rows"] > 0)
          and np.abs(G["h3m_oof"] - M1).max() == 0 and np.abs(G["h3m_test"] - ref_test([42])).max() < 1e-5 and G["CFG"]["b3_x_T"] == C2["i"]["T_full"]
          and G["CFG"]["h3s_expect"] == C2["i"]["expect"] and txt.count("판독기 올림") == 4 and txt.index("fp16 일치 기준 1.01 → 못 미침") < txt.rindex("판독기 올림")
          and pd.read_parquet(w1 / "submission.parquet").shape == (3, 2),
          f"{R1['pick']} | 판독기 올림 {txt.count('판독기 올림')}번 (fp16 둘 → 기준 미달 뒤 bf16 둘; CPU에서는 두 번 모두 방식 이름이 cpu)")
    # ---- B2-2: 일치는 넘지만 예산을 넘기면 fp16 s42 5개
    w2 = WORK / "run_B2_2"
    reset(w2)
    G["CFG"]["h3s_budget_h"] = 0.0
    txt, err = run_cells("B2-2 예산 넘김", G, TAIL, w2)
    G["CFG"]["h3s_budget_h"] = 8.0
    R2 = json.load(open(w2 / "h3s_report.json"))
    check("B2-2 예산을 넘기면 fp16 구성 i (bf16으로 다시 올리지 않음), 끝까지 감", err is None and "== H3S DONE ==" in txt and R2["pick"]["mode"] == "nf4-fp16"
          and R2["pick"]["cfg"] == "i" and R2["folds_done"] == {"42": [0, 1, 2, 3, 4]} and not any("bf16" in k for k in R2["build"]), f"{R2['pick']} | 예상 {R2['est_h']}")
    # ---- F: 둘째 스레드 실패 → 이어 돌림
    wf = WORK / "run_F"
    reset(wf)
    real_load = G["h3k_load_adapter"]

    def load_fail_gpu1(model, path, seed=None, fold=None):
        if threading.current_thread().name == "h3s_gpu1":
            raise RuntimeError("점검용 가짜 실패 (GPU 1)")
        return real_load(model, path, seed=seed, fold=fold)

    G["h3k_load_adapter"] = load_fail_gpu1
    txt, err = run_cells("F 둘째 스레드 실패", G, TAIL, wf)
    G["h3k_load_adapter"] = real_load
    RF = json.load(open(wf / "h3s_report.json"))
    check("F1 fp16 검증은 통과(검증 스레드는 다름), GPU 1 스레드가 실패하면 s1042 다섯 개를 GPU 0에서 이어 돌림, 로짓은 A와 같음, 제출 파일 나옴",
          err is None and "== H3S DONE ==" in txt and RF["pick"]["cfg"] == "ii" and RF["folds_done"] == {"42": [0, 1, 2, 3, 4], "1042": [0, 1, 2, 3, 4]}
          and sorted((f["seed"], f["fold"]) for f in RF["folds"] if f.get("rescued_from") == 1) == [(1042, k) for k in range(5)]
          and np.abs(G["h3m_test"] - ref_test([42, 1042])).max() < 1e-5 and any("H3S 이어 돌림" in s_ for s_ in RF["notes"])
          and pd.read_parquet(wf / "submission.parquet").shape == (3, 2), str(RF["notes"]))
    # ---- C: 어댑터 없음
    wc = WORK / "run_C"
    reset(wc)
    real_find = G["find_optional"]
    G["find_optional"] = lambda n_: None if n_ == AD[(1042, 3)].name else real_find(n_)
    txt, err = run_cells("C 어댑터 없음", G, TAIL, wc)
    G["find_optional"] = real_find
    check("C1 어댑터 하나(s1042 fold 3)가 없으면 실패 표시로 멈추고 제출 파일 없음", isinstance(err, AssertionError) and "== H3S FAIL == (H3m 추론) AssertionError: H3m fold 어댑터가 입력에 없습니다" in txt
          and not (wc / "submission.parquet").exists())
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
    (WORK / "smoke_b2_D_log.txt").write_text(txt, encoding="utf-8")
    RD = json.load(open(wd / "h3s_report.json")) if (wd / "h3s_report.json").exists() else {}
    check("D1 끝까지 감, 장치 하나(검증은 GPU 0 하나) → fp16 구성 ii, 모델 10개 모두 장치 0, 다시 계산 없음", err is None and "== H3S DONE ==" in txt and "FAIL ==" not in txt
          and "FAILED" not in txt and RD.get("rerun") is True and RD["pick"]["cfg"] == "ii" and list(RD["dtype_check"]) == ["0"] and len(RD["env"]["plan"]["0"]) == 10
          and all(f["re_rows"] == 0 and f["test_rows"] == len(dtest) for f in RD["folds"]) and len(RD["folds"]) == 10)
    sys.path.insert(0, str(ROOT / "analysis_v14/H22_pair_xenc"))
    import h22lib as H  # noqa: E402
    xd = RD.get("x_test", {})
    Gd, cl = G["test_lp_gate"], G["x_clusters"]
    std, _ = H.partner_struct(Gd, cl, np.arange(len(dtest)))
    need = sorted(H.need_keys(std) | {(j, i, n_) for i, j, n_ in H.need_keys(std)})
    with contextlib.redirect_stdout(io.StringIO()):
        um, utok = G["build_deberta"](str(DEB), cpu)
        uxe = G["H22XEnc"](um.backbone, torch.zeros(4, um.backbone.config.hidden_size), None)
        useq = G["H22Seqs"](G["h22_tokenize"](utok, dtest.text.tolist()), utok.cls_token_id, utok.sep_token_id, utok.pad_token_id, 640)
        pers = []
        for seed in (42, 142, 242):
            uxe.load_state_dict(torch.load(XW[seed], map_location="cpu", weights_only=True)["state"])
            s4 = G["h22_score"](uxe, useq, [p_[0] for p_ in need], [p_[1] for p_ in need], cpu)
            pers.append(s4[np.arange(len(need)), [H.NAMES.index(p_[2]) for p_ in need]].astype(np.float64))
    key = {p_: float(v) for p_, v in zip(need, np.mean(pers, axis=0))}
    cdict = {n_: {} for n_ in H.NAMES}
    for (i, j, n_), v in key.items():
        cdict[n_][(i, j)] = (v - key[(j, i, n_)]) / 2
    ref = H.redistribute_slots(Gd, H.zvals(std, types.SimpleNamespace(c=cdict)), {k: float(v) for k, v in G["CFG"]["b3_x_T"].items()}, H.BETA)
    check("D2 X 슬롯이 test에 적용되고 값 = 따로 계산한 세 시드 평균 점수를 h22lib 식(구성 ii의 T)에 넣은 값", xd.get("x_total", 0) > 0 and np.abs(ref - G["test_lp"]).max() < 1e-5
          and G["CFG"]["b3_x_T"] == C2["ii"]["T_full"], f"X {xd.get('x_total')}개, 순서쌍 {len(need)}개, 최대 차이 {np.abs(ref - G['test_lp']).max():.2e}")
    subd = pd.read_parquet(wd / "submission.parquet")
    check("D3 중심화·Sinkhorn이 이어지고 submission.parquet (240행, 2)", subd.shape == (len(dtest), 2) and (subd.model.map(G["L2I"]).values == G["final_lp"].argmax(1)).all()
          and (G["sinkhorn_balance"](G["center_by_cluster_gamma"](G["test_lp"], G["clusters"], G["GAMMA_FNS"][G["CFG"]["center_gamma"]]), G["CFG"]["sinkhorn_rho"],
                                     G["CFG"]["sinkhorn_iters"], G["CFG"]["sinkhorn_damping"]).argmax(1) == G["final_lp"].argmax(1)).all(),
          f"라벨 {subd.model.nunique()}종")
    print(f"D 시간(초): {RD.get('segments_s')}")
    print(f"\n최대 메모리(RSS) {rss_gb():.2f}GB")
    print(f"== SMOKE {V} {'끝' if ok else '실패'} == {(time.time() - T0) / 60:.1f}분", flush=True)
    sys.exit(0 if ok else 1)

SLOT_TEST = "lora_test" if V == "a" else "b8_test"
SLOT_OOF = "lora_oof" if V == "a" else "b8_oof"

# ================================================================ A. 전체 (커밋 실행 길, 스레드 둘)
wa = WORK / "run_A"
os.environ["NTL_WORK"] = str(wa)
G = {"__name__": "__main__"}
txt, err = run_cells("A 전체", G, sorted(CODE), wa)
(WORK / f"smoke_{V}_A_log.txt").write_text(txt, encoding="utf-8")
print(f"\n== A 점검 ({V}) ==")
check("A1 모든 셀이 순서대로 끝남, 끝 표시, 실패 표시 없음", err is None and "== H3S DONE ==" in txt and "FAIL ==" not in txt and "FAILED" not in txt)
R = json.load(open(wa / "h3s_report.json"))
marks = list(R["marks"])
want_marks = (["ngram", "h3s_start", "h3m_ready", "h3m", "deberta", "gate", "xslot", "submission", "end"] if V == "a"
              else ["ngram", "deberta", "h3s_start", "h3m_ready", "h3m", "submission", "end"])
check("A2 구간 표시 순서", marks == want_marks and all(a <= b for a, b in zip(list(R["marks"].values()), list(R["marks"].values())[1:])), str(marks))
fd = sorted(R["folds"], key=lambda f: f["fold"])
check("A3 fold 나누기: 스레드 0 = fold 0·2·4, 스레드 1 = fold 1·3, 다섯 개 모두 끝냄, 건너뜀 없음", R["env"]["plan"] == {"0": [0, 2, 4], "1": [1, 3]}
      and [f["gpu"] for f in fd] == [0, 1, 0, 1, 0] and R["folds_done"] == [0, 1, 2, 3, 4] and R["skipped"] == [] and R["env"]["commit"] is True
      and [f["md5"] for f in fd] == [hashlib.md5(AD[k].read_bytes()).hexdigest() for k in range(5)] and R["env"]["slot"] == ("lora" if V == "a" else "b8"), str(R["env"]["plan"]))
check("A4 검증 행 다시 계산은 스레드마다 첫 fold(0, 1)만, 가짜 조각과 1순위 일치 1.0·최대 차이 ≤ 1e-4, test도 조각과 같음",
      [f["fold"] for f in fd if f["re_rows"] > 0] == [0, 1] and all(f["re_top1_agree"] == 1.0 and f["re_maxdiff"] <= 1e-4 and f["test_top1_same"] for f in fd if f["re_rows"] > 0)
      and R["recheck"]["models"] == 2 and set(R["recheck"]["by_gpu"]) == {"0", "1"} and set(R.get("rerun_est_h", {})) == {"4000", "6000"},
      f"{R['recheck']['by_gpu']} | 예상 {R.get('rerun_est_h')}")
zt = np.load(wa / "h3s_test_logits.npz")
check("A5 fold별 test 로짓 = 점검 쪽에서 한 스레드로 따로 계산한 값 (스레드 둘이 섞이지 않음), 자리 test = fold 평균(float64), OOF = PC seed 42 OOF",
      zt["h3m_folds"].shape == (5, 3, 18) and all(np.abs(zt["h3m_folds"][k] - FAKE_TEST[k]).max() < 1e-4 for k in range(5))
      and min(np.abs(FAKE_TEST[k] - FAKE_TEST[(k + 1) % 5]).max() for k in range(5)) > 1e-2
      and np.abs(G[SLOT_TEST] - zt["h3m_folds"].mean(0)).max() < 1e-6 and G[SLOT_TEST].dtype == np.float64
      and np.abs(G[SLOT_OOF] - np.load(ROOT / "out/v15/H3/oof.npz")["oof"]).max() == 0 and abs(R["oof"]["ba"] - 0.6164) < 5e-5,
      f"같은 fold 최대 차이 {max(np.abs(zt['h3m_folds'][k] - FAKE_TEST[k]).max() for k in range(5)):.2e}")
if V == "a":
    check("A6 (a) 블렌드 가중치 v15 그대로 (lora 자리 = H3m), X 슬롯 셀이 돌고 교차 인코더 세 시드를 읽음 (test 3행이라 X 0개)",
          G["weights"] == {"ng": 0.2, "lora": 0.6, "deb": 0.2} and R["xenc"]["seeds"] == [42, 142, 242]
          and [Path(f).name for f in R["xenc"]["files"]] == [f"xenc_clean_seed{s}.pt" for s in (42, 142, 242)] and R["x_test"]["rows"] == 3
          and R["x_test"]["T"] == CONF["a"]["T_full"], f"x_test {R['x_test']}")
    oc = R.get("oof_check", {})
    check("A7 (a) 커널 안 OOF 점검(블렌드·게이트·SK(X 없이)·X 뒤·SK)이 돌고 전체 OOF T가 기록됨 (이 환경은 n-gram이 달라 어긋남이 맞음)",
          set(oc.get("expect", {})) == {"blend", "gate", "sk_nox", "gate_x", "sk"} and oc["ok"] is False and "oof_x" in R and set(R["oof_x"]["T_full"]) == set(CONF["a"]["T_full"]),
          f"{ {k: round(v, 4) for k, v in oc.items() if isinstance(v, float)} } | T {R.get('oof_x', {}).get('T_full')}")
else:
    check("A6 (b) 블렌드 가중치 ng 0.2 / lora 0.3 / b8 0.3 / deb 0.2, 4B LoRA 자리는 v15 셀 그대로 돌고 따로 있음",
          G["weights"] == {"ng": 0.2, "lora": 0.3, "deb": 0.2, "b8": 0.3} and R["weights"] == G["weights"] and G["lora_test"].shape == (3, 18)
          and np.abs(G["lora_test"] - G["b8_test"]).max() > 1e-3 and "8B 온도" in txt, str(G["weights"]))
    oc = R.get("oof_check", {})
    check("A7 (b) 커널 안 OOF 점검(블렌드·게이트·SK)이 돌고 기대값을 씀 (이 환경은 어긋남이 맞음)", set(oc.get("expect", {})) == {"blend", "gate", "sk"} and oc["ok"] is False
          and oc["expect"] == {k: CONF["b"]["expect"][k] for k in ("blend", "gate", "sk")}, str(oc.get("expect")))
sub = pd.read_parquet(wa / "submission.parquet")
check("A8 submission.parquet (3, 2) id·model, 알림 없음, 학습 가중치 파일 없음", sub.shape == (3, 2) and list(sub.columns) == ["id", "model"]
      and (sub.id.astype(str).values == test_ids).all() and sub.model.isin(G["LABELS"]).all() and R["notes"] == [] and not list(wa.glob("*.pt")), str(sub.model.tolist()))
check("A9 nf4 사전 점검은 CPU에서 건너뜀(로그), 판독기 device_map은 장치 번호", "[H3S] nf4 사전 점검: GPU가 없어 건너뜀" in txt
      and 'device_map={"": device.index if device.index is not None else 0}' in CODE[IREAD] and 'device_map={"": 0}' not in CODE[IREAD])

TAIL = [i for i in sorted(CODE) if i >= IRUN]


def reset(work):
    G.update(WORK_DIR=work)
    G["H3"].update(folds=[], skipped=[], notes=[], marks={k: v for k, v in G["H3"]["marks"].items() if k in ("ngram", "deberta") and (V == "b" or k == "ngram")})
    for k in ("build", "folds_done", "oof_check", "oof_x", "test", "recheck", "oof", "env", "segments_s", "submission", "rerun_est_h", "x_test", "xenc", "peak_alloc_gib", "weights"):
        G["H3"].pop(k, None)


# ================================================================ F. 둘째 스레드 실패 → 첫 스레드 모델로 이어 돌림
wf = WORK / "run_F"
reset(wf)
real_load = G["h3k_load_adapter"]


def load_fail_gpu1(model, path, seed=None, fold=None):
    if threading.current_thread().name == "h3s_gpu1":
        raise RuntimeError("점검용 가짜 실패 (GPU 1)")
    return real_load(model, path, seed=seed, fold=fold)


G["h3k_load_adapter"] = load_fail_gpu1
txt, err = run_cells("F 둘째 스레드 실패", G, TAIL, wf)
G["h3k_load_adapter"] = real_load
print(f"\n== F 점검 ({V}) ==")
RF = json.load(open(wf / "h3s_report.json"))
zf = np.load(wf / "h3s_test_logits.npz")
check("F1 스레드 1이 실패하면 fold 1·3을 스레드 0 모델로 이어 돌림: fold 다섯 개, 로짓은 A와 같음, 알림 두 개, 제출 파일 나옴, 끝 표시",
      err is None and "== H3S DONE ==" in txt and RF["folds_done"] == [0, 1, 2, 3, 4] and sorted(f["fold"] for f in RF["folds"] if f.get("rescued_from") == 1) == [1, 3]
      and np.abs(zf["h3m_folds"] - zt["h3m_folds"]).max() < 1e-5 and any("H3S GPU 1 스레드 실패" in s for s in RF["notes"]) and any("H3S 이어 돌림" in s for s in RF["notes"])
      and pd.read_parquet(wf / "submission.parquet").shape == (3, 2), str(RF["notes"]))

# ================================================================ C. 어댑터가 없으면 멈춤
wc = WORK / "run_C"
reset(wc)
real_find = G["find_optional"]
G["find_optional"] = lambda n_: None if n_ == AD[3].name else real_find(n_)
txt, err = run_cells("C 어댑터 없음", G, TAIL, wc)
G["find_optional"] = real_find
print(f"\n== C 점검 ({V}) ==")
check("C1 어댑터 하나가 없으면 실패 표시로 멈추고 제출 파일 없음", isinstance(err, AssertionError) and "== H3S FAIL == (H3m 추론) AssertionError: H3m fold 어댑터가 입력에 없습니다" in txt
      and not (wc / "submission.parquet").exists() and "== H3S DONE ==" not in txt)
del G

# ================================================================ D. 채점 재실행과 같은 길: test 240행, 장치 하나(CPU 기본)
INP_D = WORK / "input_D"
(INP_D / "competitions/name-that-llm").mkdir(parents=True)
os.symlink(ROOT / "data/name-that-llm/train.csv", INP_D / "competitions/name-that-llm/train.csv")
dtest[["id", "text"]].to_csv(INP_D / "competitions/name-that-llm/test.csv", index=False)
os.symlink(INP / "datasets", INP_D / "datasets")
wd = WORK / "run_D"
os.environ.update(NTL_INPUT=str(INP_D), NTL_WORK=str(wd), KAGGLE_IS_COMPETITION_RERUN="1", NTL_CFG=json.dumps(dict(force_lora=True)))
G = {"__name__": "__main__"}
txt, err = run_cells("D test 240행", G, sorted(CODE), wd)
(WORK / f"smoke_{V}_D_log.txt").write_text(txt, encoding="utf-8")
print(f"\n== D 점검 ({V}, 채점 재실행과 같은 길) ==")
RD = json.load(open(wd / "h3s_report.json")) if (wd / "h3s_report.json").exists() else {}
check("D1 끝까지 감, 장치 하나에 fold 다섯 개, 검증 행 다시 계산 없음", err is None and "== H3S DONE ==" in txt and "FAIL ==" not in txt and "FAILED" not in txt
      and RD.get("rerun") is True and RD["env"]["plan"] == {"0": [0, 1, 2, 3, 4]} and RD["env"]["commit"] is False and "recheck" not in RD
      and all(f["re_rows"] == 0 and f["test_rows"] == len(dtest) for f in RD["folds"]) and RD["folds_done"] == [0, 1, 2, 3, 4])
if V == "a":
    sys.path.insert(0, str(ROOT / "analysis_v14/H22_pair_xenc"))
    import h22lib as H  # noqa: E402
    xd = RD.get("x_test", {})
    check("D2 X 슬롯이 test 행에 적용됨 (X 슬롯 > 0, 순서쌍 > 0)", xd.get("rows") == len(dtest) and xd.get("x_total", 0) > 0 and xd.get("pairs", 0) > 0 and not xd.get("capped"),
          f"X {xd.get('x_total')}개 {xd.get('X')}, 순서쌍 {xd.get('pairs')}개, 1순위 바뀐 지문 {xd.get('changed')}개")
    Gd, cl = G["test_lp_gate"], G["x_clusters"]
    std, _ = H.partner_struct(Gd, cl, np.arange(len(dtest)))
    need = sorted(H.need_keys(std) | {(j, i, n_) for i, j, n_ in H.need_keys(std)})
    with contextlib.redirect_stdout(io.StringIO()):
        um, utok = G["build_deberta"](str(DEB), cpu)
        uxe = G["H22XEnc"](um.backbone, torch.zeros(4, um.backbone.config.hidden_size), None)
        useq = G["H22Seqs"](G["h22_tokenize"](utok, dtest.text.tolist()), utok.cls_token_id, utok.sep_token_id, utok.pad_token_id, 640)
        per = []
        for seed in (42, 142, 242):
            uxe.load_state_dict(torch.load(XW[seed], map_location="cpu", weights_only=True)["state"])
            s4 = G["h22_score"](uxe, useq, [p[0] for p in need], [p[1] for p in need], cpu)
            per.append(s4[np.arange(len(need)), [H.NAMES.index(p[2]) for p in need]].astype(np.float64))
    key = {p: float(v) for p, v in zip(need, np.mean(per, axis=0))}
    cdict = {n_: {} for n_ in H.NAMES}
    for (i, j, n_), v in key.items():
        cdict[n_][(i, j)] = (v - key[(j, i, n_)]) / 2
    ref = H.redistribute_slots(Gd, H.zvals(std, types.SimpleNamespace(c=cdict)), {k: float(v) for k, v in G["CFG"]["b3_x_T"].items()}, H.BETA)
    check("D3 커널의 X 슬롯 뒤 test_lp = 점검 쪽에서 따로 계산한 세 시드 평균 점수를 h22lib 식에 넣은 값", np.abs(ref - G["test_lp"]).max() < 1e-5
          and int((ref.argmax(1) != G["test_lp"].argmax(1)).sum()) == 0 and np.abs(per[0] - per[2]).max() > 1e-3,
          f"최대 차이 {np.abs(ref - G['test_lp']).max():.2e} | 순서쌍 {len(need)}개")
check("D4 중심화·Sinkhorn이 게이트(·X) 뒤 값에서 이어짐 (200행 이상이라 Sinkhorn 켜짐)", len(dtest) >= G["CFG"]["sinkhorn_min_rows"]
      and (G["sinkhorn_balance"](G["center_by_cluster_gamma"](G["test_lp"], G["clusters"], G["GAMMA_FNS"][G["CFG"]["center_gamma"]]), G["CFG"]["sinkhorn_rho"],
                                 G["CFG"]["sinkhorn_iters"], G["CFG"]["sinkhorn_damping"]).argmax(1) == G["final_lp"].argmax(1)).all())
subd = pd.read_parquet(wd / "submission.parquet")
check("D5 submission.parquet (240행, 2) id·model", subd.shape == (len(dtest), 2) and (subd.id.astype(str).values == dtest.id.astype(str).values).all()
      and subd.model.isin(G["LABELS"]).all() and (subd.model.map(G["L2I"]).values == G["final_lp"].argmax(1)).all(),
      f"라벨 {subd.model.nunique()}종, 가장 많은 라벨 {subd.model.value_counts().iloc[0]}개")
print(f"D 시간(초): {RD.get('segments_s')}")
print(f"\n최대 메모리(RSS) {rss_gb():.2f}GB")
print(f"== SMOKE {V} {'끝' if ok else '실패'} == {(time.time() - T0) / 60:.1f}분", flush=True)
sys.exit(0 if ok else 1)
