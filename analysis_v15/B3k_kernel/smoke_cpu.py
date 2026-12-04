"""v15-B3k CPU 점검 (design.md 6장 L5 ~ L7): B3k 커널 노트북 전체를 작은 가짜 모델로 돌려 봅니다.

- 모델: 작은 무작위 Qwen3(out/v12/H4/cpu_check/tiny_qwen3, 18층, hidden 32)를 4B 자리와 8B 자리에 같이 쓰고(8B config assert는
  NTL_B3_CPU_CHECK=1로 이 점검에서만 끔), 작은 무작위 DeBERTa(out/v11/H4/smoke/tiny_base, 2층, hidden 32)를 DeBERTa 분기와 교차 인코더에 씁니다.
- 가짜 입력 폴더: 대회 데이터(진짜 train, test 3행), 대리 행(진짜 대리 행 가운데 같은 프롬프트 지문이 많은 것부터 약 120행),
  가짜 4B fold 어댑터 5개 + 전체 1개, 가짜 8B fold 어댑터 10개, 가짜 DeBERTa 가중치·OOF, 가짜 교차 인코더 가중치 2개,
  진짜 8B 두 시드 평균 OOF와 진짜 OOF 짝 점수 표(둘 다 작음, 심볼릭 링크).
실행:
  W. 진짜 가중치 파일의 키·cfg가 커널의 확인을 통과하는지 (파일만 읽음, 모델은 만들지 않음)
  A. (L5) 전체 셀: 셀 순서, 경로, 출력 형식, 8B fold 10개 연결, 대리 경로, 끝 표시. + 교차 인코더 두 시드 평균 단위 점검
  B. (L6) 멈춤 규칙: B1 = fold 3개 뒤 멈춤, B2 = 처음부터 멈춤(8B 몫 0 = v15 블렌드), 둘 다 제출 파일이 나옴
  C. (L7) 실패: 8B 어댑터 라벨 순서가 다르면, 교차 인코더 가중치가 없으면 "== B3K FAIL =="로 멈추고 제출 파일이 없음
  D. 채점 재실행과 같은 길: test 240행(200행 이상이라 Sinkhorn 켜짐), KAGGLE_IS_COMPETITION_RERUN, 대리 계산 없음, X 슬롯이 test에 적용됨
사용: <torch가 있는 python> -I smoke_cpu.py <B3k 커널 nb> <작업 폴더(새 폴더)>
"""
import contextlib, hashlib, io, json, os, shutil, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
NB, WORK = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
os.environ["MPLBACKEND"] = "Agg"
MODEL = WORK / "tiny_qwen3"
shutil.copytree(ROOT / "out/v12/H4/cpu_check/tiny_qwen3", MODEL)
DEB = ROOT / "out/v11/H4/smoke/tiny_base"
INP = WORK / "input"
WDS = INP / "datasets/blkbeansoymilk/ntl-v15-b3k-weights"   # 새 비공개 데이터셋 자리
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
I8 = next(i for i, s in CODE.items() if s.startswith("# v15-B3k: 8B 넷째 분기"))
IXD = next(i for i, s in CODE.items() if s.startswith("# v15-B3k: X 슬롯 재분배 정의"))
IXR = next(i for i, s in CODE.items() if s.startswith("# v15-B3k: X 슬롯 재분배 실행"))
ISUM = next(i for i, s in CODE.items() if s.startswith("# v15-B3k: 요약"))
IDEB = next(i for i, s in CODE.items() if s.startswith("# v11-H4 제출: DeBERTa 가중치만 H4로"))
ISUB = next(i for i, s in CODE.items() if s.startswith("submission = pd.DataFrame("))
assert CODE[8].startswith("import gc, glob, json") and CODE[18].startswith("import torch") and CODE[19].startswith("holdout_idx")
assert 19 < I8 < IDEB < IXD < IXR < ISUB < ISUM, (I8, IDEB, IXD, IXR, ISUB, ISUM)
print(f"노트북 {NB.name}: 셀 {len(nb['cells'])}개, 코드 셀 {sorted(CODE)} | md5 {hashlib.md5(NB.read_bytes()).hexdigest()}")
print(f"셀 순서: 4B LoRA 19 → 8B {I8} → DeBERTa {IDEB}·{IDEB + 1} → 블렌드·게이트 → X 슬롯 {IXD}·{IXR} → 중심화·Sinkhorn → 제출 {ISUB} → 요약 {ISUM}")

# ================================================================ W. 진짜 가중치 파일의 키·cfg (모델은 만들지 않음)
import torch  # noqa: E402

print("\n== W 점검 (진짜 가중치 파일) ==")
REAL8 = [ROOT / f"out/v12/H6/stage2/ntl_lora_v12h6_8b_fold{k}.pt" for k in range(5)] + \
        [ROOT / f"out/v15/R3/ntl_lora_v15r3_s1042_fold{k}.pt" for k in range(5)]
REALX = [ROOT / f"out/v14/H22/weights/xenc_seed{s}.pt" for s in (42, 142)]
real8_keys, real8_n, real8_cfg, real8_labels = [], [], [], []
for p in REAL8:
    ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
    real8_keys.append(frozenset(ck["state"]))
    real8_n.append(sum(v.numel() for v in ck["state"].values()))
    real8_cfg.append({k: ck["cfg"].get(k) for k in ("echo_input", "keep_layers", "depths", "lora_r", "lora_alpha", "max_len", "base_preference")})
    real8_labels.append(list(ck["labels"]))
    del ck
check("W1 진짜 8B 어댑터 10개: 키 집합이 서로 같고 학습 파라미터 8,241,170개", len(set(real8_keys)) == 1 and set(real8_n) == {8241170},
      f"키 {len(real8_keys[0])}개")
dk = torch.load(ROOT / "out/v11/H4/kaggle_ds/ntl_deb_v11h4_full.pt", map_location="cpu", weights_only=True, mmap=True)
deb_bk = {k for k in dk["state"] if k.startswith("backbone.")}
del dk
realx = []
for p in REALX:
    ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
    realx.append(dict(keys=set(ck["state"]), pairs=ck["pairs"], seed=ck["seed"], max_len=ck["cfg"]["h22_max_len"], head=tuple(ck["state"]["head.weight"].shape)))
    del ck
check("W2 진짜 교차 인코더 2개: 백본 키 = v15 커널이 strict로 읽는 DeBERTa 가중치(ntl_deb_v11h4_full.pt)의 백본 키, 머리 [4, 1024]",
      all(r["keys"] == deb_bk | {"head.weight"} and r["head"] == (4, 1024) and r["max_len"] == 640 for r in realx) and [r["seed"] for r in realx] == [42, 142],
      f"키 {len(realx[0]['keys'])}개, seed {[r['seed'] for r in realx]}")

# ================================================================ 입력 폴더
(INP / "competitions/name-that-llm").mkdir(parents=True)
for f in ["train.csv", "test.csv", "sample_submission.parquet"]:
    os.symlink(ROOT / "data/name-that-llm" / f, INP / "competitions/name-that-llm" / f)
px_all = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
size = px_all.groupby("prompt_key").size().sort_values(ascending=False, kind="stable")
keys_px, keys_d, n = [], [], 0
for kk, v in size.items():   # 지문이 많은 프롬프트부터: 앞의 약 240행은 D의 가짜 test, 그다음 약 120행은 대리 행
    if n < 240:
        keys_d.append(kk)
    elif n < 360:
        keys_px.append(kk)
    else:
        break
    n += v
px = px_all[px_all.prompt_key.isin(keys_px)].reset_index(drop=True)
dtest = px_all[px_all.prompt_key.isin(keys_d)].reset_index(drop=True)
(INP / "datasets/blkbeansoymilk/ntl-h41-proxy").mkdir(parents=True)
px.to_parquet(INP / "datasets/blkbeansoymilk/ntl-h41-proxy/h41_proxy.parquet", index=False)
print(f"대리 행 {len(px)}개 (프롬프트 {len(keys_px)}개, 라벨 {px.model.nunique()}개) | D의 가짜 test {len(dtest)}행 (프롬프트 {len(keys_d)}개)")
WDS.mkdir(parents=True)
os.symlink(ROOT / "out/v15/R3/ntl_lora_v15r3_savg_oof.npz", WDS / "ntl_lora_v15r3_savg_oof.npz")
os.symlink(ROOT / "out/v14/H22/s_avg/xenc_scores_avg.parquet", WDS / "xenc_scores_avg.parquet")

SMOKE_CFG = dict(force_lora=True)
os.environ.update(NTL_CFG=json.dumps(SMOKE_CFG), NTL_INPUT=str(INP), NTL_BASE_MODEL=str(MODEL), NTL_B3_BASE_MODEL=str(MODEL),
                  NTL_DEB_MODEL=str(DEB), NTL_B3_CPU_CHECK="1", NTL_WORK=str(WORK / "prep"))
(WORK / "prep").mkdir()

# 가짜 가중치: 설정(8), 모델 정의(18), DeBERTa 정의(IDEB), X 슬롯 정의(IXD) 셀만 실행해 작은 모델로 만들어 저장
P = {"__name__": "__prep__"}
with contextlib.redirect_stdout(io.StringIO()):
    for i in (8, 18, IDEB, IXD):
        exec(compile(CODE[i], f"<prep cell {i}>", "exec"), P)
    cpu = torch.device("cpu")
    pm, ptok = P["build_classifier"](str(MODEL), cpu)
CFGP, LABELS = P["CFG"], P["LABELS"]
A4 = INP / "datasets/blkbeansoymilk/ntl-lora-weights-v9-fullpool"
A4.mkdir(parents=True)


def fake_adapter(seed, path, cfg, labels=LABELS):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in pm.parameters():
            if p.requires_grad:
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    torch.save({"state": P["trainable_state"](pm), "cfg": cfg, "labels": labels}, path)


for k in range(5):
    fake_adapter(100 + k, A4 / P["FOLD_FILES"][k], dict(echo_input=True, lora_pool_mode="full"))
fake_adapter(199, A4 / P["FULL_FILE"], dict(echo_input=True, lora_pool_mode="full"))
CFG8 = {k: CFGP[k] for k in ("echo_input", "keep_layers", "depths", "lora_r", "lora_alpha", "max_len")}
CFG8.update(base_preference=["8b-base"], lora_pool_mode="sample")
check("W3 커널이 보는 8B 어댑터 cfg 값 = 진짜 어댑터 10개의 cfg", all(c == {k: CFG8[k] for k in c} for c in real8_cfg) and all(l == LABELS for l in real8_labels),
      str(real8_cfg[0]))
tiny_keys = frozenset(n_ for n_, p in pm.named_parameters() if p.requires_grad)
check("W4 진짜 8B 어댑터의 키 이름 = 커널 build_classifier의 학습 파라미터 이름 (작은 18층 모델로 확인)", real8_keys[0] == tiny_keys, f"{len(tiny_keys)}개")
SEEDS8 = [(tag, pat) for tag, pat in CFGP["b3_seeds"]]
A8 = {}
for si, (tag, pat) in enumerate(SEEDS8):
    for k in range(5):
        A8[(tag, k)] = WDS / pat.format(k=k)
        fake_adapter(1000 * (si + 1) + k, A8[(tag, k)], CFG8)
check("W5 8B 파일 이름 = 진짜 파일 이름", sorted(p.name for p in A8.values()) == sorted(p.name for p in REAL8))
del pm
# DeBERTa: 가짜 full 가중치 + OOF (OOF는 진짜 v11 OOF의 deb 열이 아니라 작은 모델과 무관한 무작위. 게이트 학습이 돌기만 하면 됨)
D4 = INP / "datasets/blkbeansoymilk/ntl-deberta-v11h4"
D4.mkdir(parents=True)
torch.manual_seed(0)
with contextlib.redirect_stdout(io.StringIO()):
    dm, dtok = P["build_deberta"](str(DEB), cpu)
with torch.no_grad():
    dm.head.weight.normal_(0, 0.5)
dcfg = {k: v for k, v in CFGP.items() if k.startswith("deb_")}
torch.save({"state": P["deb_state"](dm), "cfg": dcfg, "labels": LABELS}, D4 / P["DEB_FULL_FILE"])
train_ids = pd.read_csv(ROOT / "data/name-that-llm/train.csv").id.astype(str).values
rng = np.random.default_rng(0)
np.savez(D4 / P["DEB_OOF_FILE"], oof=rng.normal(0, 1, (len(train_ids), 18)).astype(np.float32), ids=train_ids.astype("U"))
# 교차 인코더: 가짜 가중치 2개 (진짜와 같은 키 구조·fp16·cfg·pairs·seed)
XW = {}
for seed in CFGP["b3_x_seeds"]:
    torch.manual_seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        xm_, _ = P["build_deberta"](str(DEB), cpu)
    with torch.no_grad():
        for p in xm_.backbone.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    xe = P["H22XEnc"](xm_.backbone, torch.randn(4, xm_.backbone.config.hidden_size) * 0.5, None)
    XW[seed] = WDS / CFGP["b3_x_file"].format(seed=seed)
    torch.save({"state": {k: (v.half() if v.is_floating_point() else v) for k, v in xe.state_dict().items()},
                "cfg": dict(h22_max_len=640, h22_infer_batch=32), "pairs": {n_: list(P["PAIRS"][n_]) for n_ in P["NAMES"]}, "seed": seed}, XW[seed])
    if seed == CFGP["b3_x_seeds"][0]:
        tiny_x_keys = set(xe.state_dict())
check("W6 교차 인코더 파일 이름 = 진짜 파일 이름, 키 구조(backbone.* + head.weight)", sorted(p.name for p in XW.values()) == sorted(p.name for p in REALX)
      and {k.split(".")[0] for k in tiny_x_keys} == {"backbone", "head"} and {k.split(".")[0] for k in realx[0]["keys"]} == {"backbone", "head"})
del P, dm
print(f"가짜 입력 폴더: {sorted(str(p.relative_to(INP)) for p in INP.rglob('*') if p.is_file() or p.is_symlink())}")


def run_cells(label, G, idxs, work):
    """코드 셀 idxs를 차례로 exec. 출력 글과 예외를 돌려줍니다."""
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


test_ids = pd.read_csv(ROOT / "data/name-that-llm/test.csv").id.astype(str).values

# ================================================================ A. 전체 (L5)
wa = WORK / "run_A"
os.environ["NTL_WORK"] = str(wa)
G = {"__name__": "__main__"}
txt, err = run_cells("A 전체", G, sorted(CODE), wa)
print("\n== A 점검 (L5) ==")
check("A1 모든 셀이 순서대로 끝남, 끝 표시, 실패 표시 없음", err is None and "== B3K DONE ==" in txt and "== B3K FAIL ==" not in txt and "FAILED" not in txt)
R = json.load(open(wa / "b3k_report.json"))
m = R["marks"]
check("A2 구간 표시가 순서대로", list(m) == ["lora4", "b8", "gate", "xslot", "submission", "end"]
      and all(a <= b for a, b in zip(list(m.values()), list(m.values())[1:])), str(m))
fd = R["folds"]
want_files = [str(A8[(tag, k)]) for tag, _ in SEEDS8 for k in range(5)]
check("A3 8B fold 10개를 seed 42 fold 0 ~ 4, seed 1042 fold 0 ~ 4 순서로 입력 폴더에서 찾음", [f["file"] for f in fd] == want_files
      and [f["md5"] for f in fd] == [hashlib.md5(Path(p).read_bytes()).hexdigest() for p in want_files] and R["skipped"] == []
      and R["b8_folds_done"] == {"s42": 5, "s1042": 5})
check("A4 fold별 시간 기록: test 3행, 대리 행 전부", all(f["test_rows"] == 3 and f["proxy_rows"] == len(px) and f["load_s"] > 0 and f["test_s"] > 0
                                           and f["proxy_s"] > 0 and f["zero_rows"] == 0 for f in fd), f"대리 {len(px)}행")
check("A5 블렌드 가중치: 8B 몫 w를 lora에서 떼어 옴", R["weights"] == {"ng": 0.2, "lora": round(0.6 - G["CFG"]["b3_w"], 4), "deb": 0.2, "b8": G["CFG"]["b3_w"]}
      and "고정한 가중치: ng=0.2, lora=0.2, deb=0.2, b8=0.4" in txt, str(R["weights"]))
zt = np.load(wa / "b3k_test_logits.npz")
check("A6 b3k_test_logits.npz: 시드별 (5, 3, 18), b8_test = 두 시드 fold 평균의 평균", zt["b8_folds_s42"].shape == (5, 3, 18) and zt["b8_folds_s1042"].shape == (5, 3, 18)
      and np.abs(zt["b8_test"] - (zt["b8_folds_s42"].mean(0) + zt["b8_folds_s1042"].mean(0)) / 2).max() < 1e-6 and (zt["ids"] == test_ids).all()
      and np.abs(zt["b8_test"] - G["b8_test"]).max() == 0 and list(zt["labels"]) == G["LABELS"])
z8 = np.load(ROOT / "out/v15/R3/ntl_lora_v15r3_savg_oof.npz")
check("A7 8B OOF는 저장된 두 시드 평균 OOF 그대로", np.abs(G["b8_oof"] - z8["oof"]).max() == 0 and G["b8_oof"].shape == (2699, 18))
# 어댑터 연결: 점검 쪽에서 모델을 따로 만들어 (s42, 1)과 (s1042, 3) 어댑터로 다시 계산
with contextlib.redirect_stdout(io.StringIO()):
    cm, ctok = G["build_classifier"](str(MODEL), cpu)
zp = np.load(wa / "b3k_proxy.npz")
wired, differ = [], []
for tag, k in (("s42", 1), ("s1042", 3)):
    with contextlib.redirect_stdout(io.StringIO()):
        G["b3_load_adapter"](cm, A8[(tag, k)])
        lt = G["predict_logits"](cm, ctok, cpu, G["test"].text.values, G["CFG"]["b3_pred_bs"])
        lp_ = G["predict_logits"](cm, ctok, cpu, px.text.values[:6], G["CFG"]["b3_pred_bs"])
    wired += [float(np.abs(lt - zt[f"b8_folds_{tag}"][k]).max()), float(np.abs(lp_ - zp[f"b8_folds_{tag}"][k][:6]).max())]
    differ.append(float(np.abs(lt - zt[f"b8_folds_{tag}"][(k + 1) % 5]).max()))
    other = "s1042" if tag == "s42" else "s42"
    differ.append(float(np.abs(lt - zt[f"b8_folds_{other}"][k]).max()))
check("A8 8B (시드, fold)의 test·대리 로짓이 그 어댑터에서 나옴", max(wired) < 1e-3 and min(differ) > 1e-2,
      f"같은 어댑터 최대 차이 {max(wired):.2e}, 다른 fold·다른 시드와 차이 {min(differ):.2e}")
del cm
check("A9 4B LoRA 자리는 v15 그대로: fold 5개 평균, h41_test_logits.npz·h41_proxy_logits.npz", "테스트 로짓: fold 모델 5개 평균" in txt
      and np.load(wa / "h41_test_logits.npz")["lora_folds"].shape == (5, 3, 18) and np.load(wa / "h41_proxy_logits.npz")["lora_folds"].shape == (5, len(px), 18)
      and np.abs(G["lora_test"] - np.load(wa / "h41_test_logits.npz")["lora_folds"].mean(0)).max() < 1e-6)
xt = R["x_test"]
check("A10 X 슬롯 test: 실행됨, T·β가 상수와 같음, 교차 인코더 두 시드", xt["rows"] == 3 and xt["T"] == {k: float(v) for k, v in G["CFG"]["b3_x_T"].items()}
      and R["xenc"]["seeds"] == [42, 142] and [Path(f).name for f in R["xenc"]["files"]] == ["xenc_seed42.pt", "xenc_seed142.pt"]
      and "[B3K] X 슬롯 test 적용" in txt, f"X {xt['x_total']}개 (3행이라 0일 수 있음), 순서쌍 {xt['pairs']}개")
pr = R.get("proxy")
check("A11 대리 test 경로: v15 구성과 B3 구성의 BA, 1순위 다른 비율, b3k_proxy.npz", pr is not None and pr["rows"] == len(px)
      and set(pr["ba"]) == {"v15", "b3_noX", "b3", "v15_gate", "b3_gate", "b3_gate_x"} and 0 <= pr["diff_v15"] <= 1 and pr["gate_fn_maxdiff"] < 1e-9
      and pr["folds8"] == {"s42": 5, "s1042": 5} and zp["G3"].shape == (len(px), 18) and zp["G4x"].shape == (len(px), 18)
      and (zp["ids"] == px.id.astype(str).values).all() and (zp["y"] == px.model.map(G["L2I"]).values).all()
      and zp["s_by_seed"].shape == (2, len(zp["pair_i"])), f"대리 X {pr and pr['x']['x_total']}개, 순서쌍 {pr and pr['x']['pairs']}개, 1순위 다른 비율 {pr and pr['diff_v15']:.3f}")
# 대리 경로 다시 계산: 저장된 G4, 순서쌍 점수 → h22lib 식 (ntl_eval이 쓰는 그 함수)과 같은 G4x
sys.path.insert(0, str(ROOT / "analysis_v14/H22_pair_xenc"))
import h22lib as H  # noqa: E402
import types  # noqa: E402
pairs = list(zip(zp["pair_i"].tolist(), zp["pair_j"].tolist(), zp["pair_name"].tolist()))
s_avg = zp["s_by_seed"].mean(0)
key = {p: float(v) for p, v in zip(pairs, s_avg)}
cdict = {n_: {} for n_ in H.NAMES}
for (i, j, n_), v in key.items():
    cdict[n_][(i, j)] = (v - key[(j, i, n_)]) / 2
stp, _ = H.partner_struct(zp["G4"], zp["clusters"], np.arange(len(px)))
G4x_ref = H.redistribute_slots(zp["G4"], H.zvals(stp, types.SimpleNamespace(c=cdict)), {k: float(v) for k, v in G["CFG"]["b3_x_T"].items()}, H.BETA)
check("A12 대리 X 슬롯 뒤 값 = h22lib(partner_struct → zvals → redistribute_slots)에 저장된 점수를 넣은 값", np.abs(G4x_ref - zp["G4x"]).max() < 1e-9
      and (len(pairs) == 0 or np.abs(zp["s_by_seed"][0] - zp["s_by_seed"][1]).max() > 1e-4),
      f"최대 차이 {np.abs(G4x_ref - zp['G4x']).max():.2e} | X {sum(len(stp[n_][0]) for n_ in H.NAMES)}개")
oc = R.get("oof_check")
check("A13 커널 안 OOF 점검이 돌고(작은 가짜 모델이라 기대값과 어긋남으로 나와야 함) 파일 저장", oc is not None and oc["ok"] is False and (wa / "b3k_oof_check.npz").exists()
      and "어긋남" in txt and oc["stat"]["x"] > 0, f"SK {oc and round(oc['sk'], 4)} (기대 {oc and oc['expect']['sk']}), X {oc and oc['stat']['used']} / {oc and oc['stat']['x']}")
tc = R.get("test_compare")
check("A14 공개 test 비교(v15 경로 대 B3 경로) 기록", tc is not None and tc["rows"] == 3 and 0 <= tc["diff_v15"] <= 3 and (wa / "b3k_test_compare.npz").exists(), str(tc))
sub = pd.read_parquet(wa / "submission.parquet")
check("A15 submission.parquet (3, 2) id·model, 라벨은 LABELS 안", sub.shape == (3, 2) and list(sub.columns) == ["id", "model"]
      and (sub.id.astype(str).values == test_ids).all() and sub.model.isin(G["LABELS"]).all() and R["submission"]["shape"] == [3, 2], str(sub.model.tolist()))
check("A16 시간 표", set(R["segments_s"]) == {"n-gram + 4B LoRA 자리", "8B 분기", "DeBERTa·블렌드·게이트", "X 슬롯", "중심화·Sinkhorn·제출", "요약"}
      and abs(sum(R["segments_s"].values()) - m["end"]) < 1.0 and R["b8_test_s_per_row"] > 0 and R["b8_proxy_s_per_row"] > 0, str(R["segments_s"]))

# ---- 교차 인코더 단위 점검: b3_x_score_all의 s = 두 시드 가중치로 따로 계산한 s의 평균
print("\n== U 점검 (교차 인코더 두 시드 평균) ==")
upairs = [(0, 1, "gem"), (1, 0, "gem"), (2, 5, "glm"), (5, 2, "glm"), (3, 4, "fg53"), (4, 3, "fg53"), (0, 7, "fgfl"), (7, 0, "fgfl")]
utexts = px.text.tolist()[:8]
with contextlib.redirect_stdout(io.StringIO()):
    jobs = {"u": dict(texts=utexts, pairs=upairs, strict=True)}
    G["b3_x_score_all"](jobs)
    um, utok = G["build_deberta"](str(DEB), cpu)
    uxe = G["H22XEnc"](um.backbone, torch.zeros(4, um.backbone.config.hidden_size), None)
    useq = G["H22Seqs"](G["h22_tokenize"](utok, utexts), utok.cls_token_id, utok.sep_token_id, utok.pad_token_id, 640)
    per = []
    for seed in (42, 142):
        uxe.load_state_dict(torch.load(XW[seed], map_location="cpu", weights_only=True)["state"])
        s4 = G["h22_score"](uxe, useq, [p[0] for p in upairs], [p[1] for p in upairs], cpu)
        per.append(s4[np.arange(len(upairs)), [G["NAMES"].index(p[2]) for p in upairs]])
uc = G["b3_x_cdict"](upairs, jobs["u"]["s"])
check("U1 b3_x_score_all의 s = 시드 42·142 가중치로 따로 계산한 자기 쌍 머리 점수의 평균", np.abs(jobs["u"]["s"] - np.mean(per, axis=0)).max() < 1e-5
      and np.abs(per[0] - per[1]).max() > 1e-3, f"최대 차이 {np.abs(jobs['u']['s'] - np.mean(per, axis=0)).max():.2e}, 시드 사이 차이 {np.abs(per[0] - per[1]).max():.2e}")
check("U2 c(i, j) = (s(i, j) − s(j, i)) / 2, 반대칭", all(abs(uc[n_][(i, j)] + uc[n_][(j, i)]) < 1e-12 for i, j, n_ in upairs)
      and abs(uc["gem"][(0, 1)] - (jobs["u"]["s"][0] - jobs["u"]["s"][1]) / 2) < 1e-12)
del um, uxe

# ================================================================ B. 멈춤 규칙 (L6)
TAIL = [i for i in sorted(CODE) if i >= I8]


def reset(work):
    G.update(WORK_DIR=work)
    G["B3"].update(folds=[], skipped=[], notes=[], marks={})
    for k in ("build8", "b8_folds_done", "proxy", "oof_check", "test_compare", "x_test", "xenc"):
        G["B3"].pop(k, None)


wb1 = WORK / "run_B1"
reset(wb1)
real_pred, calls = G["predict_logits"], []


def pred_then_stop(model, tok, device, texts, bs=None):
    # 8B 셀은 b3_load_adapter를 다시 정의하므로(셀을 다시 실행하면 덮어씀) 셀 18의 predict_logits에 겁니다
    out = real_pred(model, tok, device, texts, bs)
    if len(texts) == len(G["test"]):
        calls.append(len(texts))
        if len(calls) == 3:
            G["CFG"]["b3_stop_h"] = 0.0  # fold 3개의 test 추론 뒤 멈춤 시각을 지나게 함
    return out


G["predict_logits"] = pred_then_stop
txt, err = run_cells("B1 fold 3개 뒤 멈춤", G, [I8], wb1)
G["predict_logits"] = real_pred
print("\n== B1 점검 (L6) ==")
RB = json.load(open(wb1 / "b3k_report.json"))
ztb = np.load(wb1 / "b3k_test_logits.npz")
check("B1-1 seed 42 fold 0, 1, 2만 돌고 나머지 7개는 건너뜀, 기록됨", err is None and [(f["seed"], f["fold"]) for f in RB["folds"]] == [("s42", 0), ("s42", 1), ("s42", 2)]
      and [(s["seed"], s["fold"]) for s in RB["skipped"]] == [("s42", 3), ("s42", 4)] + [("s1042", k) for k in range(5)] and txt.count("[B3K] SKIP 8B") == 7
      and RB["b8_folds_done"] == {"s42": 3, "s1042": 0})
check("B1-2 8B test 로짓 = 끝낸 fold 3개 평균 (A의 같은 fold 값과 같음)", np.abs(ztb["b8_test"] - zt["b8_folds_s42"][:3].mean(0)).max() < 1e-5
      and "b8_folds_s1042" not in ztb.files and G["b8_oof"] is not None)

wb2 = WORK / "run_B2"
reset(wb2)
G["CFG"]["b3_stop_h"] = 0.0
txt, err = run_cells("B2 처음부터 멈춤", G, TAIL, wb2)
print("\n== B2 점검 (L6) ==")
RB = json.load(open(wb2 / "b3k_report.json"))
check("B2-1 끝까지 감, 8B fold 10개 모두 건너뜀", err is None and "== B3K DONE ==" in txt and "== B3K FAIL ==" not in txt and RB["folds"] == []
      and len(RB["skipped"]) == 10 and G["b8_oof"] is None and G["b8_test"] is None and not (wb2 / "b3k_test_logits.npz").exists())
check("B2-2 8B 몫 0: 블렌드 가중치가 v15와 같음, 알림 기록", RB["weights"] == {"ng": 0.2, "lora": 0.6, "deb": 0.2} and any("8B 몫을 0" in s for s in RB["notes"])
      and "고정한 가중치: ng=0.2, lora=0.6, deb=0.2" in txt, str(RB["weights"]))
subb = pd.read_parquet(wb2 / "submission.parquet")
check("B2-3 제출 파일이 나옴 (3, 2), X 슬롯은 그대로 실행", subb.shape == (3, 2) and subb.model.isin(G["LABELS"]).all() and "x_test" in RB and "oof_check" not in RB
      and "proxy" not in RB, str(subb.model.tolist()))
G["CFG"]["b3_stop_h"] = 8.0

# ================================================================ C. 실패 (L7)
print("\n== C 점검 (L7) ==")
wc1 = WORK / "run_C1"
reset(wc1)
bad = WORK / "bad_adapter.pt"
ck = torch.load(A8[("s1042", 2)], map_location="cpu", weights_only=True)
ck["labels"] = LABELS[1:] + LABELS[:1]
torch.save(ck, bad)
real_find = G["find_optional"]
G["find_optional"] = lambda n_: bad if n_ == A8[("s1042", 2)].name else real_find(n_)
txt, err = run_cells("C1 라벨 순서가 다른 8B 어댑터", G, [I8], wc1)
check("C1 8B 어댑터 라벨 순서가 다르면 실패 표시로 멈추고 제출 파일 없음", isinstance(err, AssertionError) and "== B3K FAIL == (8B 분기) AssertionError" in txt
      and "라벨 순서가 노트북 LABELS와 다릅니다" in txt and not (wc1 / "submission.parquet").exists() and "== B3K DONE ==" not in txt)
wc2 = WORK / "run_C2"
reset(wc2)
G["find_optional"] = lambda n_: None if n_ == A8[("s42", 4)].name else real_find(n_)
txt, err = run_cells("C2 8B 어댑터 하나가 없음", G, [I8], wc2)
check("C2 8B 어댑터가 없으면 실패 표시로 멈춤 (학습하지 않음)", isinstance(err, AssertionError) and "== B3K FAIL == (8B 분기) AssertionError: 8B fold 어댑터가 입력에 없습니다" in txt
      and "stage" not in txt and not list(wc2.glob("*.pt")))
# X 슬롯 실패: A의 상태(8B 있음)를 다시 만들 필요 없이, B2 뒤 상태(게이트 뒤 test_lp가 있음)에서 X 슬롯 실행 셀만 다시 돌림
wc3 = WORK / "run_C3"
reset(wc3)
G["find_optional"] = lambda n_: None if n_ == "xenc_seed142.pt" else real_find(n_)
G["test_lp"] = G["test_lp_gate"]
txt, err = run_cells("C3 교차 인코더 가중치 하나가 없음", G, [IXR], wc3)
check("C3 교차 인코더 가중치가 없으면 실패 표시로 멈추고 제출 파일 없음", isinstance(err, AssertionError) and "== B3K FAIL == (X 슬롯) AssertionError: xenc_seed142.pt가 입력에 없습니다" in txt
      and not (wc3 / "submission.parquet").exists())
badx = WORK / "bad_xenc.pt"
ck = torch.load(XW[142], map_location="cpu", weights_only=True)
ck["state"].pop("head.weight")
torch.save(ck, badx)
G["find_optional"] = lambda n_: badx if n_ == "xenc_seed142.pt" else real_find(n_)
G["test_lp"] = G["test_lp_gate"]
txt, err = run_cells("C4 교차 인코더 가중치 키가 모자람", G, [IXR], WORK / "run_C4")
check("C4 교차 인코더 가중치 키가 모자라면 strict 읽기에서 실패 표시로 멈춤", isinstance(err, RuntimeError) and "== B3K FAIL == (X 슬롯) RuntimeError" in txt and "head.weight" in txt)
G["find_optional"] = real_find
del G

# ================================================================ D. 채점 재실행과 같은 길: test 240행
INP_D = WORK / "input_D"
(INP_D / "competitions/name-that-llm").mkdir(parents=True)
os.symlink(ROOT / "data/name-that-llm/train.csv", INP_D / "competitions/name-that-llm/train.csv")
dtest[["id", "text"]].to_csv(INP_D / "competitions/name-that-llm/test.csv", index=False)
os.symlink(INP / "datasets", INP_D / "datasets")
wd = WORK / "run_D"
os.environ.update(NTL_INPUT=str(INP_D), NTL_WORK=str(wd), KAGGLE_IS_COMPETITION_RERUN="1")
G = {"__name__": "__main__"}
txt, err = run_cells("D test 240행", G, sorted(CODE), wd)
print("\n== D 점검 (채점 재실행과 같은 길) ==")
RD = json.load(open(wd / "b3k_report.json")) if (wd / "b3k_report.json").exists() else {}
check("D1 끝까지 감, 대리 계산 없음", err is None and "== B3K DONE ==" in txt and "== B3K FAIL ==" not in txt and "FAILED" not in txt and RD.get("rerun") is True
      and G["H41_PROXY"] is None and "proxy" not in RD and "oof_check" not in RD and "test_compare" not in RD and not (wd / "b3k_proxy.npz").exists()
      and all(f["proxy_rows"] == 0 for f in RD["folds"]) and len(RD["folds"]) == 10)
xd = RD.get("x_test", {})
check("D2 X 슬롯이 test 행에 적용됨 (X 슬롯 > 0, 순서쌍 > 0)", xd.get("rows") == len(dtest) and xd.get("x_total", 0) > 0 and xd.get("pairs", 0) > 0 and not xd.get("capped"),
      f"X {xd.get('x_total')}개 {xd.get('X')}, 순서쌍 {xd.get('pairs')}개, 짝 상대 최대 {xd.get('partners_max')}개, 1순위 바뀐 지문 {xd.get('changed')}개")
# X 슬롯 뒤 값 다시 계산: 게이트 뒤 test_lp_gate + 점검 쪽에서 따로 계산한 두 시드 점수 → h22lib
Gd, cl = G["test_lp_gate"], G["x_clusters"]
std, _ = H.partner_struct(Gd, cl, np.arange(len(dtest)))
need = sorted(H.need_keys(std) | {(j, i, n_) for i, j, n_ in H.need_keys(std)})
with contextlib.redirect_stdout(io.StringIO()):
    um, utok = G["build_deberta"](str(DEB), cpu)
    uxe = G["H22XEnc"](um.backbone, torch.zeros(4, um.backbone.config.hidden_size), None)
    useq = G["H22Seqs"](G["h22_tokenize"](utok, dtest.text.tolist()), utok.cls_token_id, utok.sep_token_id, utok.pad_token_id, 640)
    per = []
    for seed in (42, 142):
        uxe.load_state_dict(torch.load(XW[seed], map_location="cpu", weights_only=True)["state"])
        s4 = G["h22_score"](uxe, useq, [p[0] for p in need], [p[1] for p in need], cpu)
        per.append(s4[np.arange(len(need)), [H.NAMES.index(p[2]) for p in need]].astype(np.float64))
key = {p: float(v) for p, v in zip(need, np.mean(per, axis=0))}
cdict = {n_: {} for n_ in H.NAMES}
for (i, j, n_), v in key.items():
    cdict[n_][(i, j)] = (v - key[(j, i, n_)]) / 2
ref = H.redistribute_slots(Gd, H.zvals(std, types.SimpleNamespace(c=cdict)), {k: float(v) for k, v in G["CFG"]["b3_x_T"].items()}, H.BETA)
check("D3 커널의 X 슬롯 뒤 test_lp = 점검 쪽에서 따로 계산한 두 시드 평균 점수를 h22lib 식에 넣은 값", np.abs(ref - G["test_lp"]).max() < 1e-5
      and int((ref.argmax(1) != G["test_lp"].argmax(1)).sum()) == 0, f"최대 차이 {np.abs(ref - G['test_lp']).max():.2e} | 순서쌍 {len(need)}개")
check("D4 중심화·Sinkhorn이 X 슬롯 뒤 값에서 이어짐 (200행 이상이라 Sinkhorn 켜짐)", len(dtest) >= G["CFG"]["sinkhorn_min_rows"]
      and (G["sinkhorn_balance"](G["center_by_cluster_gamma"](G["test_lp"], G["clusters"], G["GAMMA_FNS"][G["CFG"]["center_gamma"]]), G["CFG"]["sinkhorn_rho"],
                                 G["CFG"]["sinkhorn_iters"], G["CFG"]["sinkhorn_damping"]).argmax(1) == G["final_lp"].argmax(1)).all()
      and (G["clusters"] == G["x_clusters"]).all())
subd = pd.read_parquet(wd / "submission.parquet")
check("D5 submission.parquet (240행, 2) id·model", subd.shape == (len(dtest), 2) and (subd.id.astype(str).values == dtest.id.astype(str).values).all()
      and subd.model.isin(G["LABELS"]).all() and (subd.model.map(G["L2I"]).values == G["final_lp"].argmax(1)).all(),
      f"라벨 {subd.model.nunique()}종, 가장 많은 라벨 {subd.model.value_counts().iloc[0]}개")
print(f"D 시간(초): {RD.get('segments_s')} | 교차 인코더 {RD.get('xenc', {}).get('s')}")

print(f"\n최대 메모리(RSS) {rss_gb():.2f}GB")
print(f"== SMOKE {'끝' if ok else '실패'} == {(time.time() - T0) / 60:.1f}분", flush=True)
sys.exit(0 if ok else 1)
