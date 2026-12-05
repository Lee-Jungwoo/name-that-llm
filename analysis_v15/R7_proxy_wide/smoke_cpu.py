"""재는 일 v15-R7 CPU 점검 (design.md 6장 P3): R7 커널 노트북 전체를 작은 가짜 모델로 두 번 돌립니다.

틀(가짜 입력 폴더, 작은 무작위 Qwen3·DeBERTa, 가짜 어댑터)은 analysis_v15/B3k_kernel/smoke_cpu.py에서 가져왔습니다.
- 실행 1: 대리 행 자리에 가짜 "H41 행" H(진짜 H41 대리 행 약 150개)를 넣어 그 행의 분기 로짓과 게이트 뒤 값을 만듭니다.
          저장 로짓 자리에는 다른 행 D의 무작위 값을 넣습니다(다시 계산이 "다름"을 잡는지 봄).
- 실행 2: 실행 1의 출력을 H의 저장 로짓으로 넣고, 대리 행 자리에 새 행 N(진짜 r7_proxy.parquet의 약 170행)을 넣습니다.
          (가) 다시 계산 최대 차이 ≤ 1e-3, 게이트 뒤 값 재현 ≤ 1e-6 (나) 표본 A·B의 네 구성 (다) X 슬롯 뒤 값 = h22lib 식 (마) 제출 파일·끝 표시
- 실행 3: 8B 셀부터 다시, r7_force_tier1로 단 규칙을 켬 → (라) 표본이 단 1로 줄고 기록됨
- (바) r7_eval.py가 실행 2·3의 출력으로 끝까지 돎
사용: <torch가 있는 python> -I smoke_cpu.py <R7 커널 nb> <작업 폴더(새 폴더)>
"""
import contextlib, hashlib, io, json, os, shutil, subprocess, sys, time, types
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NB, WORK = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
os.environ["MPLBACKEND"] = "Agg"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "analysis_v14/H22_pair_xenc"))
import make_saved  # noqa: E402
import h22lib as H  # noqa: E402

MODEL = WORK / "tiny_qwen3"
shutil.copytree(ROOT / "out/v12/H4/cpu_check/tiny_qwen3", MODEL)
DEB = ROOT / "out/v11/H4/smoke/tiny_base"
COMMON = WORK / "common"
WDS = COMMON / "ntl-v15-b3k-weights"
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
IDEB = next(i for i, s in CODE.items() if s.startswith("# v11-H4 제출: DeBERTa 가중치만 H4로"))
print(f"노트북 {NB.name}: 셀 {len(nb['cells'])}개 | md5 {hashlib.md5(NB.read_bytes()).hexdigest()}")

# ================================================================ 행 고르기
h_all = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
n_all = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_proxy.parquet")


def take(df, lo, hi):
    """지문이 많은 프롬프트부터 누적 행 수가 [lo, hi)인 프롬프트의 행."""
    size = df.groupby("prompt_key").size().sort_values(ascending=False, kind="stable")
    cum = size.cumsum() - size
    return df[df.prompt_key.isin(size.index[(cum >= lo) & (cum < hi)])].reset_index(drop=True)


Hdf, Ddf = take(h_all, 0, 150), take(h_all, 150, 190)
Ndf = take(n_all, 0, 170)
if Ndf.tier.nunique() < 2:  # 두 단이 다 있어야 실행 3을 볼 수 있음
    Ndf = pd.concat([Ndf, n_all[(n_all.tier == 2) & ~n_all.id.isin(Ndf.id)].head(30), n_all[(n_all.tier == 1) & ~n_all.id.isin(Ndf.id)].head(30)], ignore_index=True)
print(f"가짜 H41 행 H {len(Hdf)}개 (프롬프트 {Hdf.prompt_key.nunique()}) | 실행 1의 저장 로짓 자리 D {len(Ddf)}개 | 새 행 N {len(Ndf)}개 "
      f"(단 1 {int((Ndf.tier == 1).sum())} / 단 2 {int((Ndf.tier == 2).sum())}, 프롬프트 {Ndf.prompt_key.nunique()})")
assert Ndf.tier.nunique() == 2 and not set(Hdf.id) & set(Ddf.id)

# ================================================================ 공통 입력 (가짜 가중치)
(COMMON / "name-that-llm").mkdir(parents=True)
for f in ["train.csv", "test.csv", "sample_submission.parquet"]:
    os.symlink(ROOT / "data/name-that-llm" / f, COMMON / "name-that-llm" / f)
WDS.mkdir(parents=True)
os.symlink(ROOT / "out/v15/R3/ntl_lora_v15r3_savg_oof.npz", WDS / "ntl_lora_v15r3_savg_oof.npz")
os.symlink(ROOT / "out/v14/H22/s_avg/xenc_scores_avg.parquet", WDS / "xenc_scores_avg.parquet")


def make_input(name, new_df, h41_df, saved_path):
    inp = WORK / name
    (inp / "competitions").mkdir(parents=True)
    os.symlink(COMMON / "name-that-llm", inp / "competitions/name-that-llm")
    ds = inp / "datasets/blkbeansoymilk"
    ds.mkdir(parents=True)
    for d in ("ntl-lora-weights-v9-fullpool", "ntl-v15-b3k-weights", "ntl-deberta-v11h4"):
        os.symlink(COMMON / d, ds / d)
    (ds / "ntl-h41-proxy").mkdir()
    h41_df[["id", "text", "model", "prompt_key", "source"]].to_parquet(ds / "ntl-h41-proxy/h41_proxy.parquet", index=False)
    (ds / "ntl-v15-r7-proxy-data").mkdir()
    new_df.to_parquet(ds / "ntl-v15-r7-proxy-data/r7_proxy.parquet", index=False)
    os.symlink(saved_path, ds / "ntl-v15-r7-proxy-data/r7_h41_saved.npz")
    return inp


(COMMON / "ntl-lora-weights-v9-fullpool").mkdir()
(COMMON / "ntl-deberta-v11h4").mkdir()
rng = np.random.default_rng(0)
LAB18 = None
saved1 = WORK / "saved1.npz"
INP1 = WORK / "input1"   # make_input은 가짜 가중치와 saved1을 만든 뒤에 부름

os.environ.update(NTL_CFG=json.dumps(dict(force_lora=True)), NTL_INPUT=str(COMMON), NTL_BASE_MODEL=str(MODEL), NTL_B3_BASE_MODEL=str(MODEL),
                  NTL_DEB_MODEL=str(DEB), NTL_B3_CPU_CHECK="1", NTL_WORK=str(WORK / "prep"))
(WORK / "prep").mkdir()
import torch  # noqa: E402

P = {"__name__": "__prep__"}
with contextlib.redirect_stdout(io.StringIO()):
    for i in (8, 18, IDEB, IXD):
        exec(compile(CODE[i], f"<prep cell {i}>", "exec"), P)
    cpu = torch.device("cpu")
    pm, ptok = P["build_classifier"](str(MODEL), cpu)
CFGP, LABELS = P["CFG"], P["LABELS"]
L2I = {l: i for i, l in enumerate(LABELS)}
A4 = COMMON / "ntl-lora-weights-v9-fullpool"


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
for si, (tag, pat) in enumerate(CFGP["b3_seeds"]):
    for k in range(5):
        fake_adapter(1000 * (si + 1) + k, WDS / pat.format(k=k), CFG8)
del pm
D4 = COMMON / "ntl-deberta-v11h4"
torch.manual_seed(0)
with contextlib.redirect_stdout(io.StringIO()):
    dm, dtok = P["build_deberta"](str(DEB), cpu)
with torch.no_grad():
    dm.head.weight.normal_(0, 0.5)
torch.save({"state": P["deb_state"](dm), "cfg": {k: v for k, v in CFGP.items() if k.startswith("deb_")}, "labels": LABELS}, D4 / P["DEB_FULL_FILE"])
train_ids = pd.read_csv(ROOT / "data/name-that-llm/train.csv").id.astype(str).values
np.savez(D4 / P["DEB_OOF_FILE"], oof=rng.normal(0, 1, (len(train_ids), 18)).astype(np.float32), ids=train_ids.astype("U"))
for seed in CFGP["b3_x_seeds"]:
    torch.manual_seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        xm_, _ = P["build_deberta"](str(DEB), cpu)
    with torch.no_grad():
        for p in xm_.backbone.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    xe = P["H22XEnc"](xm_.backbone, torch.randn(4, xm_.backbone.config.hidden_size) * 0.5, None)
    torch.save({"state": {k: (v.half() if v.is_floating_point() else v) for k, v in xe.state_dict().items()},
                "cfg": dict(h22_max_len=640, h22_infer_batch=32), "pairs": {n_: list(P["PAIRS"][n_]) for n_ in P["NAMES"]}, "seed": seed},
               WDS / CFGP["b3_x_file"].format(seed=seed))
del P, dm

f32 = lambda *s: rng.normal(0, 1, s).astype(np.float32)
nd = len(Ddf)
make_saved.build(saved1, Ddf.id.astype(str).values, Ddf.model.map(L2I).values, LABELS, ng=f32(nd, 18), lora_full=f32(nd, 18), deb=f32(nd, 18), G3=f32(nd, 18),
                 G4=f32(nd, 18), lora_folds=f32(5, nd, 18), b8_folds_s42=f32(5, nd, 18), b8_folds_s1042=f32(5, nd, 18))
make_input("input1", Hdf.assign(tier=1, prompt_key_orig=Hdf.prompt_key), Ddf, saved1)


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
                print(f"[smoke] {label} 셀 {i} 예외: {type(e).__name__}: {str(e)[:300]}")
                break
            print(f"[smoke] {label} 셀 {i} 끝 | {(time.time() - T0) / 60:.1f}분", flush=True)
    return buf.getvalue(), err


WANT_RC = ["ng"] + [f"lora_fold{k}" for k in range(5)] + ["lora_full", "deb"] + [f"b8_{t}_fold{k}" for t in ("s42", "s1042") for k in range(5)]

# ================================================================ 실행 1: H 행의 로짓 만들기 (저장 로짓 자리는 무작위)
w1 = WORK / "run_1"
os.environ.update(NTL_INPUT=str(INP1), NTL_WORK=str(w1))
G = {"__name__": "__main__"}
txt, err = run_cells("실행 1", G, sorted(CODE), w1)
print("\n== 실행 1 점검 ==")
R1 = json.load(open(w1 / "r7_report.json"))
check("1-1 끝까지 감, 끝 표시 R7 DONE, 실패 표시 없음", err is None and "== R7 DONE ==" in txt and "== B3K FAIL ==" not in txt and "FAILED" not in txt and R1["ok"] is True)
check("1-2 무작위 저장 로짓과는 크게 다르다고 적음 (분기 17개 모두 최대 차이 > 0.1)", sorted(R1["recheck"]) == sorted(WANT_RC)
      and min(v["maxdiff"] for v in R1["recheck"].values()) > 0.1 and R1["h41_gate"]["G3_maxdiff"] > 0.1, f"최소 {min(v['maxdiff'] for v in R1['recheck'].values()):.2f}")
z1, l1 = np.load(w1 / "r7_proxy.npz"), np.load(w1 / "r7_new_logits.npz")
check("1-3 표본 A = H 행 전부, B = D + H", (z1["A_ids"] == Hdf.id.astype(str).values).all() and len(z1["B_ids"]) == len(Ddf) + len(Hdf)
      and (l1["ids"] == Hdf.id.astype(str).values).all() and l1["lora_folds"].shape == (5, len(Hdf), 18) and l1["b8_folds_s1042"].shape == (5, len(Hdf), 18))
saved2 = WORK / "saved2.npz"
make_saved.build(saved2, l1["ids"], z1["A_y"], LABELS, ng=l1["ng"], lora_full=l1["lora_full"], deb=l1["deb"], lora_folds=l1["lora_folds"],
                 b8_folds_s42=l1["b8_folds_s42"], b8_folds_s1042=l1["b8_folds_s1042"], G3=z1["A_G3"], G4=z1["A_G4"])
del G

# ================================================================ 실행 2: 저장 로짓 = 실행 1의 값, 새 행 = N
INP2 = make_input("input2", Ndf, Hdf, saved2)
w2 = WORK / "run_2"
os.environ.update(NTL_INPUT=str(INP2), NTL_WORK=str(w2))
G = {"__name__": "__main__"}
txt, err = run_cells("실행 2", G, sorted(CODE), w2)
print("\n== 실행 2 점검 ==")
R2 = json.load(open(w2 / "r7_report.json"))
B3R = json.load(open(w2 / "b3k_report.json"))
check("2-1 끝까지 감, 끝 표시 R7 DONE, 실패 표시 없음, 알림 0", err is None and "== R7 DONE ==" in txt and "== R7 INCOMPLETE ==" not in txt and "== B3K FAIL ==" not in txt
      and "FAILED" not in txt and R2["ok"] is True and R2["notes"] == [] and B3R["notes"] == [])
rc = R2["recheck"]
check("2-2 (가) 다시 계산: 분기 17개 모두 저장 로짓과 최대 차이 ≤ 1e-3, 1순위 다른 행 0", sorted(rc) == sorted(WANT_RC) and max(v["maxdiff"] for v in rc.values()) <= 1e-3
      and sum(v["top1_diff"] for v in rc.values()) == 0, f"최대 {max(v['maxdiff'] for v in rc.values()):.2e} | 행 {({k: v['rows'] for k, v in R2['recheck_rows'].items()})}")
rr = R2["recheck_rows"]
check("2-3 다시 계산 행은 원래 호출의 배치를 통째로 (4B 32행, 8B 16행, DeBERTa 32행 배치), n-gram은 고르게", rr["q4"]["bs"] == 32 and rr["q8"]["bs"] == 16 and rr["deb"]["bs"] == 32
      and all(len(rr[f]["picked"]) >= 2 and rr[f]["batches"] == -(-len(Hdf) // rr[f]["bs"]) for f in ("q4", "q8", "deb")) and rr["ng"]["rows"] == 100, str(rr))
# 다시 계산은 원래 호출의 배치 하나씩 따로 추론: 저장된 행 목록이 원래 배치(커널 함수로 다시 만든 것)와 통째로 같은지
with contextlib.redirect_stdout(io.StringIO()):
    lens = np.array([len(s) for s in G["tokenize_all"](G["tok8"], Hdf.text.values)[0]])
for fam, bs in (("q4", 32), ("q8", 16)):
    rows = np.load(w2 / "r7_new_logits.npz")[f"rcrows_{fam}"]
    orig = G["make_batches"](lens, bs, False)
    cuts = np.cumsum([0] + rr[fam]["sizes"])
    same = all(set(rows[cuts[j]:cuts[j + 1]].tolist()) == set(orig[p_].tolist()) for j, p_ in enumerate(rr[fam]["picked"]))
    pads = [int(lens[orig[p_]].max()) for p_ in rr[fam]["picked"]]
    check(f"2-4 {fam}: 다시 계산의 추론 호출 하나 = 원래 {len(Hdf)}행 호출의 배치 하나 (행 집합·패딩 길이 같음)", same and pads == rr[fam]["pad_len"] and len(rows) == cuts[-1],
          f"{len(rows)}행, 배치 {rr[fam]['picked']}, 패딩 {pads}")
hg = R2["h41_gate"]
check("2-5 (가) 저장 로짓으로 계산한 H 행의 게이트 뒤 값 = 저장된 G3·G4 (≤ 1e-6)", hg["G3_maxdiff"] <= 1e-6 and hg["G4_maxdiff"] <= 1e-6 and hg["G3_top1_diff"] == 0
      and hg["gate_fn_maxdiff"] < 1e-9, str(hg))
tr = R2["time_rule"]
check("2-6 시간 규칙: 줄이지 않음, 새 행 전부", tr["cut_to_tier1"] is False and tr["rows_used"] == len(Ndf) and tr["rows_all"] == len(Ndf), str(tr))
z2, l2 = np.load(w2 / "r7_proxy.npz"), np.load(w2 / "r7_new_logits.npz")
nH, nN = len(Hdf), len(Ndf)
PRED = ("v15", "v15x", "b3_noX", "b3")
check("2-7 (나) 표본 A = N, B = H + N: id·라벨·부분 표시·네 구성 1순위", (z2["A_ids"] == Ndf.id.astype(str).values).all()
      and (z2["B_ids"] == np.concatenate([Hdf.id.astype(str).values, Ndf.id.astype(str).values])).all()
      and (z2["B_y"] == np.concatenate([Hdf.model.map(L2I).values, Ndf.model.map(L2I).values])).all() and (z2["B_part"] == np.r_[np.zeros(nH), np.ones(nN)]).all()
      and all(z2[f"{s}_pred_{k}"].shape == (n,) for s, n in (("A", nN), ("B", nH + nN)) for k in PRED) and set(R2["sets"]) == {"A", "B"},
      f"A {nN}행, B {nH + nN}행 | BA {({s: {k: round(v, 3) for k, v in R2['sets'][s]['ba'].items()} for s in R2['sets']})}")
check("2-8 표본 B의 H 부분 게이트 뒤 값 = 저장된 G3·G4, 새 행 부분 = 표본 A의 값", np.abs(z2["B_G3"][:nH] - z1["A_G3"]).max() <= 1e-6 and np.abs(z2["B_G4"][:nH] - z1["A_G4"]).max() <= 1e-6
      and np.abs(z2["B_G3"][nH:] - z2["A_G3"]).max() == 0 and np.abs(z2["B_G4"][nH:] - z2["A_G4"]).max() == 0)
check("2-9 새 행 로짓 파일: 분기별 모양, 8B 행 = 전부", l2["ng"].shape == (nN, 18) and l2["lora_folds"].shape == (5, nN, 18) and l2["lora_full"].shape == (nN, 18)
      and l2["deb"].shape == (nN, 18) and l2["b8_folds_s42"].shape == (5, nN, 18) and l2["b8_folds_s1042"].shape == (5, nN, 18) and (l2["b8_rows"] == np.arange(nN)).all()
      and (l2["tier"] == Ndf.tier.values).all() and (l2["ids"] == Ndf.id.astype(str).values).all())
# 표본 A의 게이트 뒤 값을 새 행 로짓에서 직접 다시 계산 (커널 함수로): 8B 두 시드 fold 평균의 평균이 들어갔는지
lps4 = {"ng": G["log_softmax_np"](l2["ng"], G["T_NG"]), "lora": G["log_softmax_np"](l2["lora_folds"].mean(0), G["T_LORA"]),
        "deb": G["log_softmax_np"](l2["deb"], G["T_DEB"]),
        "b8": G["log_softmax_np"]((l2["b8_folds_s42"].mean(0) + l2["b8_folds_s1042"].mean(0)) / 2, G["T_B8"])}
with contextlib.redirect_stdout(io.StringIO()):
    g4 = G["b3_gate_path"](lps4, G["weights"])
    g3 = G["b3_gate_path"]({k: lps4[k] for k in ("ng", "lora", "deb")}, G["CFG"]["blend3"])
check("2-10 표본 A의 G3·G4 = 저장된 새 행 로짓(4B fold 평균, 8B 두 시드 평균)에서 다시 계산한 값, 가중치 ng 0.2 / lora 0.2 / deb 0.2 / b8 0.4",
      np.abs(g3 - z2["A_G3"]).max() < 1e-5 and np.abs(g4 - z2["A_G4"]).max() < 1e-5 and G["weights"] == {"ng": 0.2, "lora": 0.2, "deb": 0.2, "b8": 0.4},
      f"최대 차이 {max(np.abs(g3 - z2['A_G3']).max(), np.abs(g4 - z2['A_G4']).max()):.2e}")
# (다) X 슬롯 뒤 값 = h22lib 식에 저장된 점수를 넣은 값
xT = {k: float(v) for k, v in G["CFG"]["b3_x_T"].items()}
worst, nx_tot = 0.0, {}
for s in ("A", "B"):
    for c, g, gx in (("v15", "G3", "G3x"), ("b3", "G4", "G4x")):
        pairs = list(zip(z2[f"{s}_pair_i_{c}"].tolist(), z2[f"{s}_pair_j_{c}"].tolist(), z2[f"{s}_pair_name_{c}"].tolist()))
        key = {p: float(v) for p, v in zip(pairs, z2[f"{s}_s_by_seed_{c}"].mean(0))}
        cdict = {n_: {} for n_ in H.NAMES}
        for (i, j, n_), v in key.items():
            cdict[n_][(i, j)] = (v - key[(j, i, n_)]) / 2
        st, _ = H.partner_struct(z2[f"{s}_{g}"], z2[f"{s}_clusters"], np.arange(len(z2[f"{s}_y"])))
        ref = H.redistribute_slots(z2[f"{s}_{g}"], H.zvals(st, types.SimpleNamespace(c=cdict)), xT, H.BETA)
        worst = max(worst, float(np.abs(ref - z2[f"{s}_{gx}"]).max()))
        nx_tot[f"{s}_{c}"] = sum(len(st[n_][0]) for n_ in H.NAMES)
check("2-11 (다) 표본 A·B, 구성 v15·b3의 X 슬롯 뒤 값 = h22lib(partner_struct → zvals → redistribute_slots)에 저장된 점수를 넣은 값", worst < 1e-9, f"최대 차이 {worst:.2e} | X 슬롯 수 {nx_tot}")
check("2-12 X 슬롯이 실제로 생김 (표본 B에서 > 0)", nx_tot["B_b3"] > 0 and nx_tot["B_v15"] > 0, str(nx_tot))
# 전체 test 경로 1순위 = 커널의 중심화·Sinkhorn 함수로 다시 계산한 값
fin = lambda lp, cl: G["sinkhorn_balance"](G["center_by_cluster_gamma"](lp, cl, G["GAMMA_FNS"][G["CFG"]["center_gamma"]]), G["CFG"]["sinkhorn_rho"],
                                             G["CFG"]["sinkhorn_iters"], G["CFG"]["sinkhorn_damping"]).argmax(1)
check("2-13 네 구성의 1순위 = 게이트 뒤(또는 X 슬롯 뒤) 값 → G2 중심화 → Sinkhorn(200행 이상)", all(
    (fin(z2[f"B_{g}"], z2["B_clusters"]) == z2[f"B_pred_{k}"]).all() for k, g in (("v15", "G3"), ("v15x", "G3x"), ("b3_noX", "G4"), ("b3", "G4x"))) and nH + nN >= 200)
sub = pd.read_parquet(w2 / "submission.parquet")
test_ids = pd.read_csv(ROOT / "data/name-that-llm/test.csv").id.astype(str).values
check("2-14 (마) submission.parquet (3, 2), 공개 test 경로는 그대로 (X 슬롯 test 실행, OOF 점검 실행)", sub.shape == (3, 2) and (sub.id.astype(str).values == test_ids).all()
      and sub.model.isin(LABELS).all() and "x_test" in B3R and "oof_check" in B3R and B3R["b8_folds_done"] == {"s42": 5, "s1042": 5} and "test_compare" in B3R)
keep2 = {k: z2[k] for k in z2.files}

# ================================================================ 실행 3: 단 규칙 강제 (8B 셀부터 다시)
w3 = WORK / "run_3"
G.update(WORK_DIR=w3)
G["CFG"]["r7_force_tier1"] = True
G["B3"].update(folds=[], skipped=[], notes=[], marks={})
for k in ("build8", "b8_folds_done", "oof_check", "test_compare", "x_test", "xenc"):
    G["B3"].pop(k, None)
G["R7"]["notes"].clear()
G["R7"]["sets"].clear()
txt, err = run_cells("실행 3 (단 1만)", G, [i for i in sorted(CODE) if i >= I8], w3)
print("\n== 실행 3 점검 ==")
R3 = json.load(open(w3 / "r7_report.json"))
z3, l3 = np.load(w3 / "r7_proxy.npz"), np.load(w3 / "r7_new_logits.npz")
t1 = np.where(Ndf.tier.values <= 1)[0]
check("3-1 (라) 단 규칙이 켜지면 8B 대리 행과 표본이 단 1로 줄고 기록됨", err is None and "== R7 DONE ==" in txt and R3["time_rule"]["cut_to_tier1"] is True
      and R3["time_rule"]["rows_used"] == len(t1) and (l3["b8_rows"] == t1).all() and l3["b8_folds_s42"].shape == (5, len(t1), 18) and l3["ng"].shape == (nN, 18)
      and (z3["A_ids"] == Ndf.id.astype(str).values[t1]).all() and len(z3["B_ids"]) == nH + len(t1) and R3["sets"]["A"]["rows"] == len(t1), str(R3["time_rule"]))
check("3-2 단 1 행의 게이트 뒤 값은 실행 2의 같은 행 값과 같음", np.abs(z3["A_G4"] - keep2["A_G4"][t1]).max() < 1e-5 and np.abs(z3["A_G3"] - keep2["A_G3"][t1]).max() < 1e-5)
del G

# ================================================================ (바) r7_eval.py
print("\n== 평가 스크립트 (smoke 출력) ==")
Hdf[["id", "text", "model", "prompt_key", "source"]].to_parquet(WORK / "h_smoke.parquet", index=False)
Ndf.to_parquet(WORK / "n_smoke.parquet", index=False)
for tag, w in (("2", w2), ("3", w3)):
    r = subprocess.run([sys.executable, "-I", str(HERE / "r7_eval.py"), "--kernel-out", str(w), "--new", str(WORK / "n_smoke.parquet"), "--h41", str(WORK / "h_smoke.parquet"),
                        "--saved", str(saved2), "--out", str(WORK / f"eval_{tag}"), "--smoke"], capture_output=True, text=True)
    print(r.stdout[-3500:] if tag == "2" else r.stdout[-600:])
    if r.returncode:
        print(r.stderr[-3000:])
    ev = json.load(open(WORK / f"eval_{tag}/r7_eval.json")) if (WORK / f"eval_{tag}/r7_eval.json").exists() else {}
    check(f"E{tag} r7_eval.py가 실행 {tag}의 출력으로 끝까지 돌고, 다시 계산 '통과', 판정 입력 줄을 냄", r.returncode == 0 and "### R7 eval 끝" in r.stdout
          and ev.get("recheck", {}).get("verdict") == "통과" and ev.get("verdict_input", {}).get("reading") in ("8B 더하기 test 전이 없음", "LB 1회가 못 본 것", "못 가림")
          and set(ev.get("cmp", {})) == {"A", "B"}, str(ev.get("verdict_input", {}).get("reading")))
# 저장 로짓이 다르면 '배선 의심'으로 읽는지: 실행 1의 보고서(무작위 저장 로짓)를 넣어 봄
wx = WORK / "eval_bad_in"
wx.mkdir()
for f in ("r7_proxy.npz", "r7_new_logits.npz"):
    os.symlink(w2 / f, wx / f)
bad = dict(R2, recheck=R1["recheck"], h41_gate=R1["h41_gate"])
json.dump(bad, open(wx / "r7_report.json", "w"))
r = subprocess.run([sys.executable, "-I", str(HERE / "r7_eval.py"), "--kernel-out", str(wx), "--new", str(WORK / "n_smoke.parquet"), "--h41", str(WORK / "h_smoke.parquet"),
                    "--saved", str(saved2), "--out", str(WORK / "eval_bad"), "--smoke"], capture_output=True, text=True)
ev = json.load(open(WORK / "eval_bad/r7_eval.json")) if r.returncode == 0 else {}
check("E-bad 다시 계산 값이 크게 다르면 '저장 로짓과 다름(배선 의심)', (나)를 쓰지 않고 해석 보류", r.returncode == 0 and ev["recheck"]["verdict"] == "저장 로짓과 다름(배선 의심)"
      and ev["recheck"]["use_b"] is False and ev["verdict_input"]["reading"] == "(나) 없음, 해석 보류", r.stderr[-500:] if r.returncode else "")

print(f"\n최대 메모리(RSS) {rss_gb():.2f}GB")
print(f"== SMOKE {'끝' if ok else '실패'} == {(time.time() - T0) / 60:.1f}분", flush=True)
sys.exit(0 if ok else 1)
