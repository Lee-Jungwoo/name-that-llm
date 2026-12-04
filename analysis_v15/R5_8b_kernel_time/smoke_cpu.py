"""재는 일 v15-R5 CPU 점검: R5 커널 노트북 전체를 작은 가짜 Qwen3와 가짜 fold 어댑터로 돌려 봅니다(test 3행, 대리 40행).

- 모델: out/v12/H4/cpu_check/tiny_qwen3(무작위 작은 Qwen3, 18층, hidden 32, 진짜 토크나이저)을 작업 폴더로 복사(원본 그대로).
  8B config assert는 환경 변수 NTL_R5_CPU_CHECK=1로 이 점검에서만 끕니다.
- 입력 폴더(가짜 /kaggle/input): 대회 데이터(진짜 train 2,699행, test 3행), 대리 행 40개(진짜 대리 2,700행의 앞 38개 + 가장 긴 2개),
  가짜 fold 어댑터 5개(작은 모델용, 서로 다른 무작위 값, v12-H6 어댑터와 같은 키·cfg). 풀과 DeBERTa는 넣지 않습니다(그 셀은 v15 커널과 같은 코드).
실행:
  A. 전체 셀을 순서대로: 경로 찾기, fold 5개 시간 기록, 가장 긴 배치 탐침, 부 측정 코드(양자화 끔), 출력 형식, 끝 표시.
  B. 셀 19부터 다시: fold 2개 뒤 멈춤 시각을 0으로 → 남은 fold 건너뜀, OOF는 저장 조각으로 채움, 부 측정은 시간 부족.
  C. 셀 19만: fold 어댑터를 못 찾으면 학습하지 않고 "== R5 FAIL =="로 멈추는지.
사용: <torch가 있는 python> -I smoke_cpu.py <R5 커널 nb> <작업 폴더(새 폴더)>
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
INP = WORK / "input"
ADIR = INP / "notebooks/blkbeansoymilk/ntl-v12h6-8b-stage2"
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
assert CODE[8].startswith("import gc, glob, json") and CODE[18].startswith("import torch") and CODE[19].startswith("holdout_idx")
print(f"노트북 {NB.name}: 셀 {len(nb['cells'])}개, 코드 셀 {sorted(CODE)} | md5 {hashlib.md5(NB.read_bytes()).hexdigest()}")

# ---------------------------------------------------------------- 입력 폴더
(INP / "competitions/name-that-llm").mkdir(parents=True)
for f in ["train.csv", "test.csv", "sample_submission.parquet"]:
    os.symlink(ROOT / "data/name-that-llm" / f, INP / "competitions/name-that-llm" / f)
px_all = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
longest = px_all.text.str.len().sort_values().index[-2:]
px = pd.concat([px_all.iloc[:38], px_all.loc[longest]]).drop_duplicates("id").reset_index(drop=True)
(INP / "datasets/blkbeansoymilk/ntl-h41-proxy").mkdir(parents=True)
px.to_parquet(INP / "datasets/blkbeansoymilk/ntl-h41-proxy/h41_proxy.parquet", index=False)
print(f"대리 행 {len(px)}개 (가장 긴 지문 {px.text.str.len().max()}자)")

SMOKE_CFG = dict(force_lora=True, r5_nf4_quant=False, r5_longest_bs=[2, 4])
os.environ.update(NTL_CFG=json.dumps(SMOKE_CFG), NTL_INPUT=str(INP), NTL_BASE_MODEL=str(MODEL), NTL_R5_CPU_CHECK="1",
                  NTL_WORK=str(WORK / "prep"))
(WORK / "prep").mkdir()

# 가짜 fold 어댑터: 셀 8(설정)과 셀 18(모델 정의)만 실행해 작은 모델을 만들고, 학습 파라미터를 fold마다 다른 무작위 값으로 채워 저장
P = {"__name__": "__prep__"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(CODE[8], "<prep cell 8>", "exec"), P)
    exec(compile(CODE[18], "<prep cell 18>", "exec"), P)
    torch = P["torch"]
    pm, ptok = P["build_classifier"](str(MODEL), torch.device("cpu"))
ADIR.mkdir(parents=True)
for k in range(5):
    g = torch.Generator().manual_seed(1000 + k)
    with torch.no_grad():
        for p in pm.parameters():
            if p.requires_grad:
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    torch.save({"state": P["trainable_state"](pm), "cfg": dict(echo_input=True, lora_pool_mode="sample", keep_layers=18),
                "labels": P["LABELS"]}, ADIR / P["FOLD_FILES"][k])
ADAPTER_MD5 = [hashlib.md5((ADIR / f).read_bytes()).hexdigest() for f in P["FOLD_FILES"]]
print(f"가짜 fold 어댑터 5개: {ADIR} | 키 {len(P['trainable_state'](pm))}개 | md5 서로 다름 {len(set(ADAPTER_MD5)) == 5}")
del P, pm


def run_cells(label, G, idxs, work):
    """코드 셀 idxs를 차례로 exec. 출력 글을 돌려줍니다. 예외는 그대로 올립니다."""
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


# ================================================================ A. 전체
wa = WORK / "run_A"
os.environ["NTL_WORK"] = str(wa)
G = {"__name__": "__main__"}
txt, err = run_cells("A 전체", G, sorted(CODE), wa)
print("\n== A 점검 ==")
check("A1 모든 셀이 순서대로 끝남, 끝 표시", err is None and "== R5 DONE ==" in txt and "== R5 FAIL ==" not in txt and "FAILED" not in txt)
R = json.load(open(wa / "r5_timing.json"))
check("A2 fold 어댑터를 입력 폴더(커널 출력 자리)에서 찾음", [f["file"] for f in R["folds"]] == [str(ADIR / f"ntl_lora_v12h6_8b_fold{k}.pt") for k in range(5)]
      and [f["md5"] for f in R["folds"]] == ADAPTER_MD5)
m = R["marks"]
check("A3 구간 표시 6개가 순서대로", list(m) == ["ngram", "lora_ready", "lora_folds", "lora", "deberta", "end"]
      and all(a <= b for a, b in zip(list(m.values()), list(m.values())[1:])), str(m))
fd = R["folds"]
check("A4 fold 5개 시간 기록, 건너뜀 없음", len(fd) == 5 and R["skipped"] == [] and all(
    f["load_s"] > 0 and f["oof_s"] > 0 and f["test_s"] > 0 and f["proxy_s"] > 0 and f["fold_s"] >= f["oof_s"] + f["test_s"] + f["proxy_s"]
    for f in fd), str([(f["oof_rows"], round(f["oof_s"], 1), f["proxy_rows"], f["proxy_s"]) for f in fd]))
check("A5 fold별 행 수(합 2,699, 539 하나와 540 넷), test 3행, 대리 40행",
      sorted(f["oof_rows"] for f in fd) == [539, 540, 540, 540, 540] and all(f["test_rows"] == 3 and f["proxy_rows"] == len(px) for f in fd),
      f"{[f['oof_rows'] for f in fd]} (Kaggle 분할은 [540, 540, 540, 539, 540]. 로컬 scikit-learn은 분할이 달라 순서가 다를 수 있음. "
      f"커널에서는 저장 조각의 ids와 fold 행이 같은지 assert로 확인)")
check("A6 모델 올리기 기록", R["build"]["total_s"] > 0 and R["build"]["keep"] == 18 and R["build"]["n_lora"] == 72, str(R["build"]))
tokens = R["tokens"]
check("A7 입력 길이: train 2,699행, 대리 행 최대 769토큰(사본당 384 + 구분 1)", tokens["train"]["rows"] == 2699 and tokens["proxy"]["rows"] == len(px)
      and tokens["proxy"]["max"] == 769 and tokens["proxy"]["copy_at_max_len"] >= 1, str(tokens))
check("A8 가장 긴 배치 탐침 2개, 769토큰", [r["bs"] for r in R["longest"]] == [2, 4] and all(r["tokens"] == 769 and not r["oom"]
      and r["s_per_batch"] > 0 and r["finite"] for r in R["longest"]), str(R["longest"]))
check("A9 추론 배치 16", R["env"]["pred_bs"] == 16 and R["env"]["test_rows"] == 3 and R["env"]["proxy_rows"] == len(px))
zt = np.load(wa / "r5_test_logits.npz")
test_ids = pd.read_csv(ROOT / "data/name-that-llm/test.csv").id.astype(str).values
check("A10 r5_test_logits.npz: lora_folds (5, 3, 18), fold 평균, ids, labels", zt["lora_folds"].shape == (5, 3, 18)
      and np.abs(zt["lora_test"] - zt["lora_folds"].mean(0)).max() < 1e-6 and (zt["ids"] == test_ids).all()
      and list(zt["labels"]) == G["LABELS"] and list(zt["fold_ids"]) == [0, 1, 2, 3, 4] and np.isfinite(zt["lora_folds"]).all())
zp = np.load(wa / "r5_proxy_logits.npz")
check("A11 r5_proxy_logits.npz: ng (40, 18), lora_folds (5, 40, 18), ids, y, labels (DeBERTa는 점검 입력에 없음)",
      zp["ng"].shape == (len(px), 18) and zp["lora_folds"].shape == (5, len(px), 18) and (zp["ids"] == px.id.astype(str).values).all()
      and (zp["y"] == px.model.map(G["L2I"]).values).all() and "lora_full" not in zp.files, str(zp.files))
zo = np.load(wa / "ntl_lora_v15r5_8b_oof.npz")
ref4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
pos = {i: j for j, i in enumerate(v10["ids"])}
vi = np.array([pos[i] for i in zo["ids"]])
check("A12 OOF 파일: (2699, 18), ids·y가 기준 OOF와 같음", zo["oof"].shape == (2699, 18) and len(set(vi)) == 2699
      and (zo["y"] == v10["y"][vi]).all() and (zo["test"] == zt["lora_test"]).all(),
      f"| fold 열이 v4 OOF와 같음 {bool((zo['fold'] == ref4['fold'][vi]).all())} (로컬 scikit-learn 분할이 다르면 False일 수 있음)")
sub = pd.read_parquet(wa / "submission.parquet")
check("A13 submission.parquet (3, 2) id·model", sub.shape == (3, 2) and list(sub.columns) == ["id", "model"]
      and (sub.id.astype(str).values == test_ids).all() and sub.model.isin(G["LABELS"]).all(), str(sub.model.tolist()))
# 어댑터 연결: 점검 쪽에서 모델을 따로 만들어 fold 0, 3 어댑터로 다시 계산
with contextlib.redirect_stdout(io.StringIO()):
    cm, ctok = G["build_classifier"](str(MODEL), G["torch"].device("cpu"))
cpu = G["torch"].device("cpu")
wired, differ = [], []
for k in (0, 3):
    b = G["cv_folds"][k][1]
    with contextlib.redirect_stdout(io.StringIO()):
        G["load_lora"](cm, ADIR / f"ntl_lora_v12h6_8b_fold{k}.pt")
        lo = G["predict_logits"](cm, ctok, cpu, G["train"].text.values[b][:8])
        lp_ = G["predict_logits"](cm, ctok, cpu, px.text.values[:6])
    wired += [float(np.abs(lo - zo["oof"][b][:8]).max()), float(np.abs(lp_ - zp["lora_folds"][k][:6]).max())]
    differ.append(float(np.abs(lp_ - zp["lora_folds"][(k + 1) % 5][:6]).max()))
check("A14 fold k의 OOF·대리 로짓이 fold k 어댑터에서 나옴", max(wired) < 1e-3 and min(differ) > 1e-2, f"같은 어댑터 최대 차이 {max(wired):.2e}, 다른 어댑터와 차이 {min(differ):.2e}")
del cm
nf4 = R["nf4"]
check("A15 부 측정 코드 경로(양자화 끔): 같은 행 40개, fp16 기준과 로짓 같음", nf4["done"] and nf4["quant"] is False and nf4["rows"] == len(px)
      and R["sub"]["rows"] == len(px) and nf4["top1_agree_fp16"] == 1.0 and nf4["max_abs_diff_fp16"] < 1e-3 and len(nf4["longest"]) == 1,
      f"| 읽기 {nf4.get('load_s')}, 최대 차이 {nf4.get('max_abs_diff_fp16')}")
S = R["summary"]
other = S["other_fixed_s"] + 4000 * S["per_row_other_s"]
t5 = (other + S["build_s"] + S["t_oof_all_s"] + 5 * (S["t_load_s"] + 4000 * S["s_row"])) / 3600
row = {(r["n"], r["k"]): r for r in S["table"]}
check("A16 재실행 예상 표: N 4000·6000 x k 5·3·2·1, 식 그대로, k에 따라 줄어듦", sorted(row) == sorted((n, k) for n in (4000, 6000) for k in (5, 3, 2, 1))
      and abs(row[(4000, 5)]["t_h"] - t5) < 1e-9 and row[(4000, 5)]["t_h"] > row[(4000, 3)]["t_h"] > row[(4000, 1)]["t_h"]
      and row[(6000, 5)]["t_h"] > row[(4000, 5)]["t_h"] and row[(4000, 5)]["t_oof_file_h"] < row[(4000, 5)]["t_h"]
      and row[(4000, 5)]["t_nf4_h"] is not None and S["s_row"] == max(S["s_row_oof"], S["s_row_proxy"]),
      f"| T(5, 4000) {row[(4000, 5)]['t_h']:.4f}시간, 행당 {S['s_row']:.5f}초")
check("A17 시간 합: 전체 = n-gram + LoRA 자리 + DeBERTa + 그 뒤", abs(S["total_s"] - (S["ngram_s"] + S["lora_s"] + S["deberta_s"] + S["after_s"])) < 0.5
      and S["folds_done"] == 5 and S["folds_skipped"] == 0 and S["max_k_fp16"] == 5)
check("A18 출력 줄", all(s in txt for s in ["[R5] M1 모델 올리기", "[R5] M2c 가장 긴 배치", "[R5] fold 4:", "[R5] M3b 커널 전체", "[R5] M4 재실행 예상",
                                          "[R5] 해석 입력:", "테스트 로짓: fold 모델 5개 평균", "저장 조각 없음"]))
oofA, testA = zo["oof"].copy(), zt["lora_folds"].copy()

# ================================================================ B. 멈춤 규칙
for k, (_, b) in enumerate(G["cv_folds"]):  # A의 결과를 v12-H6 커널의 저장 조각 자리에 둠
    np.savez(ADIR / f"ntl_lora_v12h6_8b_oof_fold{k}.npz", oof=oofA[b], idx=b, fold=k, y=G["y"][b], ids=G["train"].id.astype(str).values[b].astype("U"),
             test=testA[k], test_ids=test_ids.astype("U"))
wb = WORK / "run_B"
real_load, calls = G["load_lora"], []


def load_then_stop(model, path):
    real_load(model, path)
    calls.append(Path(path).name)
    if len(calls) == 2:
        G["CFG"]["r5_stop_h"] = 0.0  # fold 2개를 읽은 뒤 멈춤 시각을 지나게 함


G.update(WORK_DIR=wb, load_lora=load_then_stop)
G["R5"].update(folds=[], skipped=[], proxy_s={k: v for k, v in G["R5"]["proxy_s"].items() if k == "ng"},
               marks={"ngram": G["R5"]["marks"]["ngram"]})
G["H41_PX"].pop("lora_folds", None)
txt, err = run_cells("B 멈춤", G, [i for i in sorted(CODE) if i >= 19], wb)
G.update(load_lora=real_load)
print("\n== B 점검 ==")
RB = json.load(open(wb / "r5_timing.json"))
check("B1 끝까지 감", err is None and "== R5 DONE ==" in txt and "== R5 FAIL ==" not in txt)
check("B2 fold 0, 1만 돌고 2, 3, 4는 건너뜀(조각으로 채움)", [f["fold"] for f in RB["folds"]] == [0, 1]
      and [s["fold"] for s in RB["skipped"]] == [2, 3, 4] and all(s["oof_filled"] for s in RB["skipped"]) and txt.count("[R5] SKIP fold") == 3)
zob, ztb = np.load(wb / "ntl_lora_v15r5_8b_oof.npz"), np.load(wb / "r5_test_logits.npz")
check("B3 OOF: 건너뛴 fold는 저장 조각 값, 돈 fold는 다시 계산한 값", np.abs(zob["oof"] - oofA).max() < 1e-4, f"최대 차이 {np.abs(zob['oof'] - oofA).max():.2e}")
check("B4 test 로짓은 끝낸 fold 2개 평균", ztb["lora_folds"].shape == (2, 3, 18) and list(ztb["fold_ids"]) == [0, 1]
      and np.abs(ztb["lora_test"] - testA[:2].mean(0)).max() < 1e-4)
check("B5 저장 조각 비교 줄", all(f["piece_top1"] == 1.0 and f["piece_maxdiff"] < 1e-3 and f["test_top1_same"] is True
                                and abs(f["piece_ba"] - f["oof_ba"]) < 1e-9 for f in RB["folds"]), str([(f["piece_top1"], f["piece_maxdiff"]) for f in RB["folds"]]))
SB = RB["summary"]
check("B6 요약: 끝낸 2 / 건너뜀 3, OOF 시간은 5 / 2배", SB["folds_done"] == 2 and SB["folds_skipped"] == 3
      and abs(SB["t_oof_all_s"] - sum(f["oof_s"] for f in RB["folds"]) * 5 / 2) < 1e-6)
check("B7 부 측정은 시간 부족으로 안 함", RB["nf4"]["done"] is False and RB["nf4"]["reason"].startswith("시간 부족") and SB["max_k_nf4"] is None
      and all(r["t_nf4_h"] is None for r in SB["table"]))
check("B8 대리 로짓 fold 2개", np.load(wb / "r5_proxy_logits.npz")["lora_folds"].shape == (2, len(px), 18))
check("B9 submission (3, 2)", pd.read_parquet(wb / "submission.parquet").shape == (3, 2))

# ================================================================ C. 어댑터 없음
wc = WORK / "run_C"
real_find = G["find_optional"]
G.update(WORK_DIR=wc, find_optional=lambda n: None if n.startswith("ntl_lora_v12h6_8b_fold") else real_find(n))
G["CFG"]["r5_stop_h"] = 2.5
G["R5"].update(folds=[], skipped=[])
txt, err = run_cells("C 어댑터 없음", G, [19], wc)
print("\n== C 점검 ==")
check("C1 어댑터가 없으면 학습하지 않고 실패 표시", isinstance(err, AssertionError) and "== R5 FAIL == AssertionError: fold 어댑터가 입력에 없습니다" in txt
      and "stage1" not in txt and "stage2" not in txt and not list(wc.glob("*.pt")))

print(f"\n최대 메모리(RSS) {rss_gb():.2f}GB")
print(f"== SMOKE {'끝' if ok else '실패'} == {(time.time() - T0) / 60:.1f}분", flush=True)
sys.exit(0 if ok else 1)
