"""v15-H3n CPU 점검 (analysis_v15/H3k_kernel/smoke_cpu.py 사본 + G: 대리 표본 고르기, design.md 6장 N3 ~ N5). 아래는 H3k 설명 그대로.

v15-H3k CPU 점검 (design.md 7장 L5 ~ L8): H3k 커널 노트북 전체를 작은 가짜 모델로 돌려 봅니다.

- 모델: 작은 무작위 Qwen3(out/v12/H4/cpu_check/tiny_qwen3, 18층, hidden 32, 실제 Qwen3 토크나이저)를 8B 자리에(8B 구조 assert는 NTL_H3K_CPU_CHECK=1로
  이 점검에서만 끔), 작은 무작위 DeBERTa(out/v11/H4/smoke/tiny_base)를 DeBERTa 분기에 씁니다. CPU라 추론 방식은 cpu(fp32)입니다.
- 가짜 입력 폴더: 대회 데이터(진짜 train, test 3행), 대리 행(진짜 대리 행 가운데 H41 약 70행 + R7 새 행 약 50행)과 그 행의 진짜 저장 로짓,
  가짜 H3m fold 어댑터(seed 42 다섯 개, seed 1042 다섯 개), 그 어댑터로 점검 쪽에서 따로 계산한 가짜 fold 조각(seed 42),
  진짜 PC H3m OOF, 진짜 DeBERTa OOF, 가짜 DeBERTa 가중치.
실행:
  W. 진짜 H3m 어댑터 파일의 키·cfg·라벨·seed·fold가 커널의 확인을 통과할 값인지 (파일만 읽음)
  A. (L5) 전체 셀, 커밋 실행과 같은 길(test 3행): 셀 순서, 경로, 출력 형식, fold 5개 연결, 검증 행 다시 계산, 대리 경로, OOF 점검, 끝 표시
  B. (L6) 멈춤 규칙: B1 = fold 모델 2개 뒤 8.0시간 멈춤, B2 = 커밋 멈춤(대리·다시 계산만 끔)
  C. (L7) 실패: 어댑터 라벨 순서가 다름 / 어댑터가 없음 / PC OOF가 없음 → "== H3K FAIL =="로 멈추고 제출 파일 없음
  E. 10 fold 판(두 시드): fold 모델 순서, 시드별 fold 평균의 평균
  D. (L8) 채점 재실행과 같은 길: test 240행 + KAGGLE_IS_COMPETITION_RERUN, 대리·다시 계산 없음, Sinkhorn 켜짐
사용: <torch가 있는 python> -I smoke_cpu.py <H3k 커널 nb> <작업 폴더(새 폴더)>
"""
import ast, contextlib, hashlib, io, json, os, shutil, sys, time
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
DS = INP / "datasets/blkbeansoymilk"
WDS = DS / "ntl-v15-h3k-weights"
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
IRUN = next(i for i, s in CODE.items() if s.startswith("# v15-H3k: lora 자리"))
ISUM = next(i for i, s in CODE.items() if s.startswith("# v15-H3k: 요약"))
IDEB = next(i for i, s in CODE.items() if s.startswith("# v11-H4 제출: DeBERTa 가중치만 H4로"))
ISUB = next(i for i, s in CODE.items() if s.startswith("submission = pd.DataFrame("))
ICEN = next(i for i, s in CODE.items() if s.startswith("def topic_clusters"))
assert CODE[8].startswith("import gc, glob, json") and CODE[18].startswith("# v15-H3k: H3m(") and IRUN == 19 and 19 < IDEB < ICEN < ISUB < ISUM, (IRUN, IDEB, ISUB, ISUM)
print(f"노트북 {NB.name}: 셀 {len(nb['cells'])}개, 코드 셀 {sorted(CODE)} | md5 {hashlib.md5(NB.read_bytes()).hexdigest()}")
defs_only = lambda src: "\n\n".join(ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef))

import torch  # noqa: E402

cpu = torch.device("cpu")
CONF = json.loads((Path(__file__).resolve().parent / "h3k_config.json").read_text(encoding="utf-8"))

# ================================================================ 입력 폴더
(INP / "competitions/name-that-llm").mkdir(parents=True)
for f in ["train.csv", "test.csv", "sample_submission.parquet"]:
    os.symlink(ROOT / "data/name-that-llm" / f, INP / "competitions/name-that-llm" / f)
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
train["text"] = train["text"].astype(str)
test_ids = pd.read_csv(ROOT / "data/name-that-llm/test.csv").id.astype(str).values
h41_all = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
new_all = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_proxy.parquet")
size = h41_all.groupby("prompt_key").size().sort_values(ascending=False, kind="stable")
keys_px, keys_d, n = [], [], 0
for kk, v in size.items():   # 지문이 많은 프롬프트부터: 앞의 약 240행은 D의 가짜 test, 그다음 약 70행은 대리 행
    if n < 240:
        keys_d.append(kk)
    elif n < 310:
        keys_px.append(kk)
    else:
        break
    n += v
px_h = h41_all[h41_all.prompt_key.isin(keys_px)].reset_index(drop=True)
dtest = h41_all[h41_all.prompt_key.isin(keys_d)].reset_index(drop=True)
px_n = pd.concat([new_all[new_all.tier == 1].iloc[:30], new_all[new_all.tier == 2].iloc[:20]], ignore_index=True)
(DS / "ntl-h41-proxy").mkdir(parents=True)
px_h.to_parquet(DS / "ntl-h41-proxy/h41_proxy.parquet", index=False)
(DS / "ntl-v15-r7-proxy-data").mkdir(parents=True)
px_n.to_parquet(DS / "ntl-v15-r7-proxy-data/r7_proxy.parquet", index=False)
sv = np.load(ROOT / "out/v15/H3n/proxy_ds/h3k_proxy_saved.npz")
pos = {i: j for j, i in enumerate(sv["ids"])}
px_ids = np.r_[px_h.id.astype(str).values, px_n.id.astype(str).values]
rows_sv = np.array([pos[i] for i in px_ids])
print(f"대리 행 {len(px_ids)}개 (H41 {len(px_h)} + 새 행 {len(px_n)}: 단 1 {int((px_n.tier == 1).sum())}, 단 2 {int((px_n.tier == 2).sum())}) | D의 가짜 test {len(dtest)}행")

ONE = dict(h3k_seeds=[[42, "ntl_lora_v15h3_fold{k}_s42.pt"]], h3k_oof_file="ntl_lora_v15h3m_s42_oof.npz")  # A ~ D는 한 시드 판, E는 설정 그대로(두 시드)
os.environ.update(NTL_CFG=json.dumps(dict(force_lora=True, **ONE)), NTL_INPUT=str(INP), NTL_BASE_MODEL=str(MODEL), NTL_DEB_MODEL=str(DEB),
                  NTL_H3K_CPU_CHECK="1", NTL_WORK=str(WORK / "prep"), CUDA_VISIBLE_DEVICES="")
(WORK / "prep").mkdir()

# 준비용 이름 공간: 설정(8), 판독기 정의(18), DeBERTa 정의(IDEB), 중심화 셀의 함수 정의만
P = {"__name__": "__prep__"}
with contextlib.redirect_stdout(io.StringIO()):
    for i in (8, 18, IDEB):
        exec(compile(CODE[i], f"<prep cell {i}>", "exec"), P)
    exec(compile(defs_only(CODE[ICEN]), "<prep center defs>", "exec"), P)
    pm, ptok, pinfo = P["h3k_build"](str(MODEL), cpu, "cpu")
CFGP, LABELS = P["CFG"], P["LABELS"]
L2I = {l: i for i, l in enumerate(LABELS)}
y = train.model.map(L2I).values

# 대리 저장 로짓(진짜 값의 부분) + 이 작은 표본의 묶음(커널과 같은 topic_clusters). pred_v15는 작은 표본에서는 뜻이 없어 −1
texts_px = pd.concat([px_h, px_n], ignore_index=True).text.fillna("").astype(str).tolist()
sub_sv = {k: (sv[k][:, rows_sv] if k == "lora4_folds" else sv[k][rows_sv]) for k in ("ids", "y", "part", "tier", "ng", "deb", "lora4_folds", "G3")}
(DS / "ntl-v15-h3k-proxy").mkdir(parents=True)
np.savez(DS / "ntl-v15-h3k-proxy/h3k_proxy_saved.npz", labels=sv["labels"], lora4_oof=sv["lora4_oof"], oof_ids=sv["oof_ids"],
         clusters_B=P["topic_clusters"](texts_px, CFGP["cluster_distance"]), pred_v15_B=np.full(len(px_ids), -1), **sub_sv)

# ================================================================ W. 진짜 H3m 어댑터 파일 (모델은 만들지 않음)
print("\n== W 점검 (진짜 H3m 가중치 파일) ==")
REAL = [ROOT / f"out/v15/H3/run_main/ntl_lora_v15h3_fold{k}_s42.pt" for k in range(5)] + [ROOT / f"out/v15/H3/s1042/ntl_lora_v15h3_fold{k}_s1042.pt" for k in range(5)]
CFG_KEYS = ("struct", "echo_input", "echo_sep", "keep_layers", "depths", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id", "lora_pool_mode")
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
check("W1 진짜 H3m 어댑터 10개(두 시드): 키 집합이 서로 같고 학습 파라미터 8,241,170개 (커널 assert 값)", len(set(rk)) == 1 and set(rn) == {CFGP["h3k_trainable"]} == {8241170},
      f"키 {len(rk[0])}개")
check("W2 진짜 어댑터의 키 이름 = 커널 판독기의 학습 파라미터 이름 (작은 18층 모델로 확인)", rk[0] == tiny_keys, f"{len(tiny_keys)}개, LoRA 층 {pinfo['n_lora']}")
check("W3 커널이 보는 cfg 값·라벨 순서·seed·fold = 진짜 어댑터 10개", all(c == {k: CFGP[k] for k in CFG_KEYS} for c in rc) and all(l == LABELS for l in rl)
      and rs == [(42, k) for k in range(5)] + [(1042, k) for k in range(5)], str(rc[0]))
KDS = (ROOT / "out/v15/H3k/kds_files.txt").read_text()
check("W4 설정(h3k_config.json)의 파일 이름 = 진짜 파일 이름 = 올린 데이터셋의 파일 이름", [pat.format(k=k) for _, pat in CONF["seeds"] for k in range(5)] == [p.name for p in REAL]
      and all(p.name in KDS for p in REAL) and CONF["oof_file"] in KDS and all(f"ntl_lora_v15h3_oof_fold{k}_s{s}.npz" in KDS for s, _ in CONF["seeds"] for k in range(5))
      and f"h3k_seeds={CONF['seeds']!r}" in CODE[8] and f"h3k_oof_file={CONF['oof_file']!r}" in CODE[8], f"{CONF['oof_file']}")
pc = np.load(ROOT / "out/v15/H3/oof.npz")
fold_pc = pc["fold"].astype(int)

# ================================================================ 가짜 가중치
WDS.mkdir(parents=True)
os.symlink(ROOT / "out/v15/H3/oof.npz", WDS / "ntl_lora_v15h3m_s42_oof.npz")
os.symlink(ROOT / "out/v15/H3/s1042/oof_mean2.npz", WDS / "ntl_lora_v15h3m_mean2_oof.npz")  # 진짜 두 시드 평균 OOF
AD = {}
ad_cfg = dict({k: CFGP[k] for k in CFG_KEYS}, lora_stage2_seed=42)
t = time.time()
for seed in (42, 1042):
    for k in range(5):
        g = torch.Generator().manual_seed(seed * 10 + k)
        state = {n_: torch.randn(p.shape, generator=g) * 0.05 for n_, p in pm.named_parameters() if p.requires_grad}
        AD[(seed, k)] = WDS / f"ntl_lora_v15h3_fold{k}_s{seed}.pt"
        torch.save({"state": state, "cfg": ad_cfg, "labels": LABELS, "seed": seed, "fold": k}, AD[(seed, k)])
        if True:  # 가짜 fold 조각(두 시드 모두): 점검 쪽에서 따로 계산한 검증 행·test 로짓
            rows = np.where(fold_pc == k)[0]
            with contextlib.redirect_stdout(io.StringIO()):
                P["h3k_load_adapter"](pm, AD[(seed, k)], seed=seed, fold=k)
                o = P["predict_logits"](pm, ptok, cpu, train.text.values[rows], tag="prep")
                tt = P["predict_logits"](pm, ptok, cpu, pd.read_csv(ROOT / "data/name-that-llm/test.csv").text.fillna("").astype(str).values, tag="prep")
            np.savez(WDS / f"ntl_lora_v15h3_oof_fold{k}_s{seed}.npz", oof=o, idx=rows, fold=k, y=y[rows], ids=train.id.astype(str).values[rows].astype("U"),
                     seed=seed, test=tt, test_ids=test_ids.astype("U"))
print(f"가짜 H3m 어댑터 10개, fold 조각 10개 ({time.time() - t:.0f}초)")
del pm
D4 = DS / "ntl-deberta-v11h4"
D4.mkdir(parents=True)
torch.manual_seed(0)
with contextlib.redirect_stdout(io.StringIO()):
    dm, dtok = P["build_deberta"](str(DEB), cpu)
with torch.no_grad():
    dm.head.weight.normal_(0, 0.5)
torch.save({"state": P["deb_state"](dm), "cfg": {k: v for k, v in CFGP.items() if k.startswith("deb_")}, "labels": LABELS}, D4 / P["DEB_FULL_FILE"])
os.symlink(ROOT / "out/v11/H4/kaggle_ds/ntl_deb_v11h4_oof.npz", D4 / P["DEB_OOF_FILE"])  # 진짜 DeBERTa OOF (커널 안 OOF 점검이 서버 기대값과 맞는지 보려고)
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


# ================================================================ A. 전체 (L5)
wa = WORK / "run_A"
os.environ["NTL_WORK"] = str(wa)
G = {"__name__": "__main__"}
txt, err = run_cells("A 전체", G, sorted(CODE), wa)
(WORK / "smoke_A_log.txt").write_text(txt, encoding="utf-8")
print("\n== A 점검 (L5) ==")
check("A1 모든 셀이 순서대로 끝남, 끝 표시, 실패 표시 없음", err is None and "== H3K DONE ==" in txt and "== H3K FAIL ==" not in txt and "FAILED" not in txt)
R = json.load(open(wa / "h3k_report.json"))
m = R["marks"]
check("A2 구간 표시가 순서대로", list(m) == ["ngram", "lora_ready", "lora", "deberta", "submission", "end"]
      and all(a <= b for a, b in zip(list(m.values()), list(m.values())[1:])), str(m))
fd = R["folds"]
check("A3 fold 어댑터 5개를 fold 0 ~ 4 순서로 입력 폴더에서 찾음", [f["file"] for f in fd] == [str(AD[(42, k)]) for k in range(5)]
      and [f["md5"] for f in fd] == [hashlib.md5(AD[(42, k)].read_bytes()).hexdigest() for k in range(5)] and R["skipped"] == []
      and R["folds_done"] == {"42": [0, 1, 2, 3, 4]} and R["env"]["mode"] == "cpu" and R["env"]["commit"] is True)
check("A4 fold별 기록: test 3행, 대리 행 전부, 검증 행 다시 계산", all(f["test_rows"] == 3 and f["proxy_rows"] == len(px_ids) and f["load_s"] > 0 and f["test_s"] > 0
      and f["proxy_s"] > 0 and f["zero_rows"] == 0 and f["re_rows"] == int((fold_pc == f["fold"]).sum()) for f in fd), f"대리 {len(px_ids)}행")
check("A5 검증 행 다시 계산 = 가짜 fold 조각 (1순위 일치 1.0, 최대 차이 ≤ 1e-4), test 3행도 같음", all(f["re_top1_agree"] == 1.0 and f["re_maxdiff"] <= 1e-4
      and f["test_top1_same"] is True and f["test_maxdiff"] <= 1e-4 for f in fd) and R["recheck"]["rows"] == 2699 and R["recheck"]["models"] == 5
      and R["recheck"]["top1_agree"] == 1.0, f"최대 차이 {max(f['re_maxdiff'] for f in fd):.2e}")
zt = np.load(wa / "h3k_test_logits.npz")
check("A6 h3k_test_logits.npz: (5, 3, 18), lora_test = fold 평균, 커널의 lora_test와 같음(float64)", zt["lora_folds"].shape == (5, 3, 18)
      and np.abs(zt["lora_test"] - zt["lora_folds"].mean(0)).max() < 1e-6 and (zt["ids"] == test_ids).all() and np.abs(zt["lora_test"] - G["lora_test"]).max() == 0
      and G["lora_test"].dtype == np.float64 and G["lora_oof"].dtype == np.float64 and list(zt["labels"]) == G["LABELS"]
      and zt["fold_k"].tolist() == [0, 1, 2, 3, 4] and zt["fold_seed"].tolist() == [42] * 5)
# 이 점검 환경(scikit-learn 1.9.1)의 StratifiedGroupKFold는 Kaggle(1.6.1)·PC fold와 다르게 나눕니다(fold_same False). 커널은 검증 행 다시 계산에
# PC OOF 파일의 fold를 쓰므로 영향이 없고, 커밋 실행에서는 h3k_eval.py가 fold_same True를 확인합니다.
check("A7 lora 자리 OOF는 PC가 저장한 OOF 그대로", np.abs(G["lora_oof"] - pc["oof"]).max() == 0 and R["oof"]["md5"] == hashlib.md5((ROOT / "out/v15/H3/oof.npz").read_bytes()).hexdigest()
      and abs(R["oof"]["ba"] - 0.6164) < 5e-5, f"단독 OOF BA {R['oof']['ba']:.4f} | PC fold = 이 환경의 cv_folds {R['oof']['fold_same']} (다른 행 {R['oof']['fold_diff_rows']})")
zl = np.load(wa / "h3k_proxy_logits.npz")
with contextlib.redirect_stdout(io.StringIO()):
    cm, ctok, _ = G["h3k_build"](str(MODEL), cpu, "cpu")
wired, differ = [], []
for k in (1, 3):
    with contextlib.redirect_stdout(io.StringIO()):
        G["h3k_load_adapter"](cm, AD[(42, k)], seed=42, fold=k)
        lt = G["predict_logits"](cm, ctok, cpu, G["test"].text.values, tag="chk")
        lp_ = G["predict_logits"](cm, ctok, cpu, np.array(texts_px[:6]), tag="chk")
    wired += [float(np.abs(lt - zt["lora_folds"][k]).max()), float(np.abs(lp_ - zl["h3m_folds"][k][:6]).max())]
    differ.append(float(np.abs(lt - zt["lora_folds"][(k + 1) % 5]).max()))
check("A8 fold k의 test·대리 로짓이 그 어댑터에서 나옴", max(wired) < 1e-4 and min(differ) > 1e-2, f"같은 어댑터 최대 차이 {max(wired):.2e}, 다른 fold와 차이 {min(differ):.2e}")
del cm
# n-gram 온도는 이 점검에서 0.1입니다(Open Pool 없이 train만으로 학습, fold도 다름. B3k CPU 점검과 같음). 진짜 값 0.2는 로컬 점검 L2가 봅니다.
check("A9 블렌드 가중치는 v15 그대로, lora 자리 온도 1 (PC OOF), 게이트 함수 = 5-1장 셀", G["weights"] == {"ng": 0.2, "lora": 0.6, "deb": 0.2}
      and "고정한 가중치: ng=0.2, lora=0.6, deb=0.2" in txt and R["test"]["weights"] == {"ng": 0.2, "lora": 0.6, "deb": 0.2} and G["T_LORA"] == 1
      and R["gate_fn_maxdiff"] < 1e-9, f"온도 {R['test']['T']}")
pr = R.get("proxy")
zp = np.load(wa / "h3k_proxy.npz") if (wa / "h3k_proxy.npz").exists() else None
check("A10 대리 test 경로: 표본 B, 두 경로 BA, 고침·망침, h3k_proxy.npz", pr is not None and zp is not None and pr["set"] == "B" and pr["rows"] == len(px_ids)
      and pr["rows_h41"] == len(px_h) and pr["rows_new"] == len(px_n) and set(pr["ba"]) == {"v15", "h3m", "v15_gate", "h3m_gate", "l4", "h3m_alone"}
      and 0 <= pr["diff"] <= 1 and pr["folds"] == 5 and (zp["ids"] == px_ids).all() and (zp["y"] == sub_sv["y"]).all() and zp["G_v15"].shape == (len(px_ids), 18)
      and np.abs(zp["h3m_px"] - zl["h3m_folds"].mean(0)).max() < 1e-6 and (zl["ids"] == px_ids).all() and zl["h3m_folds"].shape == (5, len(px_ids), 18)
      and sum(pr["counts_h3m"]) == len(px_ids), f"1순위 다른 비율 {pr and pr['diff']:.3f}, 고침 {pr and pr['fix']} / 망침 {pr and pr['broke']}")
w = pr["wire"] if pr else {}
# 이 점검에서는 n-gram(Open Pool 없음)·DeBERTa(가짜 모델) 대리 로짓이 저장값과 달라 배선 차이가 큽니다. 값이 기록되는지만 봅니다(진짜 비교는 커밋 실행).
check("A11 배선 점검 값이 기록됨, 저장 묶음 사용, 4B 온도 1", all(w.get(k) is not None for k in ("ng_maxdiff", "deb_maxdiff", "ng_top1_diff", "deb_top1_diff", "G3_maxdiff", "G3_top1_diff"))
      and w["clusters_saved"] is True and w["T_L4"] == 1.0 and w["pred_v15_diff"] == len(px_ids),
      f"n-gram 최대 차이 {w.get('ng_maxdiff'):.2f} (1순위 다른 행 {w.get('ng_top1_diff')}), DeBERTa(가짜) {w.get('deb_maxdiff'):.2f}, G3 {w.get('G3_maxdiff'):.2f}")
Sx = dict(G["H3K_SAVED"])
rx = G["h3k_proxy_eval"](Sx, G["H41_PX"]["ng"], G["H41_PX"]["deb"], zp["h3m_px"])
rx2 = G["h3k_proxy_eval"](Sx, G["H41_PX"]["ng"], Sx["deb"], zp["h3m_px"])
check("A12 대리 경로 함수: 같은 입력이면 커널이 저장한 값 그대로, 저장 묶음을 씀, DeBERTa 대리 로짓을 바꾸면 값이 바뀜", np.abs(rx["G_v15"] - zp["G_v15"]).max() < 1e-9
      and np.abs(rx["G_h3m"] - zp["G_h3m"]).max() < 1e-9 and (rx["preds"]["h3m"] == zp["pred_h3m"]).all() and (rx["clusters"] == Sx["clusters"]).all()
      and np.abs(rx2["G_v15"] - rx["G_v15"]).max() > 1e-3, f"G_v15 최대 차이 {np.abs(rx['G_v15'] - zp['G_v15']).max():.2e}")
oc = R.get("oof_check")
# n-gram OOF가 이 점검 환경에서는 진짜와 다르므로(Open Pool 없음, fold 다름) 기대값과 어긋남으로 나와야 합니다. 진짜 OOF로는 로컬 점검 L2가 맞음을 봅니다.
check("A13 커널 안 OOF 점검이 돌고(이 환경에서는 어긋남으로 나와야 함) 파일 저장", oc is not None and oc["ok"] is False and (wa / "h3k_oof_check.npz").exists() and "어긋남" in txt
      and oc["expect"] == CONF["expect"], f"블렌드 {oc and oc['blend']:.6f} / 게이트 뒤 {oc and oc['gate']:.6f} / SK {oc and oc['sk']:.6f} | 기대 {oc and oc['expect']}")
sub = pd.read_parquet(wa / "submission.parquet")
check("A14 submission.parquet (3, 2) id·model, 라벨은 LABELS 안", sub.shape == (3, 2) and list(sub.columns) == ["id", "model"]
      and (sub.id.astype(str).values == test_ids).all() and sub.model.isin(G["LABELS"]).all() and R["submission"]["shape"] == [3, 2], str(sub.model.tolist()))
check("A15 시간 표", set(R["segments_s"]) == {"n-gram", "lora 자리(H3m)", "DeBERTa", "블렌드·게이트·중심화·Sinkhorn·제출", "요약"}
      and abs(sum(R["segments_s"].values()) - m["end"]) < 1.0 and R["test_s_per_row"] > 0 and R["proxy_s_per_row"] > 0 and R["notes"] == [], str(R["segments_s"]))
check("A16 4B 모델을 읽지 않음, 학습으로 생긴 가중치 파일 없음", not list(wa.glob("*.pt")) and "4b-base" not in txt and "stage1 fold 0 BA" not in txt, f"실행 폴더 파일 {sorted(p.name for p in wa.iterdir())}")

# ================================================================ B. 멈춤 규칙 (L6)
TAIL = [i for i in sorted(CODE) if i >= IRUN]
PX_KEEP = G["H41_PROXY"]


def reset(work):
    G.update(WORK_DIR=work, H41_PROXY=PX_KEEP)
    G["H3"].update(folds=[], skipped=[], notes=[], marks={k: v for k, v in G["H3"]["marks"].items() if k == "ngram"})
    for k in ("build", "folds_done", "proxy", "oof_check", "test", "recheck", "oof", "env", "segments_s", "submission"):
        G["H3"].pop(k, None)
    G["CFG"].update(h3k_stop_h=8.0, h3k_commit_stop_h=CONF["commit_stop_h"], h3k_recheck=True, **ONE)


# ---- F: OOM이면 배치 8로 내려 다시 함 (design.md 3.3 규칙 6, 함수 단위 점검)
real_pl, n_notes, seen = G["predict_logits"], len(G["H3"]["notes"]), []


def fake_pl(model, tok, device, texts, tag="predict"):
    seen.append(G["CFG"]["predict_batch_size"])
    if G["CFG"]["predict_batch_size"] > 8:
        raise torch.OutOfMemoryError("CUDA out of memory (점검용 가짜)")
    return np.zeros((len(texts), 18), dtype=np.float32)


G["predict_logits"] = fake_pl
o1, _ = G["h3k_timed_predict"](None, None, torch.device("cpu"), ["a", "b"], "test_oomcheck")
o2, _ = G["h3k_timed_predict"](None, None, torch.device("cpu"), ["a"], "test_oomcheck2")
check("F1 OOM이면 배치 16 → 8로 내려 그 호출을 다시 하고, 다음 호출도 8, 알림 1개 기록", seen == [16, 8, 8] and o1.shape == (2, 18) and o2.shape == (1, 18)
      and len(G["H3"]["notes"]) == n_notes + 1 and "H3K OOM (test_oomcheck)" in G["H3"]["notes"][-1], G["H3"]["notes"][-1][:120])
try:
    G["CFG"]["predict_batch_size"] = 8
    G["predict_logits"] = lambda *a_, **k_: (_ for _ in ()).throw(torch.OutOfMemoryError("가짜"))
    G["h3k_timed_predict"](None, None, torch.device("cpu"), ["a"], "x")
    f2 = False
except torch.OutOfMemoryError:
    f2 = True
check("F2 배치 8에서도 OOM이면 그대로 실패(더 내리지 않음)", f2)
G["predict_logits"] = real_pl
G["CFG"]["predict_batch_size"] = 16
del G["H3"]["notes"][n_notes:]

wb1 = WORK / "run_B1"
reset(wb1)
real_tp, calls = G["h3k_timed_predict"], []


def tp_then_stop(model, tok, device, texts, tag):
    out = real_tp(model, tok, device, texts, tag)
    if tag.startswith("test_"):
        calls.append(tag)
        if len(calls) == 2:
            G["CFG"]["h3k_stop_h"] = 0.0  # fold 모델 2개의 test 추론 뒤 멈춤 시각을 지나게 함
    return out


G["h3k_timed_predict"] = tp_then_stop
txt, err = run_cells("B1 fold 모델 2개 뒤 멈춤", G, TAIL, wb1)
G["h3k_timed_predict"] = real_tp
print("\n== B1 점검 (L6) ==")
RB = json.load(open(wb1 / "h3k_report.json"))
ztb = np.load(wb1 / "h3k_test_logits.npz")
check("B1-1 fold 0, 1만 돌고 2 ~ 4는 건너뜀, 기록됨, 끝까지 감", err is None and "== H3K DONE ==" in txt and [(f["seed"], f["fold"]) for f in RB["folds"]] == [(42, 0), (42, 1)]
      and [(s["seed"], s["fold"]) for s in RB["skipped"]] == [(42, 2), (42, 3), (42, 4)] and txt.count("[H3K] SKIP H3m") == 3 and RB["folds_done"] == {"42": [0, 1]})
check("B1-2 lora 자리 test 로짓 = 끝낸 fold 2개 평균 (A의 같은 fold 값), OOF는 5 fold 그대로, 제출 파일 나옴", np.abs(ztb["lora_test"] - zt["lora_folds"][:2].mean(0)).max() < 1e-5
      and G["lora_oof"].shape == (2699, 18) and pd.read_parquet(wb1 / "submission.parquet").shape == (3, 2) and "proxy" not in RB and "대리 test 경로: 없음" in txt
      and abs(RB["oof_check"]["blend"] - oc["blend"]) < 1e-9)

wb2 = WORK / "run_B2"
reset(wb2)
G["CFG"]["h3k_commit_stop_h"] = 0.0
txt, err = run_cells("B2 커밋 멈춤", G, [IRUN], wb2)
print("\n== B2 점검 (커밋 멈춤) ==")
RB = json.load(open(wb2 / "h3k_report.json"))
check("B2 커밋 멈춤: fold 5개의 test 추론은 모두 하고 대리 계산·검증 행 다시 계산만 끔, 알림 기록", err is None and len(RB["folds"]) == 5 and RB["skipped"] == []
      and all(f["proxy_rows"] == 0 and f["re_rows"] == 0 for f in RB["folds"]) and any("대리 계산 끔" in s for s in RB["notes"])
      and np.abs(np.load(wb2 / "h3k_test_logits.npz")["lora_test"] - zt["lora_test"]).max() < 1e-6)

# ================================================================ C. 실패 (L7)
print("\n== C 점검 (L7) ==")
real_find = G["find_optional"]
wc1 = WORK / "run_C1"
reset(wc1)
bad = WORK / "bad_adapter.pt"
ck = torch.load(AD[(42, 2)], map_location="cpu", weights_only=True)
ck["labels"] = LABELS[1:] + LABELS[:1]
torch.save(ck, bad)
G["find_optional"] = lambda n_: bad if n_ == AD[(42, 2)].name else real_find(n_)
txt, err = run_cells("C1 라벨 순서가 다른 어댑터", G, TAIL, wc1)
check("C1 어댑터 라벨 순서가 다르면 실패 표시로 멈추고 제출 파일 없음", isinstance(err, AssertionError) and "== H3K FAIL == (lora 자리) AssertionError" in txt
      and "라벨 순서가 노트북 LABELS와 다릅니다" in txt and not (wc1 / "submission.parquet").exists() and "== H3K DONE ==" not in txt)
wc2 = WORK / "run_C2"
reset(wc2)
G["find_optional"] = lambda n_: None if n_ == AD[(42, 4)].name else real_find(n_)
txt, err = run_cells("C2 어댑터 하나가 없음", G, TAIL, wc2)
check("C2 어댑터가 없으면 실패 표시로 멈춤 (학습하지 않음, 제출 파일 없음)", isinstance(err, AssertionError) and "== H3K FAIL == (lora 자리) AssertionError: H3m fold 어댑터가 입력에 없습니다" in txt
      and not (wc2 / "submission.parquet").exists() and not list(wc2.glob("*.pt")))
wc3 = WORK / "run_C3"
reset(wc3)
G["find_optional"] = lambda n_: None if n_ == ONE["h3k_oof_file"] else real_find(n_)
txt, err = run_cells("C3 PC OOF가 없음", G, TAIL, wc3)
check("C3 PC OOF 파일이 없으면 실패 표시로 멈춤 (제출 파일 없음)", isinstance(err, AssertionError) and "== H3K FAIL == (lora 자리) AssertionError" in txt
      and "가 입력에 없습니다" in txt and not (wc3 / "submission.parquet").exists())
G["find_optional"] = real_find

# ================================================================ E. 10 fold 판 (두 시드)
we = WORK / "run_E"
reset(we)
G["CFG"].update(h3k_seeds=[list(s) for s in CONF["seeds"]], h3k_oof_file=CONF["oof_file"])  # 설정 그대로 = 커밋 실행의 구성(두 시드, 두 시드 평균 OOF, 다시 계산 켬)
txt, err = run_cells("E 10 fold 판", G, TAIL, we)
print("\n== E 점검 (10 fold 판) ==")
RE = json.load(open(we / "h3k_report.json"))
zte = np.load(we / "h3k_test_logits.npz")
want = [(s, k) for k in range(5) for s in (42, 1042)]
m42, m1042 = zte["lora_folds"][zte["fold_seed"] == 42].mean(0), zte["lora_folds"][zte["fold_seed"] == 1042].mean(0)
check("E1 fold 모델 10개를 fold 0(s42, s1042) → fold 1 … 순서로, 끝까지 감", err is None and "== H3K DONE ==" in txt and [(f["seed"], f["fold"]) for f in RE["folds"]] == want
      and [f["file"] for f in RE["folds"]] == [str(AD[w_]) for w_ in want] and RE["folds_done"] == {"42": [0, 1, 2, 3, 4], "1042": [0, 1, 2, 3, 4]})
pm2 = np.load(ROOT / "out/v15/H3/s1042/oof_mean2.npz")
check("E3 lora 자리 OOF = 진짜 두 시드 평균 OOF, 검증 행 다시 계산은 모델 10개 모두 그 시드의 가짜 조각과 같음", np.abs(G["lora_oof"] - pm2["oof"]).max() == 0
      and RE["oof"]["file"] == CONF["oof_file"] and RE["recheck"]["models"] == 10 and RE["recheck"]["rows"] == 2 * 2699 and RE["recheck"]["top1_agree"] == 1.0
      and all(f["re_top1_agree"] == 1.0 and f["re_maxdiff"] <= 1e-4 for f in RE["folds"]), f"단독 OOF BA {RE['oof']['ba']:.4f} (PC 기록 0.6172)")
check("E2 lora 자리 test 로짓 = 시드별 fold 평균의 평균, seed 42 쪽은 A와 같음, 대리 경로도 10개로", np.abs(zte["lora_test"] - (m42 + m1042) / 2).max() < 1e-6
      and np.abs(m42 - zt["lora_folds"].mean(0)).max() < 1e-5 and np.abs(m42 - m1042).max() > 1e-2 and RE["proxy"]["folds"] == 10
      and np.load(we / "h3k_proxy_logits.npz")["h3m_folds"].shape == (10, len(px_ids), 18) and pd.read_parquet(we / "submission.parquet").shape == (3, 2))
# ================================================================ G. (v15-H3n) 대리 표본 고르기 (design.md 4장, 6장 N4·N5)
print("\n== G1 점검 (h3n_pick_proxy 식) ==")
pick = G["h3n_pick_proxy"]
SZ = [("B", 6295), ("B1", 5400), ("H41", 2700)]
got = {r_: pick(0.55, r_, 9, 540, SZ, 4.0, 0.10, 10)[0] for r_ in (0.10, 0.15, 0.19, 0.30, 0.37, 0.50)}
e15 = pick(0.55, 0.15, 9, 540, SZ, 4.0, 0.10, 10)[1]["B"]
check("G1 r 0.10·0.15 → B, 0.19 → B1, 0.30·0.37 → H41, 0.50 → 끔; 예상 식 = 경과 + [9 × (540r + 20) + 10 × N × r] / 3600 + 0.10", got == {0.10: "B", 0.15: "B", 0.19: "B1", 0.30: "H41", 0.37: "H41", 0.50: None}
      and abs(e15 - (0.55 + (9 * (540 * 0.15 + 20) + 10 * 6295 * 0.15) / 3600 + 0.10)) < 1e-12, f"{got}, r 0.15 B 예상 {e15:.3f}시간")
SV_KEEP = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in G["H3K_SAVED"].items()}
PXD_KEEP = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in G["H41_PX"].items()}
real_pick = G["h3n_pick_proxy"]
n_h41 = int((SV_KEEP["part"] == 0).sum())


def reset_g(work, fake_pick):
    reset(work)
    G["H3K_SAVED"] = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in SV_KEEP.items()}
    G["H41_PX"].clear()
    G["H41_PX"].update({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in PXD_KEEP.items()})
    G["CFG"].update(h3k_proxy_set="B", h3k_seeds=[list(s_) for s_ in CONF["seeds"]], h3k_oof_file=CONF["oof_file"])
    G["h3n_pick_proxy"] = fake_pick


wg2 = WORK / "run_G2"
reset_g(wg2, lambda *a_, **k_: ("H41", {"B": 9.0, "B1": 8.0, "H41": 3.9}))
tags, real_tp2 = [], G["h3k_timed_predict"]


def tp_rec(model, tok, device, texts, tag):
    tags.append((tag, len(texts)))
    return real_tp2(model, tok, device, texts, tag)


G["h3k_timed_predict"] = tp_rec
txt, err = run_cells("G2 대리 표본 H41로 줄임", G, TAIL, wg2)
G["h3k_timed_predict"] = real_tp2
print("\n== G2 점검 (H41로 줄임) ==")
RG = json.load(open(wg2 / "h3k_report.json"))
zg = np.load(wg2 / "h3k_proxy.npz") if (wg2 / "h3k_proxy.npz").exists() else None
zgl = np.load(wg2 / "h3k_proxy_logits.npz") if (wg2 / "h3k_proxy_logits.npz").exists() else None
check("G2-1 첫 fold 모델 뒤 H41로 줄임: 기록·알림, 대리 행 = 저장 로짓의 H41 행, n-gram·DeBERTa 대리 로짓도 같은 행, 끝까지 감", err is None and "== H3K DONE ==" in txt
      and RG["proxy_pick"]["pick"] == "H41" and any("H3N 대리 표본 줄임: B" in s_ and "→ H41" in s_ for s_ in RG["notes"]) and len(G["H41_PROXY"]) == n_h41
      and (G["H41_PROXY"].id.astype(str).values == SV_KEEP["ids"][SV_KEEP["part"] == 0]).all() and G["H3K_SAVED"]["set"] == "H41"
      and G["H41_PX"]["ng"].shape == (n_h41, 18) and np.abs(G["H41_PX"]["ng"] - PXD_KEEP["ng"][SV_KEEP["part"] == 0]).max() == 0 and G["H41_PX"]["deb"].shape == (n_h41, 18),
      f"H41 {n_h41}행, 알림 {RG['notes']}")
check("G2-2 fold 모델 10개 모두 H41 행으로 대리 계산, 대리 경로가 표본 H41로 계산됨, 순서 test → 검증 행 → 대리", RG.get("proxy") is not None and RG["proxy"]["set"] == "H41"
      and RG["proxy"]["rows"] == n_h41 and RG["proxy"]["rows_new"] == 0 and RG["proxy"]["folds"] == 10 and all(f["proxy_rows"] == n_h41 and f["re_rows"] > 0 for f in RG["folds"])
      and zg is not None and (zg["ids"] == SV_KEEP["ids"][SV_KEEP["part"] == 0]).all() and zgl is not None and zgl["h3m_folds"].shape == (10, n_h41, 18)
      and [t_ for t_, _ in tags[:3]] == ["test_s42_fold0", "re_s42_fold0", "proxy_s42_fold0"] and all(n_ == n_h41 for t_, n_ in tags if t_.startswith("proxy_")),
      f"첫 호출 {tags[:3]}, 대리 BA {RG.get('proxy', {}).get('ba')}")
wg3 = WORK / "run_G3"
reset_g(wg3, lambda *a_, **k_: (None, {"B": 9.0, "B1": 8.0, "H41": 6.0}))
txt, err = run_cells("G3 대리 끔", G, TAIL, wg3)
print("\n== G3 점검 (대리 끔) ==")
RG = json.load(open(wg3 / "h3k_report.json"))
check("G3 셋 다 넘으면 대리를 끄고 검증 행 다시 계산은 fold 모델 10개 모두, 제출 파일 나옴, 알림 기록", err is None and "== H3K DONE ==" in txt and RG["proxy_pick"]["pick"] is None
      and all(f["proxy_rows"] == 0 and f["re_rows"] > 0 for f in RG["folds"]) and len(RG["folds"]) == 10 and "proxy" not in RG and RG["recheck"]["models"] == 10
      and any("H3N 대리 표본: 대리 계산 끔" in s_ for s_ in RG["notes"]) and pd.read_parquet(wg3 / "submission.parquet").shape == (3, 2), str(RG["notes"]))
G["h3n_pick_proxy"] = real_pick
check("G4 nf4 사전 점검은 CPU에서 건너뜀(로그), 처음 실행(A)의 대리 표본 고르기는 B 그대로(알림 없음)", "[H3N] nf4 사전 점검: GPU가 없어 건너뜀" in open(WORK / "smoke_A_log.txt", encoding="utf-8").read()
      and json.load(open(wa / "h3k_report.json"))["proxy_pick"]["pick"] == "B")
del G

# ================================================================ D. 채점 재실행과 같은 길: test 240행 (L8)
INP_D = WORK / "input_D"
(INP_D / "competitions/name-that-llm").mkdir(parents=True)
os.symlink(ROOT / "data/name-that-llm/train.csv", INP_D / "competitions/name-that-llm/train.csv")
dtest[["id", "text"]].to_csv(INP_D / "competitions/name-that-llm/test.csv", index=False)
os.symlink(INP / "datasets", INP_D / "datasets")
wd = WORK / "run_D"
os.environ.update(NTL_INPUT=str(INP_D), NTL_WORK=str(wd), KAGGLE_IS_COMPETITION_RERUN="1")
G = {"__name__": "__main__"}
txt, err = run_cells("D test 240행", G, sorted(CODE), wd)
print("\n== D 점검 (L8, 채점 재실행과 같은 길) ==")
RD = json.load(open(wd / "h3k_report.json")) if (wd / "h3k_report.json").exists() else {}
check("D1 끝까지 감, 대리 계산·검증 행 다시 계산 없음", err is None and "== H3K DONE ==" in txt and "== H3K FAIL ==" not in txt and "FAILED" not in txt and RD.get("rerun") is True
      and G["H41_PROXY"] is None and "proxy" not in RD and "recheck" not in RD and not (wd / "h3k_proxy.npz").exists() and not (wd / "h3k_proxy_logits.npz").exists()
      and all(f["proxy_rows"] == 0 and f["re_rows"] == 0 and f["test_rows"] == len(dtest) for f in RD["folds"]) and len(RD["folds"]) == 5 and RD["env"]["commit"] is False)
check("D2 중심화·Sinkhorn이 게이트 뒤 값에서 이어짐 (200행 이상이라 Sinkhorn 켜짐)", len(dtest) >= G["CFG"]["sinkhorn_min_rows"] and "테스트에 적용: 예측이 바뀐 지문" in txt
      and (G["sinkhorn_balance"](G["center_by_cluster_gamma"](G["test_lp"], G["clusters"], G["GAMMA_FNS"][G["CFG"]["center_gamma"]]), G["CFG"]["sinkhorn_rho"],
                                 G["CFG"]["sinkhorn_iters"], G["CFG"]["sinkhorn_damping"]).argmax(1) == G["final_lp"].argmax(1)).all())
subd = pd.read_parquet(wd / "submission.parquet")
check("D3 submission.parquet (240행, 2) id·model", subd.shape == (len(dtest), 2) and (subd.id.astype(str).values == dtest.id.astype(str).values).all()
      and subd.model.isin(G["LABELS"]).all() and (subd.model.map(G["L2I"]).values == G["final_lp"].argmax(1)).all(),
      f"라벨 {subd.model.nunique()}종, 가장 많은 라벨 {subd.model.value_counts().iloc[0]}개")
check("D4 OOF 점검은 재실행에서도 같은 값 (A와 같음)", abs(RD["oof_check"]["blend"] - oc["blend"]) < 1e-9 and abs(RD["oof_check"]["sk"] - oc["sk"]) < 1e-9)
print(f"D 시간(초): {RD.get('segments_s')} | test 행당 {RD.get('test_s_per_row')}")

print(f"\n최대 메모리(RSS) {rss_gb():.2f}GB")
print(f"== SMOKE {'끝' if ok else '실패'} == {(time.time() - T0) / 60:.1f}분", flush=True)
sys.exit(0 if ok else 1)
