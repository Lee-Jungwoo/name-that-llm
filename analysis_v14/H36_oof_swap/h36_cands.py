"""실험 14-H36 후보 점검 (design.md 2장). CPU만, 학습 없음, 1분 안.

후보마다 A1 ~ A6(2.1), 단독 BA(M0)와 기록값(4.1 R4), test 경로(가중치 위치·형태, 커널 추론 방식, 커널 시간 추정과 근거 줄)를 점검해
집합 M(판정)·R(참고)을 정하고 표를 logs/h36_cands.log와 out/v14/H36/cands.json에 씁니다.
- 수치 점검: A1 모양, A2 y·ids(키가 있으면), A3 fold(키가 있으면), A6 그 자리 v11 로짓과 최대 절대 차이 > 1e-6, 비정상 값, 0 행(빈 행).
- 근거 줄 점검: fold 키가 없는 파일(n-gram, D_V7, N_CENT)과 A4·행 순서 근거는 (파일, 줄 번호, 들어 있어야 할 글자)로 적고,
  그 줄에 정말 그 글자가 있는지 이 스크립트가 확인합니다. 하나라도 없으면 그 후보는 뺍니다.
- 가중치: 서버 파일은 크기를 적고, WSL(L_GEM·L_GEMs)은 `ssh -o BatchMode=yes linux@6p-wsl ls -la ...`로 **읽기만** 합니다.
- 커널 시간: 근거 줄의 실측(v11 커널 32.0분 등)으로 적은 추정입니다. 숫자 뒤에 "(추정)"을 붙입니다.
다른 가설 파일은 읽기만 합니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H36_oof_swap/h36_cands.py
"""
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v12" / "H1_blend_w"))
from h1lib import DEB_PATHS, LABELS, bas, load_base  # noqa: E402

DONE, FAIL = "### H36 후보 점검 끝", "### H36 후보 점검 실패"
OUT = ROOT / "out/v14/H36"
TOL = 0.0005
K = len(LABELS)
WSL = "linux@6p-wsl"
WSL_REPO = "/home/linux/jw/name-that-llm"

# ---------------------------------------------------------------- 근거 줄 (파일, 줄, 들어 있어야 할 글자)
EV_POOL = [("analysis_pool/pool_oof.py", 262, 'v4 = np.load(ROOT / "analysis_v4" / "oof_v4.npz"'),
           ("analysis_pool/pool_oof.py", 263, 'assert (v4["y"] == G["y"]).all() and (v4["prompt_id"] == G["train"].prompt_id.values).all()'),
           ("analysis_pool/pool_oof.py", 264, 'G["cv_folds"] = [(np.where(v4["fold"] != k)[0], np.where(v4["fold"] == k)[0])'),
           ("analysis_pool/pool_oof.py", 299, "G = notebook_defs()")]
EV = {
    "N_H3": EV_POOL + [("analysis_v11/H3_pool1125/h3_pool.py", 148, "pool_oof.fit(name)")],
    "N_H9": EV_POOL + [("analysis_v11/H9_aug_gemini/h9_pool.py", 364, "G = pool_oof.notebook_defs()")],
    "N_K": EV_POOL + [("analysis_v14/H3_kimi_pool/h3k_pool.py", 413, "G = pool_oof.notebook_defs()")],
    "N_Y": EV_POOL + [("analysis_v14/H11_ystsuji_pool/h11_pool.py", 793, "G = pool_oof.notebook_defs()")],
    "N_SRC": EV_POOL + [("docs/08_hard_pairs.md", 517, "`fit n5000src_bal`"),
                        ("analysis_hard_pairs/logs/ngram_source_balance.log", 23, "n5000src_bal: n-gram OOF BA 0.5016")],
    "N_CENT": [("analysis_v11/H2_centered_twins/centered_fit.py", 41, 'v4 = np.load(HERE.parent.parent / "analysis_v4" / "oof_v4.npz"'),
               ("analysis_v11/H2_centered_twins/centered_fit.py", 42, 'same_fold = all(np.array_equal(b, np.where(v4["fold"] == f)[0])'),
               ("analysis_v11/H2_centered_twins/centered_fit.py", 45, "assert same_fold"),
               ("analysis_v11/H2_centered_twins/centered_fit.py", 89, "oof_cluster=oof_cl")],
    "D_V7": [("analysis_v7/colab/make_deb_run.py", 29, "fold는 Kaggle 커널의 분할(oof_v4.npz의 fold)을 그대로 씁니다"),
             ("analysis_v7/colab/make_deb_run.py", 36, 'cv_folds = [(np.where(_z["fold"] != k)[0], np.where(_z["fold"] == k)[0])'),
             ("EXPERIMENTS.md", 532, "fold는 커널의 분할입니다. Colab(scikit-learn 1.6.1)의 분할이 `analysis_v4/oof_v4.npz`의 `fold`와 2,699개 모두 같음을 확인")],
    "L_V4": [("analysis_v12/H1_blend_w/h1lib.py", 39, 'v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)')],
    # A4 근거 (fold 밖·라벨 무관)
    "A4_KNN": [("analysis_v14/H8_deb_knn/design.md", 20, "train 지문을 한 번도 보지 않음 → 누수 없음"),
               ("analysis_v14/H8_deb_knn/design.md", 34, "**train 지문은 색인에 넣지 않습니다**(주 분기)")],
    "A4_CLM": [("analysis_v14/H15_charlm/h15_lm.py", 194, "oof[te] = m.predict_log_proba(sc.transform(X[te]))")],
    "A4_CENT": [("EXPERIMENTS.md", 1256, "| 검증 중심화 | 군집(train 2,699개 전체에 v10 `topic_clusters` 거리 0.9")],
}
# 커널 시간 근거 줄
TEV = {
    "v11": ("EXPERIMENTS.md", 2120, "추론만, 35분(실행 32.0분)"),
    "8b": ("analysis_v14/H25_8b_swap/design.md", 175, "| v11 방식: OOF 다시 계산 2,699 + full 모델 test 4,000 | 6,699 | 약 25분 | **약 50분** |"),
    "4b": ("analysis_v14/H25_8b_swap/design.md", 178, "4B 부분 약 13분"),
    "gem": ("analysis_v14/H6_gemma_lora/result.md", 152, "예측 fold당 0.59~0.63분"),
    "knn": ("analysis_v14/H8_deb_knn/design.md", 36, "정확 검색**(행렬곱, 근사 색인 없음)"),
    "clm": ("analysis_v14/H15_charlm/result.md", 19, "`h15_lm.py build` 2분 39초(LM 18개 표 + train 점수 133초"),
    "cent": ("analysis_v11/H2_centered_twins/logs/centered_fit.log", 15, "fit 15.3분, 전체 16.0분"),
    "v7": ("EXPERIMENTS.md", 525, "커널 `name-that-llm-v7-deberta` 버전 1, 19.0분"),
}

LORA_W = "4B LoRA (v11 커널 LoRA 셀과 같은 구조, Qwen3-4B)"
DEB_W = "DeBERTa-v3-large (v11 커널 DeBERTa 셀과 같은 구조)"


def C(name, slot, path, key, origin, rec, rec_src, weights, wloc, infer, kmin, tev, a3=None, a4=None, note=""):
    return dict(name=name, slot=slot, path=path, key=key, origin=origin, rec_m0=rec, rec_src=rec_src, weights=weights, wloc=wloc,
                infer=infer, kernel_min=kmin, tev=tev, a3_ev=a3, a4_ev=a4, note=note)


NG_INFER = "커널 안 CPU 학습 (v11 커널 n-gram 셀과 같은 코드, 풀 입력·표본 설정만 바꿈). 풀 데이터는 공개(Open Pool) 또는 업로드 가능"
CANDS = [
    # ---- LoRA 자리 (기준 = analysis_v10/oof_v10.npz lora_logits)
    C("L_8B", "lora", "out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz", "oof", "v12-H6 Qwen3-8B 표본 풀", 0.5834, "v14-H25 result.md 2장 R4",
      ["out/v12/H6/stage2/ntl_lora_v12h6_8b_full.pt"], "server", "8B full 모델 1개로 OOF 다시 계산 2,699 + test 4,000 (v11 방식)", 50, ["8b"]),
    C("L_V4", "lora", "analysis_v4/oof_v4.npz", "lora_oof", "v4 4B 표본 풀", 0.5631, "v14-H25 result.md 2장 R4",
      ["data/weights_v4/ntl_lora_full.pt"], "server", f"{LORA_W}, full 가중치 1개 (v13-H1 커널이 추론함)", 32, ["v11", "4b"], a3="L_V4"),
    C("L_S43", "lora", "out/v12/H4/s43/ntl_lora_v12h4_s43_oof.npz", "oof", "v12-H4 Stage 2 seed 43", 0.6001, "v14-H12 result.md 6장 S43",
      ["out/v12/H4/s43/ntl_lora_v12h4_s43_full.pt"], "server", f"{LORA_W}, full 가중치 1개", 32, ["v11"]),
    C("L_S44", "lora", "out/v12/H4/s44/ntl_lora_v12h4_s44_oof.npz", "oof", "v12-H4 Stage 2 seed 44", 0.6042, "v14-H12 result.md 6장 S44",
      ["out/v12/H4/s44/ntl_lora_v12h4_s44_full.pt"], "server", f"{LORA_W}, full 가중치 1개", 32, ["v11"]),
    C("L_H12", "lora", "out/v14/H12/H12/ntl_lora_v14h12_oof.npz", "oof", "v14-H12 정제 풀 Stage 1b", 0.5990, "v14-H12 result.md 6장 H12",
      ["out/v14/H12/H12/ntl_lora_v14h12_full.pt"], "server", f"{LORA_W}, full 가중치 1개", 32, ["v11"]),
    C("L_GEM", "lora", "out/v14/H6/ntl_lora_v14h6_oof.npz", "oof", "v14-H6 Gemma-4-E4B 앞 18층", 0.4890, "v14-H6 result.md 12.1 H6",
      ["out/v14/H6/run/ntl_lora_v14h6_full.pt"], "wsl",
      "Gemma-4-E4B 앞 18층 + LoRA full 가중치 1개 (WSL에만 있음, 업로드 필요; Kaggle에서 Gemma 백본 접근은 확인 안 함)", 34, ["gem", "v11", "4b"],
      note="3060 예측 540행 0.59분 → 6,699행 약 7.3분, T4는 약 2배로 약 15분, 4B 13분 대신 (추정)"),
    C("L_GEMs", "lora", "out/v14/H6/h6s/ntl_lora_v14h6s_oof.npz", "oof", "v14-H6 Gemma seed 142", 0.4882, "v14-H6 result.md 12.1 H6s",
      [f"out/v14/H6/h6s/ntl_lora_v14h6s_fold{k}.pt" for k in range(5)], "wsl",
      "Gemma 앞 18층 + LoRA fold 가중치 5개, test = 5개 평균 (WSL에만 있음, 업로드 필요)", 70, ["gem", "v11", "4b"],
      note="2,699 + 4,000 × 5 = 22,699행, 3060 약 25분, T4 약 50분, 4B 13분 대신 (추정)"),
    # ---- DeBERTa 자리 (기준 = out/v11/H4/ntl_deb_v11h4_oof.npz)
    C("D_V10", "deb", "analysis_v10/ntl_deb_v10_oof.npz", "oof", "v10 DeBERTa", 0.5765, "v11-H11 result.md BASE M0",
      ["out/v10/ntl_deb_v10_full.pt"], "server", f"{DEB_W}, full 가중치 1개 (v10 커널과 같음)", 32, ["v11"]),
    C("D_V7", "deb", "out/v7/dataset/ntl_deb_oof.npz", "oof", "v7 DeBERTa", 0.5053, "EXPERIMENTS.md 실험 7 요약",
      ["out/v7/dataset/ntl_deb_full.pt"], "server", f"{DEB_W}, full 가중치 1개 (Kaggle 데이터셋 ntl-deberta-v7)", 32, ["v11", "v7"], a3="D_V7"),
    C("D_H11", "deb", "out/v11/H11/ntl_deb_v11h11_oof.npz", "oof", "v11-H11 Stage 2 보강", 0.5769, "v11-H11 result.md H11 M0",
      ["out/v11/H11/ntl_deb_v11h11_full.pt"], "server", f"{DEB_W}, full 가중치 1개", 32, ["v11"]),
    C("D_H11c0", "deb", "out/v11/H11/c0/ntl_deb_v11h11c0_oof.npz", "oof", "v11-H11 대조 재실행", 0.5835, "v11-H11 result.md C0b M0",
      [], "none", "가중치 없음 (OOF만)", None, []),
    C("D_H4c0", "deb", "out/v11/H4/c0/ntl_deb_v11c0_oof.npz", "oof", "v11-H4 대조 재실행", 0.5820, "v11-H11 result.md C0a(H4 C0) M0",
      [], "none", "가중치 없음 (OOF만)", None, []),
    C("D_H5", "deb", "out/v12/H5/ntl_deb_v12h5_oof.npz", "oof", "v12-H5 짝 순위 손실", 0.5791, "v12-H5 result.md H5 M0",
      ["out/v12/H5/ntl_deb_v12h5_full.pt"], "server", f"{DEB_W}, full 가중치 1개", 32, ["v11"]),
    C("D_H5c0", "deb", "out/v12/H5/ntl_deb_v12h5c0_oof.npz", "oof", "v12-H5 대조", 0.6039, "v12-H5 result.md C0 M0",
      [], "none", "가중치 없음 (OOF와 test 3행 npy만)", None, []),
    C("D_H9", "deb", "out/v12/H9/ntl_deb_v12h9_oof.npz", "oof", "v12-H9 정제 풀 Stage 1b", 0.5972, "v12-H9 result.md H9 M0",
      ["out/v12/H9/ntl_deb_v12h9_full.pt"], "server", f"{DEB_W}, full 가중치 1개", 32, ["v11"]),
    C("D_H9r", "deb", "out/v12/H9/h9r/ntl_deb_v12h9r_oof.npz", "oof", "v12-H9 재실행", 0.5954, "v12-H9 result.md H9r M0",
      [], "none", "가중치 없음 (OOF만)", None, []),
    C("D_KNN", "deb", "out/v14/H8/knn/ntl_knn_v14h8_oof.npz", "oof", "v14-H8 kNN (H4 Stage 1b 임베딩, 풀 색인)", 0.5724, "v14-H8 result.md 4장 H8 M0",
      ["out/v11/H4/ntl_deb_v11h4_stage1.pt", "out/v14/H8/emb/pool_emb.npy", "out/v14/H8/emb/pool_meta.npz"], "server",
      "DeBERTa Stage 1b 순전파로 test 임베딩 + 풀 임베딩 색인(미리 계산, 업로드) 정확 검색", 33, ["v11", "knn"], a4="A4_KNN",
      note="DeBERTa 순전파 시간은 v11 DeBERTa와 같고, 6,699 × 230,950 행렬곱 검색은 1분 안 (추정)"),
    C("D_S1H", "deb", "out/v14/H8/knn/ntl_s1h_v14h8_oof.npz", "oof", "v14-H8 Stage 1b 머리 (H4 Stage 1 가중치)", 0.5698, "v14-H8 result.md 4장 S1H M0",
      ["out/v11/H4/ntl_deb_v11h4_stage1.pt"], "server", f"{DEB_W}, Stage 1b 가중치 1개 (train을 보지 않은 모델, 머리 로짓)", 32, ["v11"], a4="A4_KNN"),
    # ---- n-gram 자리 (기준 = analysis_v10/oof_v10.npz ng_logits)
    *[C(f"N_H3{g}", "ng", f"out/v11_H3/{g}/ngram_oof_n5000_bal.npz", "oof_ng", f"v11-H3 풀 {'11/18 시드 1' if g == 'A1' else '11/25 시드 ' + g[1]}",
        rec, "v11-H3 result.md 새 군 fit", [], "cpu", NG_INFER, None, ["v11"], a3="N_H3")
      for g, rec in (("A1", 0.5068), ("B0", 0.4986), ("B1", 0.4956))],
    *[C(f"N_H9{g}", "ng", f"out/v11_H9/{g}/ngram_oof_n5000_bal.npz", "oof_ng", f"v11-H9 gemini 짝 추가 시드 {g[1]}", rec, "v11-H9 result.md M0",
        [], "cpu", NG_INFER + " + 더한 행 업로드", None, ["v11"], a3="N_H9") for g, rec in (("B0", 0.5001), ("B1", 0.5060))],
    *[C(f"N_{g}", "ng", f"out/v14/H3/{g}/ngram_oof_n5000_bal.npz", "oof_ng", f"v14-H3 kimi high {g}", rec, "v14-H3 result.md M0",
        [], "cpu", NG_INFER + " + 더한 행 업로드", None, ["v11"], a3="N_K") for g, rec in (("K0", 0.5082), ("K1", 0.5112), ("KH0", 0.5079))],
    *[C(f"N_{g}", "ng", f"out/v14/H11/{g}/ngram_oof_n5000_bal.npz", "oof_ng", f"v14-H11 ystsuji {g}", rec, "v14-H11 result.md 표 n-gram OOF BA",
        [], "cpu", NG_INFER + " + 더한 행 업로드", None, ["v11"], a3="N_Y") for g, rec in (("Y0", 0.5082), ("Y1", 0.5045), ("YQ0", 0.5030))],
    C("N_SRC", "ng", "out/pool/ngram_oof_n5000src_bal.npz", "oof_ng", "출처 균형 표본 n5000src_bal (docs/08_hard_pairs.md 5.6절, analysis_pool/pool_oof.py)",
      0.5016, "docs/08_hard_pairs.md 5.6절 표", [], "cpu", NG_INFER, None, ["v11"], a3="N_SRC"),
    C("N_CENT", "ng", "out/v11/H2/oof_cent.npz", "oof_cluster", "v11-H2 Centered Twins의 cent 모델 (검증 중심화 = 군집, test와 같은 방식)", 0.5353,
      "v11-H2 logs/centered_fit.log 15줄 군집", [], "cpu", "커널 안 CPU 학습 (v11-H2 커널 방식: 중심화 n-gram fit, 묶음 = test 군집)",
      None, ["v11", "cent"], a3="N_CENT", a4="A4_CENT", note="키 oof_cluster (군집 묶음 중심화, 배포 가능한 쪽). oof_oracle(prompt_id 묶음)은 test에 없는 정보라 쓰지 않음"),
    C("N_CLM", "ng", "out/v14/H15/ntl_charlm_v14h15_oof.npz", "oof", "v14-H15 문자 LM (보간 KN, 보정 LR 5 fold)", None,
      "기록 없음 (P0는 fold 0만, 0.3370)", [], "cpu", "커널 안 CPU: 라벨별 문자 LM 18개 build + 보정 LR", None, ["v11", "clm"], a4="A4_CLM"),
    C("N_MIL", "ng", "out/v14/H5/ntl_mil_v14h5_oof.npz", "oof", "v14-H5 문단 MIL", None, "기록 없음", [], "cpu", "커널 안 CPU 학습", None, ["v11"]),
]
ORDER = {c["name"]: i for i, c in enumerate(CANDS)}


def log(*a):
    print(*a, flush=True)


def check_ev(items):
    res = []
    for f, ln, s in items:
        p = ROOT / f
        try:
            line = p.read_text(encoding="utf-8").splitlines()[ln - 1]
            ok = s in line
        except Exception as e:  # noqa: BLE001
            line, ok = f"(읽기 실패: {e})", False
        res.append(dict(file=f, line=ln, need=s, ok=ok))
    return res


def wsl_ls(paths):
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", WSL, "ls -la " + " ".join(f"{WSL_REPO}/{p}" for p in paths)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return r.returncode, r.stdout.strip(), r.stderr.strip()
    except Exception as e:  # noqa: BLE001
        return -1, "", str(e)


def main():
    T0 = time.time()
    D = load_base()
    y, ids, fold = D["y"], D["ids"].astype(str), D["fold"]
    N = len(y)
    z_h4 = np.load(DEB_PATHS["H4"])
    BASE = dict(lora=D["lora"], deb=z_h4["oof"], ng=D["ng"])
    log(f"== 0. 기준 자리 로짓: lora = analysis_v10/oof_v10.npz lora_logits, deb = {DEB_PATHS['H4'].relative_to(ROOT)} oof, ng = oof_v10.npz ng_logits")
    log(f"   y·fold·prompt_id = analysis_v4/oof_v4.npz, ids = analysis_v10/oof_v10.npz ids ({N}행, {K}라벨)")
    log("   v11 단독 BA(M0): " + ", ".join(f"{s} {bas(y, BASE[s].argmax(1)):.4f}" for s in ("lora", "deb", "ng")))

    rows = []
    for c in CANDS:
        r = dict(c)
        p = ROOT / c["path"]
        z = np.load(p, allow_pickle=True)
        X = z[c["key"]]
        r["mtime"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))
        r["keys"] = sorted(z.files)
        a1 = X.shape == (N, K)
        fin = bool(np.isfinite(X).all()) if a1 else False
        zero_rows = int((np.abs(X).sum(1) == 0).sum()) if a1 else -1
        r["A1"] = bool(a1 and fin and zero_rows == 0)
        r["A1_detail"] = f"모양 {X.shape} {X.dtype}, 유한 {fin}, 0 행 {zero_rows}"
        if c["name"] == "N_MIL" and "rows" in z.files:
            fr = np.bincount(fold[z["rows"]], minlength=5).tolist()
            r["A1_detail"] += f", rows 키 {int(z['rows'].sum())}행 (fold별 {fr}), done {z['done'].tolist()}"
        # A2
        a2 = []
        if "y" in z.files:
            a2.append(("y", bool(z["y"].shape == y.shape and (z["y"] == y).all())))
        if "ids" in z.files:
            a2.append(("ids", bool(z["ids"].shape == ids.shape and (z["ids"].astype(str) == ids).all())))
        if c["name"] == "L_V4":
            a2.append(("y", bool((z["y"] == y).all())))
            a2.append(("prompt_id", bool((z["prompt_id"] == D["pid"]).all())))
        r["A2"] = all(v for _, v in a2)
        r["A2_detail"] = ", ".join(f"{k} {v}" for k, v in a2) or "y·ids 키 없음 (행 순서 근거 = A3 근거 줄)"
        # A3
        ev = []
        if "fold" in z.files:
            a3 = bool((z["fold"] == fold).all())
            r["A3_detail"] = f"fold 키 = oof_v4 fold: {a3}"
        else:
            ev = check_ev(EV[c["a3_ev"]]) if c["a3_ev"] else []
            a3 = bool(ev) and all(e["ok"] for e in ev)
            r["A3_detail"] = ("fold 키 없음 → 근거 줄 " + "; ".join(f"{e['file']}:{e['line']} {'있음' if e['ok'] else '없음'}" for e in ev)) if ev \
                else "fold 키 없음, 근거 줄 없음"
        r["A3"], r["A3_ev"] = a3, ev
        # A4·A5 (출처 규칙)
        a4ev = check_ev(EV[c["a4_ev"]]) if c["a4_ev"] else []
        r["A4"] = all(e["ok"] for e in a4ev)
        r["A4_detail"] = ("근거 줄 " + "; ".join(f"{e['file']}:{e['line']} {'있음' if e['ok'] else '없음'}" for e in a4ev)) if a4ev \
            else "fold 밖 학습 OOF (가설 문서), 다른 파이프라인 예측·가짜 라벨·스태킹 없음"
        r["A4_ev"] = a4ev
        r["A5"] = True
        r["A5_detail"] = "18라벨 단독 분류기 분기"
        # A6
        if a1:
            d6 = float(np.abs(X.astype(np.float64) - BASE[c["slot"]].astype(np.float64)).max())
        else:
            d6 = float("nan")
        r["A6"], r["A6_maxdiff"] = bool(d6 > 1e-6), d6
        # M0
        r["m0"] = float(bas(y, X.argmax(1))) if a1 else float("nan")
        r["m0_fold"] = [float(bas(y[fold == k], X[fold == k].argmax(1))) for k in range(5)] if a1 else []
        r["m0_dis_base"] = float((X.argmax(1) != BASE[c["slot"]].argmax(1)).mean()) if a1 else float("nan")
        r["R4"] = None if c["rec_m0"] is None else bool(abs(r["m0"] - c["rec_m0"]) <= TOL)
        # 가중치
        if c["wloc"] == "server":
            ws = [(w, (ROOT / w).exists(), (ROOT / w).stat().st_size if (ROOT / w).exists() else 0) for w in c["weights"]]
            r["w_ok"] = all(e for _, e, _ in ws)
            r["w_detail"] = "; ".join(f"{w} {'있음' if e else '없음'} ({s / 2**20:.0f}MB)" for w, e, s in ws)
        elif c["wloc"] == "wsl":
            rc, so, se = wsl_ls(c["weights"])
            r["w_ok"] = rc == 0 and all(Path(w).name in so for w in c["weights"])
            r["w_detail"] = f"WSL ls 종료 코드 {rc}: " + (" | ".join(l.split()[-1].split('/')[-1] + f" {int(l.split()[4]) / 2**20:.0f}MB"
                                                                for l in so.splitlines() if l.startswith("-")) or se)
        elif c["wloc"] == "cpu":
            r["w_ok"] = True
            r["w_detail"] = "가중치 필요 없음 (커널 안 CPU 학습)"
        else:
            r["w_ok"] = False
            r["w_detail"] = "full·fold 가중치 없음"
        # 커널 시간
        tev = check_ev([TEV[t] for t in c["tev"]])
        r["tev"] = tev
        r["tev_ok"] = all(e["ok"] for e in tev)
        if c["slot"] == "ng" and c["wloc"] == "cpu":
            extra = None
            if "fit_min" in z.files:
                extra = float(z["fit_min"]) + 7.0 + float(z["fit_min"]) / 5
                r["time_basis"] = (f"npz fit_min {float(z['fit_min']):.1f}분 (fold별 {np.round(z['fold_min'], 1).tolist()}) + prepare 약 7분 + 전체 fit 약 fold 1개분; "
                                   f"v11 커널의 v8 n-gram 시간을 빼지 않은 상한")
            elif c["name"] == "N_CENT":
                extra = 16.0 + 7.0 + 3.0
                r["time_basis"] = "centered_fit.log fit 15.3분·전체 16.0분 + canon·prepare 약 7분 + 전체 fit 약 3분; v8 n-gram 시간을 빼지 않은 상한"
            elif c["name"] == "N_CLM":
                extra = 2.7 + 2.0
                r["time_basis"] = "h15_lm build 2분 39초(LM 18개 + train 점수) + test 4,000행 점수 약 2분 (추정)"
            else:
                extra = None
                r["time_basis"] = "기록 없음"
            r["kernel_min"] = None if extra is None else round(32.0 + extra, 1)
        else:
            r["time_basis"] = c["note"] or ("v11 커널과 같은 구조라 v11 커널 실행 32.0분과 같음" if r["kernel_min"] == 32 else "")
        r["test_ok"] = bool(r["w_ok"] and r["kernel_min"] is not None and r["kernel_min"] <= 480 and r["tev_ok"])
        r["pass_A"] = bool(r["A1"] and r["A2"] and r["A3"] and r["A4"] and r["A5"] and r["A6"])
        rows.append(r)

    R_SET = [r["name"] for r in rows if r["pass_A"]]
    M_SET = [r["name"] for r in rows if r["pass_A"] and r["test_ok"]]
    OUT_ = {r["name"]: [] for r in rows}
    for r in rows:
        for a in ("A1", "A2", "A3", "A4", "A5", "A6"):
            if not r[a]:
                OUT_[r["name"]].append(f"{a} 거짓 ({r.get(a + '_detail', '')})")
        if r["pass_A"] and not r["test_ok"]:
            OUT_[r["name"]].append(f"test 경로 없음 ({r['w_detail']}) → R만")

    log(f"\n== 1. 후보 점검 표 (A1 ~ A6, design 2.1; M0 = 그 로짓 argmax BA, R4 허용 ±{TOL})")
    log("| 이름 | 자리 | 파일 (키) | A1 | A2 | A3 | A4 | A5 | A6 (최대 절대 차이) | M0 | 기록 M0 (출처) | R4 | 1순위 불일치 vs 그 자리 v11 | 집합 |")
    log("|---|---|---|:-:|:-:|:-:|:-:|:-:|---|---:|---|:-:|---:|---|")
    for r in rows:
        t = lambda v: "참" if v else "거짓"  # noqa: E731
        st = "M" if r["name"] in M_SET else ("R" if r["name"] in R_SET else "뺌")
        r4 = "—" if r["R4"] is None else ("맞음" if r["R4"] else "틀림")
        rec = "—" if r["rec_m0"] is None else f"{r['rec_m0']:.4f}"
        log(f"| {r['name']} | {r['slot']} | `{r['path']}` ({r['key']}) | {t(r['A1'])} | {t(r['A2'])} | {t(r['A3'])} | {t(r['A4'])} | {t(r['A5'])} | "
            f"{t(r['A6'])} ({r['A6_maxdiff']:.3g}) | {r['m0']:.4f} | {rec} ({r['rec_src']}) | {r4} | {r['m0_dis_base']:.4f} | {st} |")
    log("\n== 1b. 점검 세부 (A1·A2·A3·A4 근거)")
    for r in rows:
        log(f"  [{r['name']}] 수정 시각 {r['mtime']} | 키 {r['keys']}")
        log(f"     A1: {r['A1_detail']} | A2: {r['A2_detail']} | A3: {r['A3_detail']}")
        log(f"     A4: {r['A4_detail']} | M0 fold별 " + " / ".join(f"{x:.4f}" for x in r["m0_fold"]))
        for e in r["A3_ev"] + r["A4_ev"]:
            log(f"       근거 {e['file']}:{e['line']} {'있음' if e['ok'] else '없음'} — \"{e['need']}\"")

    log("\n== 2. test 경로 (design 2.3; 커널 합계 > 480분이면 M에서 뺌, 시간은 근거 줄 실측에서 만든 추정)")
    log("| 이름 | 가중치 (위치·형태) | 확인 | 커널 추론 방식 | 커널 합계 (분, 추정) | 근거 |")
    log("|---|---|:-:|---|---:|---|")
    for r in rows:
        km = "—" if r["kernel_min"] is None else f"{r['kernel_min']}"
        tv = "; ".join(f"{e['file']}:{e['line']}{'' if e['ok'] else ' (없음)'}" for e in r["tev"])
        log(f"| {r['name']} | {r['w_detail']} | {'참' if r['w_ok'] else '거짓'} | {r['infer']} | {km} | {r['time_basis']}; {tv} |")

    log("\n== 3. 집합")
    log(f"  M (판정, {len(M_SET)}개): {', '.join(M_SET)}")
    log(f"  R (참고, {len(R_SET)}개 = M + {', '.join(x for x in R_SET if x not in M_SET) or '없음'}): {', '.join(R_SET)}")
    bad = {k: v for k, v in OUT_.items() if v}
    log("  뺀 후보·R만인 후보와 이유:")
    for k, v in bad.items():
        log(f"    {k}: " + " / ".join(v))
    r4bad = [r["name"] for r in rows if r["R4"] is False and r["pass_A"]]
    log(f"  R4 (M0 = 기록 ±{TOL}, 기록 있는 R 후보): " + ("모두 맞음" if not r4bad else f"틀림 {r4bad}"))
    OUT.mkdir(parents=True, exist_ok=True)
    js = dict(M=M_SET, R=R_SET, excluded=bad, r4_bad=r4bad,
              cands=[{k: v for k, v in r.items()} for r in rows], order=[c["name"] for c in CANDS])
    (OUT / "cands.json").write_text(json.dumps(js, indent=1, ensure_ascii=False, default=float))
    log(f"  저장: out/v14/H36/cands.json")
    if r4bad:
        log(f"{FAIL}: R4 어긋남 {r4bad}")
        sys.exit(2)
    log(f"\n{DONE} [{(time.time() - T0):.0f}초]")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
