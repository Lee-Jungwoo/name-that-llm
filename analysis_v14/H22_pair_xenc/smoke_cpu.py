"""실험 14-H22 학습 실행 사본의 동작 점검 (CPU). (analysis_v14/H9_pair_expert/smoke_cpu.py의 틀을 복사해 H22 교차 인코더에 맞게 바꿨습니다.)

작은 무작위 DeBERTa(out/v11/H4/smoke/tiny_base, 읽기만, 층 2개·hidden 32, 토크나이저는 진짜와 같은 tokenizer.json)와 그 구조로 만든
작은 'Stage 1b 가중치'로 실행 사본(out/v14/H22/run/s42.ipynb)의 셀을 그대로 exec합니다(Colab 준비 셀은 /content가 없어 건너뜀).
짝 파일·3자 짝·low 목록·needed_pairs는 진짜(읽기만).
  - A: 쌍마다 학습 짝 50개(200짝, 13스텝), 추론 순서쌍 100개, 검증 짝 40개 -> 끝 표시, T1~T7 줄(T4 짝 수·T7 순서쌍 수는 진짜 기대값),
       머리 초기값(T3 = 0), 구간 마스크(T5), 산출 형식(열·dtype·행 수), 두 순서가 모두 있음 -> c(i, j) = −c(j, i)(R6),
       s_s1h = 작은 가중치로 따로 계산한 학습 전 s, 가중치(fp16, 4줄 머리, strict로 다시 읽힘), 학습으로 s가 바뀜, 곡선 줄
  - B: 같은 폴더에서 다시 -> 학습·학습 전 추론을 건너뛰고 같은 산출
  - C: 3스텝에서 멈춤(h22_stop_after_steps) -> "== H22 FAIL == NTL_STOP_AT", 가중치 없음
  - D: 시간 멈춤(h22_max_s_per_step 아주 작게) -> "시간 멈춤", 가중치 없음
  - E: T2 md5 어긋남 -> 실패
사용: nice -n 10 out/v11/H4/smoke/venv/bin/python -I analysis_v14/H22_pair_xenc/smoke_cpu.py   (로그 analysis_v14/H22_pair_xenc/logs/smoke_cpu.log)
"""
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SM = ROOT / "out/v14/H22/smoke"
RUN_NB = ROOT / "out/v14/H22/run/s42.ipynb"
REPO_NB = ROOT / "name_that_llm_v14_H22.ipynb"
TINY = ROOT / "out/v11/H4/smoke/tiny_base"
PAIR_DIR = ROOT / "data/aug_pairs/matched_v14"
BASE = {"use_lora": False, "ngram_train_weights": [12.0], "h22_seed": 42}  # make_deb_run.py의 BASE + RUNS["s42"]
EXPECT = dict(train_ba=0.0, train_ba_tol=1.0, pairs=dict(gem=6166, glm=5860, fg53=4704, fgfl=5940),
              true_pairs=dict(gem=150, glm=150, fg53=149, fgfl=149), needed=13398)  # T2 BA는 작은 무작위 모델이라 보지 않음
SMOKE = {"force_lora": True, "h22_weights_md5": None, "h22_expect": EXPECT, "h22_limit_pairs": 50, "h22_limit_infer": 100,
         "h22_limit_val": 40, "h22_probe": [2, 12], "h22_curve_points": 4}
FILES = ["pair_gemini37_38_matched_clean.parquet", "pair_glm53_flash_matched_clean.parquet", "pair_fable_glm53_matched_clean.parquet",
         "pair_fable_glm53flash_matched_clean.parquet", "triples_fable_glm53_flash_v14.parquet"]


def nb_cells(path):
    return ["".join(c["source"]) for c in json.load(open(path, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]


if len(sys.argv) > 1 and sys.argv[1] == "--child":  # 자식: 실행 사본 하나를 exec
    import builtins
    g = {"__name__": "__main__", "__builtins__": builtins}
    for i, src in enumerate(nb_cells(sys.argv[2])):
        try:
            exec(compile(src, f"<cell {i}>", "exec"), g)
        except SystemExit as e:
            print(f"SystemExit (cell {i}): {e}", flush=True)
            sys.exit(3)
    sys.exit(0)

if len(sys.argv) > 1 and sys.argv[1] == "--defs":  # 자식: 정의 셀(CFG, 데이터, torch 정의, DeBERTa 정의, H22 정의)만 exec하고 과제 하나
    import builtins
    task = sys.argv[2]
    cells = nb_cells(REPO_NB)
    g = {"__name__": "__main__", "__builtins__": builtins, "ROOT_": ROOT}
    for src in cells:
        if src.startswith(("import gc, glob, json", "import torch\n", "COMP = locate_competition_dir()")) \
                or src.startswith("# v11-H4: 파일 이름을 deb_file_tag로") or src.startswith("# v14-H22: 쌍 교차 인코더 정의"):
            exec(compile(src, "<defs>", "exec"), g)
    MARK = "# ==== " + "DEFS TASKS ===="
    exec(compile(open(__file__, encoding="utf-8").read().split(MARK)[1], "<task>", "exec"), g)
    g[task]()
    sys.exit(0)

# ==== DEFS TASKS ====
def make_tiny_weights():
    """작은 구조로 'Stage 1b 가중치' 파일을 만듭니다(무작위, 머리 포함). cfg는 진짜와 같은 deb_pooling·deb_pool_mode."""
    import torch
    torch.manual_seed(0)
    device = torch.device("cpu")
    model, _ = build_deberta(os.environ["NTL_DEB_MODEL"], device)
    with torch.no_grad():
        model.head.weight.normal_(0, 0.5)
    cfg = {k: v for k, v in CFG.items() if k.startswith("deb_")}
    cfg.update(deb_pooling="mean", deb_pool_mode="full", deb_drop_train_prompt_ids=True, deb_stage1_epochs_total=2)
    out = Path(os.environ["H22_OUT"])
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": deb_state(model), "cfg": cfg, "labels": LABELS}, out)
    print("작은 가중치:", out, sum(v.numel() for v in model.state_dict().values()), "개", flush=True)


def check_s1h():
    """작은 가중치로 교차 인코더를 따로 만들어 A 산출의 순서쌍 s_s1h를 다시 계산하고, 저장된 가중치를 strict로 읽어 s를 다시 계산."""
    import torch
    device = torch.device("cpu")
    W = Path(os.environ["H22_WORK"])
    model, tok = build_deberta(os.environ["NTL_DEB_MODEL"], device)
    load_deb(model, os.environ["H22_W"])
    W18 = model.head.weight.detach().clone()
    W4 = torch.stack([W18[L2I[H22_PAIRS[n][0]]] - W18[L2I[H22_PAIRS[n][1]]] for n in H22_NAMES])
    xe = H22XEnc(model.backbone, W4, None)
    xe.eval()
    df = pd.read_parquet(W / "xenc_scores_s42.parquet")
    TOKS = h22_tokenize(tok, train.text.values)
    seqs = H22Seqs(TOKS, tok.cls_token_id, tok.sep_token_id, tok.pad_token_id, CFG["h22_max_len"])
    col = df.pair.map({n: k for k, n in enumerate(H22_NAMES)}).values
    r = np.arange(len(df))
    s0 = h22_score(xe, seqs, df.i.values, df.j.values, device)[r, col]
    print(f"CHECK_S1H {np.abs(s0 - df.s_s1h.values).max():.3e}", flush=True)
    ck = torch.load(W / "xenc_seed42.pt", map_location="cpu", weights_only=True)
    st = ck["state"]
    print(f"CHECK_W head {tuple(st['head.weight'].shape)} dtype {st['head.weight'].dtype} pairs {list(ck['pairs'])} seed {ck['seed']} "
          f"all_fp16 {all(v.dtype == torch.float16 for v in st.values() if v.is_floating_point())} bias {'head.bias' in st}", flush=True)
    xe.load_state_dict(st)  # strict
    xe.eval()
    s1 = h22_score(xe, seqs, df.i.values, df.j.values, device)[r, col]
    print(f"CHECK_W strict load ok | 다시 계산한 s − 저장된 s 최대 {np.abs(s1 - df.s.values).max():.3e}", flush=True)
# ==== DEFS TASKS ====


T0 = time.time()
import numpy as np
import pandas as pd
ok = []


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


assert SM.parent.name == "H22" and SM.name == "smoke"
shutil.rmtree(SM, ignore_errors=True)
for d in ("input/name-that-llm", "input/aug_pairs", "input/h22"):
    (SM / d).mkdir(parents=True)
for f in ("train.csv", "test.csv", "sample_submission.parquet"):
    os.symlink(ROOT / "data/name-that-llm" / f, SM / "input/name-that-llm" / f)
for f in FILES:
    os.symlink(PAIR_DIR / f, SM / "input/aug_pairs" / f)
os.symlink(ROOT / "out/v14/H22/inputs/glm53_low_texts_pool.parquet", SM / "input/aug_pairs/glm53_low_texts_pool.parquet")
os.symlink(ROOT / "out/v14/H22/s2/needed_pairs.parquet", SM / "input/h22/needed_pairs.parquet")
os.symlink(ROOT / "analysis_v10/oof_v10.npz", SM / "input/h22/oof_v10.npz")

ENV = dict(os.environ, NTL_INPUT=str(SM / "input"), NTL_DEB_MODEL=str(TINY), NTL_FOLD_REF=str(ROOT / "analysis_v4/oof_v4.npz"),
           PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
for k in ("NTL_STOP_AT", "NTL_CFG", "NTL_H22_SEED"):
    ENV.pop(k, None)
TINY_W = SM / "input/deb-init/ntl_deb_v11h4_stage1.pt"


def run_defs(task, **env):
    e = dict(ENV, **{k: str(v) for k, v in env.items()})
    r = subprocess.run([sys.executable, "-I", __file__, "--defs", task], env=e, cwd=str(SM), capture_output=True, text=True)
    out = r.stdout + r.stderr
    print("\n".join(l for l in out.splitlines() if not re.search(r"Warning|warnings.warn|^\s*$", l)), flush=True)
    return r.returncode, out


rc, out = run_defs("make_tiny_weights", H22_OUT=TINY_W)
check(rc == 0 and TINY_W.exists(), "작은 Stage 1b 가중치 만듦")


def step(name, work, extra):
    work.mkdir(parents=True, exist_ok=True)
    env = dict(ENV, NTL_WORK=str(work), NTL_CFG=json.dumps({**BASE, **SMOKE, **extra}))
    print(f"\n######## {name}: {RUN_NB.name} | NTL_WORK {work.name} | NTL_CFG {env['NTL_CFG']}", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, "-I", __file__, "--child", str(RUN_NB)], env=env, cwd=str(work), capture_output=True, text=True)
    out = r.stdout + r.stderr
    keep = [l for l in out.splitlines() if not re.search(r"Warning|warnings.warn|Loading weights|^\s*$", l)]
    print("\n".join(keep), flush=True)
    print(f"######## {name} 끝: 종료 코드 {r.returncode}, {time.time() - t:.0f}초", flush=True)
    return r.returncode, out


v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)

# A
WA = SM / "work_A"
rc, outA = step("A (처음부터 끝까지)", WA, {})
check(rc == 0 and "== H22 TRAIN DONE ==" in outA and "== H22 FAIL ==" not in outA, "A 끝 표시, 실패 표시 없음")
check(all(s in outA for s in ("T1 StratifiedGroupKFold가 Kaggle 커널 분할과 같은가:", "T1 fold별 행 수:", "T2 가중치", "T2 strict 로드 성공",
                              "T3 머리 초기값", "T4 gem:", "T4 fgfl:", "T5 짝 64개", "T6 비정상", "T7 추론 순서쌍", "시간 점검: 스텝 2~12",
                              "학습 전 s", "학습 후 s")), "T1~T7·시간 점검·추론 줄 출력")
check(f"T1 fold별 행 수: {np.bincount(v4['fold']).tolist()} | oof_v10.npz와 ids 같음 True, y 같음 True" in outA,
      "T1 노트북 fold = oof_v4.npz fold, ids·y = oof_v10.npz")
check(re.search(r"T3 머리 초기값 .* 최대 절대 차이 0 \(기대 0\) \| 머리 \(4, 32\), bias 없음 True -> 맞음", outA) is not None, "T3 머리 초기값 = 18칸 a행 − b행 (차이 0), 4 × hidden, bias 없음")
t4 = re.findall(r"T4 (\w+): 짝 파일 (\d+)개 중 남음 (\d+) \| 3자 짝에서 더함 (\d+) \| glm-5.3 low 제외 (\d+) \| train 누수 제외 (\d+) \| 최종 (\d+)짝 .*-> (\S+)", outA)
want4 = {"gem": (6166, 0, 0, 0, 6166), "glm": (5830, 30, 1223, 0, 5860), "fg53": (3357, 1347, 1193, 0, 4704), "fgfl": (4567, 1373, 0, 0, 5940)}
check(len(t4) == 4 and all(tuple(int(v) for v in (r[2], r[3], r[4], r[5], r[6])) == want4[r[0]] and r[7] == "맞음" for r in t4),
      f"T4 짝 수 = 설계 3.2절 표 (남음/3자/low/누수/최종) {[(r[0], r[2], r[3], r[4], r[5], r[6]) for r in t4]}")
check(re.search(r"T5 짝 64개 × 두 순서: .*잘린 짝 [1-9]\d*개.* -> 맞음", outA) is not None, "T5 구간 마스크·토크나이저 일치 (잘린 짝 포함)")
check(re.search(r"T7 추론 순서쌍: needed_pairs 13,398개 .*id_i·id_j = train id True.*\{'gem': 150, 'glm': 150, 'fg53': 149, 'fgfl': 149\}.*모든 \(i, j\)에 \(j, i\)도 있음 True -> 맞음", outA)
      is not None, "T7 needed 13,398 ∪ 진짜 짝 150/150/149/149 × 두 순서, 두 순서 모두 있음")
df = pd.read_parquet(WA / "xenc_scores_s42.parquet")
cols = ["i", "j", "id_i", "id_j", "pair", "s", "s_s1h", "needed", "true_pair", "s_gem", "s_glm", "s_fg53", "s_fgfl"]
check(list(df.columns) == cols and len(df) == 100 and df.s.dtype == np.float32 and df.s_s1h.dtype == np.float32 and np.isfinite(df[["s", "s_s1h"]]).all().all(),
      f"xenc_scores 열·행 수·dtype ({list(df.columns)}, {len(df)}행)")
check((df.id_i.values == v10["ids"].astype(str)[df.i.values]).all() and (df.id_j.values == v10["ids"].astype(str)[df.j.values]).all(), "id_i·id_j = train id")
m = df.merge(df[["i", "j", "pair", "s", "s_s1h"]].rename(columns={"i": "j", "j": "i", "s": "s_r", "s_s1h": "s1h_r"}), on=["i", "j", "pair"])
c, cr = (m.s - m.s_r) / 2, (m.s_r - m.s) / 2
check(len(m) == len(df) and np.allclose(c, -cr), f"R6 모든 (i, j)에 (j, i) 있음({len(m)}/{len(df)}), c(i, j) = −c(j, i)")
check((df.s.values == df[[f"s_{n}" for n in ("gem", "glm", "fg53", "fgfl")]].values[np.arange(len(df)), df.pair.map({"gem": 0, "glm": 1, "fg53": 2, "fgfl": 3}).values]).all(),
      "s = 자기 쌍 머리 열")
check(np.abs(df.s - df.s_s1h).max() > 1e-4, f"학습으로 s가 바뀜 (최대 차이 {np.abs(df.s - df.s_s1h).max():.4f})")
vd = pd.read_parquet(WA / "val_scores_s42.parquet")
check(list(vd.columns) == ["pair", "prompt_canon", "s_ab", "s_ba", "s1h_ab", "s1h_ba"] and len(vd) == 40, f"val_scores 열·행 수 ({list(vd.columns)}, {len(vd)})")
cv = pd.read_csv(WA / "curve_s42.csv")
check(list(cv.columns) == ["step", "n_steps", "train_loss", "pair", "val_acc", "val_loss", "n_val", "minutes", "skipped", "overflow"]
      and cv.step.iloc[0] == 0 and cv.step.nunique() >= 5 and set(cv.pair) >= {"all"}, f"curve_s42.csv 점 {cv.step.unique().tolist()}")
T = json.load(open(WA / "times_s42.json"))
check(all(T["checks"][k]["ok"] for k in ("T2", "T3", "T4", "T5", "T6", "T7")) and T["train"]["n_pairs"] == 200 and T["train"]["n_steps"] == 13
      and "probe_s_per_step" in T["train"] and T["seed"] == 42, f"times_s42.json 점검·학습 기록 (짝 {T['train']['n_pairs']}, 스텝 {T['train']['n_steps']})")
check(re.search(r"학습 짝 200개 \(쌍별 gem 50, glm 50, fg53 50, fgfl 50\)", outA) is not None, "학습 짝 쌍마다 50개")
rc, outS = run_defs("check_s1h", H22_WORK=WA, H22_W=TINY_W)
mm = re.search(r"CHECK_S1H ([\d.e+-]+)", outS)
check(mm and float(mm.group(1)) < 1e-4, f"s_s1h = 작은 가중치로 따로 계산한 학습 전 s ({mm.group(1) if mm else None})")
check("CHECK_W head (4, 32) dtype torch.float16 pairs ['gem', 'glm', 'fg53', 'fgfl'] seed 42 all_fp16 True bias False" in outS, "가중치 fp16, 4줄 머리, bias 없음, seed")
mm = re.search(r"CHECK_W strict load ok \| 다시 계산한 s − 저장된 s 최대 ([\d.e+-]+)", outS)
check(mm and float(mm.group(1)) < 1e-4, f"가중치 strict로 다시 읽어 s 재현 ({mm.group(1) if mm else None})")

# B
rc, outB = step("B (다 끝난 뒤 다시)", WA, {})
dfB = pd.read_parquet(WA / "xenc_scores_s42.parquet")
check(rc == 0 and "== H22 TRAIN DONE ==" in outB and "저장된 가중치를 씁니다(학습 건너뜀)" in outB and "부분 파일" in outB
      and np.abs(dfB.s.values - df.s.values).max() < 1e-5 and np.abs(dfB.s_s1h.values - df.s_s1h.values).max() == 0,
      "B 학습·학습 전 추론을 건너뛰고 같은 산출")

# C: 3스텝에서 멈춤
WC = SM / "work_C"
rc, outC = step("C (3스텝에서 멈춤)", WC, {"h22_stop_after_steps": 3})
check(rc == 3 and "== H22 FAIL == NTL_STOP_AT 도달 (3/13 스텝)" in outC and not (WC / "xenc_seed42.pt").exists() and (WC / "h22_s1h_s42.npz").exists(),
      "C 멈춤: 실패 표시, 가중치 없음, 학습 전 점수 부분 파일 있음")

# D: 시간 멈춤
WD = SM / "work_D"
rc, outD = step("D (시간 멈춤)", WD, {"h22_max_s_per_step": 1e-9})
check(rc == 3 and "== H22 FAIL == 시간 멈춤" in outD and not (WD / "xenc_seed42.pt").exists(), "D 시간 멈춤: 가중치 저장 없이 실패 표시")

# E: T2 md5 어긋남
WE = SM / "work_E"
rc, outE = step("E (T2 md5 어긋남)", WE, {"h22_weights_md5": "0" * 32})
check(rc == 3 and "T2 어긋남" in outE and "== H22 FAIL ==" in outE and not list(WE.glob("xenc_*")), "E T2 md5 어긋나면 멈춤")

print(f"\n점검 {sum(ok)}/{len(ok)} 맞음, {time.time() - T0:.0f}초", flush=True)
print("== SMOKE 끝 ==" if all(ok) else "== SMOKE 실패 ==", flush=True)
