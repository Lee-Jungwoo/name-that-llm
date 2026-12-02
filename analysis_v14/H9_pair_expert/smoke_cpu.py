"""실험 14-H9 학습 실행 사본의 동작 점검 (CPU). (analysis_v14/H8_deb_knn/smoke_cpu.py의 틀을 복사해 H9 학습에 맞게 바꿨습니다.)

작은 무작위 DeBERTa(out/v11/H4/smoke/tiny_base, 읽기만, 층 2개·hidden 32)와 그 구조로 만든 작은 'Stage 1b 가중치'로
실행 사본(out/v14/H9/run/p0.ipynb)의 셀을 그대로 exec합니다(Colab 준비 셀은 /content가 없어 건너뜀). 짝 파일은 진짜(data/aug_pairs/matched_v14, 읽기만).
  - P: 정의 셀만 exec해서 진짜 짝 파일 네 개의 정제 뒤 행 수(설계 3.3절 표 12,332 / 11,660 / 6,714 / 9,134)와 짝 배치 구조
       (E1 마이크로 배치마다 같은 프롬프트 두 지문, 8지문, seed 42 순서 재현), train 쌍 단위(gem·glm 150짝, fg53·fgfl 149짝 + 1행)
  - A: 쌍 gem·fg53, E1 짝 200개(25스텝), E2 fold 0·1 + 전체, E2s fold 0 -> 끝 표시, 산출 파일 형식(키·모양·dtype·NaN 위치), T2~T6 줄,
       머리 복사(T3: 학습 전 z = 18칸 로짓 a − b), fold 분리(T5), z_s1h = 작은 가중치 18칸 로짓 a − b(따로 계산), 가중치 파일(fp16, 2칸 머리)
  - B: 같은 폴더에서 다시 -> 두 쌍 모두 건너뜀
  - C: E2·E2s 학습 2개를 마치고 멈춤(h9_stop_after_runs) -> "== H9 FAIL ==" + 부분 파일, 다시 실행 -> E1 가중치·부분 파일에서 이어 함 -> 산출물 = A
  - D: 시간 멈춤(h9_max_s_per_step 아주 작게) -> "시간 멈춤", E1 가중치 없음
  - E: T2 md5 어긋남 -> 실패
사용: out/v11/H4/smoke/venv/bin/python -I analysis_v14/H9_pair_expert/smoke_cpu.py   (로그 analysis_v14/H9_pair_expert/logs/smoke_cpu.log)
"""
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SM = ROOT / "out/v14/H9/smoke"
RUN_NB = ROOT / "out/v14/H9/run/p0.ipynb"
REPO_NB = ROOT / "name_that_llm_v14_H9.ipynb"
TINY = ROOT / "out/v11/H4/smoke/tiny_base"
PAIR_DIR = ROOT / "data/aug_pairs/matched_v14"
BASE = {"use_lora": False, "ngram_train_weights": [12.0]}  # make_deb_run.py의 BASE
SMOKE = {"force_lora": True, "h9_pairs": "gem,fg53", "h9_weights_md5": None, "h9_expect": None, "h9_limit_pairs": 200,
         "h9_folds": [0, 1], "h9_e2s_folds": [0], "h9_probe": [2, 12], "h9_curve_points": 4}
PAIR_FILES = ["pair_gemini37_38_matched_clean.parquet", "pair_glm53_flash_matched_clean.parquet",
              "pair_fable_glm53_matched_clean.parquet", "pair_fable_glm53flash_matched_clean.parquet"]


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

if len(sys.argv) > 1 and sys.argv[1] == "--defs":  # 자식: 정의 셀(CFG, 데이터, torch 정의, DeBERTa 정의, H9 정의)만 exec하고 과제 하나
    import builtins
    task = sys.argv[2]
    cells = nb_cells(REPO_NB)
    g = {"__name__": "__main__", "__builtins__": builtins, "ROOT_": ROOT}
    for src in cells:
        if src.startswith(("import gc, glob, json", "import torch\n", "COMP = locate_competition_dir()")) \
                or src.startswith("# v11-H4: 파일 이름을 deb_file_tag로") or src.startswith("# v14-H9: 어려운 쌍 이진 전문가 정의"):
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
    out = Path(os.environ["H9_OUT"])
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": deb_state(model), "cfg": cfg, "labels": LABELS}, out)
    print("작은 가중치:", out, sum(v.numel() for v in model.state_dict().values()), "개", flush=True)


def check_pairs():
    """진짜 짝 파일 정제 뒤 행 수, E1 짝 배치 구조, train 쌍 단위."""
    exp = {"gem": 12332, "glm": 11660, "fg53": 6714, "fgfl": 9134}
    for name in ("gem", "glm", "fg53", "fgfl"):
        texts, lab, units, info = h9_pool_pairs(name)
        a, b = H9_PAIRS[name][:2]
        P, acc = CFG["h9_units_per_micro"], CFG["h9_accum"]
        rng = np.random.default_rng(CFG["h9_seed"])
        order = rng.permutation(len(units))
        micro = [np.concatenate([units[u] for u in order[i:i + P]]) for i in range(0, len(order), P)]
        df = pd.read_parquet(find_optional(H9_PAIRS[name][2]))
        key = {t: k for t, k in zip(df.text.astype(str), df.prompt_canon.astype(str))}
        ok_mb = all(len(mb) == 2 * P or mb is micro[-1] for mb in micro)
        ok_pair = True
        for mb in micro:
            ks = [key[texts[i]] for i in mb]
            for j in range(0, len(mb), 2):
                ok_pair &= ks[j] == ks[j + 1] and lab[mb[j]] == 0 and lab[mb[j + 1]] == 1
        n_steps = int(np.ceil(len(micro) / acc))
        print(f"CHECK_PAIRS {name} rows {info['rows']} expect {exp[name]} pairs {info['pairs']} low {info['drop_low_rows']} leak {info['leak_rows']} "
              f"struct {info['pair_structure_ok']} micro8 {ok_mb} micro_pairs {ok_pair} steps {n_steps} first_micro_labels {lab[micro[0]].tolist()}", flush=True)
        ia, ib = L2I[a], L2I[b]
        rows = np.where(np.isin(y, [ia, ib]))[0]
        tu, tok_ = h9_units(groups[rows], np.where(y[rows] == ia, 0, 1))
        print(f"CHECK_TRAIN {name} rows {len(rows)} units {len(tu)} pairs {sum(len(u) == 2 for u in tu)} singles {sum(len(u) == 1 for u in tu)} ok {tok_}", flush=True)


def check_s1h():
    """작은 가중치 18칸 로짓 a − b를 deb_predict로 따로 계산해 A의 z_s1h와 비교."""
    import torch
    device = torch.device("cpu")
    W = Path(os.environ["H9_WORK"])
    model, tok = build_deberta(os.environ["NTL_DEB_MODEL"], device)
    load_deb(model, os.environ["H9_W"])
    ref = deb_predict(model, tok, device, train.text.values)
    for name in ("gem", "fg53"):
        z = np.load(W / f"ntl_pairexp_v14h9_{name}_oof.npz")
        ia, ib = L2I[H9_PAIRS[name][0]], L2I[H9_PAIRS[name][1]]
        print(f"CHECK_S1H {name} {np.abs(z['z_s1h'] - (ref[:, ia] - ref[:, ib])).max():.3e}", flush=True)
    ck = torch.load(W / "pairexp_gem_full.pt", map_location="cpu", weights_only=True)
    st = ck["state"]
    print(f"CHECK_W head {tuple(st['head.weight'].shape)} dtype {st['head.weight'].dtype} labels {ck['labels']} pair {ck['pair']} "
          f"all_fp16 {all(v.dtype == torch.float16 for v in st.values() if v.is_floating_point())}", flush=True)
    model.head = torch.nn.Linear(32, 2)
    model.load_state_dict(st)
    print("CHECK_W strict load ok", flush=True)
# ==== DEFS TASKS ====


T0 = time.time()
import numpy as np
import pandas as pd
ok = []


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


assert SM.parent.name == "H9" and SM.name == "smoke"
shutil.rmtree(SM, ignore_errors=True)
(SM / "input/name-that-llm").mkdir(parents=True)
(SM / "input/aug_pairs").mkdir(parents=True)
for f in ("train.csv", "test.csv", "sample_submission.parquet"):
    os.symlink(ROOT / "data/name-that-llm" / f, SM / "input/name-that-llm" / f)
for f in PAIR_FILES:
    os.symlink(PAIR_DIR / f, SM / "input/aug_pairs" / f)

ENV = dict(os.environ, NTL_INPUT=str(SM / "input"), NTL_DEB_MODEL=str(TINY), NTL_FOLD_REF=str(ROOT / "analysis_v4/oof_v4.npz"),
           PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
for k in ("NTL_STOP_AT", "NTL_CFG", "NTL_H9_PAIRS"):
    ENV.pop(k, None)
TINY_W = SM / "input/deb-init/ntl_deb_v11h4_stage1.pt"


def run_defs(task, **env):
    e = dict(ENV, **{k: str(v) for k, v in env.items()})
    r = subprocess.run([sys.executable, "-I", __file__, "--defs", task], env=e, cwd=str(SM), capture_output=True, text=True)
    out = r.stdout + r.stderr
    print("\n".join(l for l in out.splitlines() if not re.search(r"Warning|warnings.warn|^\s*$", l)), flush=True)
    return r.returncode, out


rc, out = run_defs("make_tiny_weights", H9_OUT=TINY_W)
check(rc == 0 and TINY_W.exists(), "작은 Stage 1b 가중치 만듦")

# P: 진짜 짝 파일
print("\n######## P: 짝 파일 정제·짝 배치 구조", flush=True)
rc, outP = run_defs("check_pairs")
EXP_STEPS = {"gem": 771, "glm": 729, "fg53": 420, "fgfl": 571}
for name in ("gem", "glm", "fg53", "fgfl"):
    m = re.search(rf"CHECK_PAIRS {name} rows (\d+) expect (\d+) pairs (\d+) low (\d+) leak (\d+) struct (\w+) micro8 (\w+) micro_pairs (\w+) steps (\d+)", outP)
    check(m and m.group(1) == m.group(2) and m.group(6) == m.group(7) == m.group(8) == "True" and int(m.group(9)) == EXP_STEPS[name],
          f"{name} 정제 뒤 행 수 = 설계 표, 짝 구조, 마이크로 배치 8지문·같은 프롬프트 짝, E1 스텝 {EXP_STEPS[name]} ({m.groups() if m else None})")
    m = re.search(rf"CHECK_TRAIN {name} rows (\d+) units (\d+) pairs (\d+) singles (\d+) ok (\w+)", outP)
    want = (150, 0) if name in ("gem", "glm") else (149, 1)
    check(m and (int(m.group(3)), int(m.group(4))) == want and m.group(5) == "True", f"{name} train 쌍 단위 {want} ({m.groups() if m else None})")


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


KEYS = ["fold", "ids", "name", "pair", "y", "z", "z_e1", "z_s1h", "zs"]
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)

# A
WA = SM / "work_A"
rc, outA = step("A (처음부터 끝까지)", WA, {})
check(rc == 0 and "== H9 TRAIN DONE ==" in outA and "== H9 FAIL ==" not in outA, "A 끝 표시, 실패 표시 없음")
check(all(s in outA for s in ("T1 StratifiedGroupKFold가 Kaggle 커널 분할과 같은가:", "T2 가중치", "T2 strict 로드 성공", "T3 학습 전",
                              "T4 E1 짝 파일", "T5 [gem-e20]", "T6 비정상", "시간 점검: 스텝 2~12", "== H9 PAIR DONE gem ==",
                              "== H9 PAIR DONE fg53 ==")), "T1~T6·시간 점검·쌍 끝 줄 출력")
m = re.findall(r"T3 학습 전 2칸 z vs 18칸 로짓 a − b \(train 앞 64행\): 최대 절대 차이 ([\d.]+)", outA)
# T1: smoke venv(scikit-learn 1.9.1)에서는 분할이 달라 False가 찍히지만, 실행 사본은 그래서 oof_v4.npz fold로 바꿔 씀(아래 OOF fold = oof_v4 점검)
check("T1 fold별 행 수: " + str(np.bincount(v4["fold"]).tolist()) in outA, "T1 노트북 fold = oof_v4.npz fold (fold별 행 수)")
check(len(m) == 2 and all(float(v) < 1e-4 for v in m), f"T3 머리 복사: 학습 전 z = 18칸 로짓 a − b (CPU, {m})")
t5 = re.findall(r"T5 \[(\w+)-(\w+)\] 학습 행 (\d+)개, 그중 fold (\S+) 지문 (\d+)개 \(기대 0\), 정답이 모두 쌍 안 (\w+)", outA)
check(len(t5) == 8 and all(r[4] == "0" and r[5] == "True" for r in t5)
      and [r[2] for r in t5 if r[0] == "gem"] == [str(int(((np.isin(v4["y"], [7, 8])) & (v4["fold"] != k)).sum())) for k in (0, 1)] + ["300"]
      + [str(int(((np.isin(v4["y"], [7, 8])) & (v4["fold"] != 0)).sum()))], f"T5 fold 분리, 학습 행 수 ({t5})")
for name, (a, b) in (("gem", ("gemini-3.7-flash", "gemini-3.8-flash")), ("fg53", ("claude-fable-5", "glm-5.3"))):
    z = np.load(WA / f"ntl_pairexp_v14h9_{name}_oof.npz")
    fin = lambda k: np.isfinite(z[k])
    f01 = np.isin(z["fold"], [0, 1])
    check(sorted(z.files) == KEYS and all(z[k].shape == (2699,) for k in ("z", "zs", "z_e1", "z_s1h", "y", "fold", "ids"))
          and all(z[k].dtype == np.float32 for k in ("z", "zs", "z_e1", "z_s1h")), f"{name} OOF 키·모양·dtype ({sorted(z.files)})")
    check((fin("z") == f01).all() and (fin("zs") == (z["fold"] == 0)).all() and fin("z_e1").all() and fin("z_s1h").all(),
          f"{name} z는 fold 0·1 행만, zs는 fold 0 행만 값, z_e1·z_s1h는 모든 행")
    check((z["ids"] == v10["ids"].astype(str)).all() and (z["y"] == v10["y"]).all() and (z["fold"] == v4["fold"]).all()
          and list(z["pair"]) == [a, b] and str(z["name"]) == name, f"{name} ids·y = oof_v10, fold = oof_v4, pair {list(z['pair'])}")
    check(np.abs(z["z_e1"] - z["z_s1h"]).max() > 1e-3, f"{name} E1 학습으로 z가 바뀜 (최대 차이 {np.abs(z['z_e1'] - z['z_s1h']).max():.3f})")
    cv = pd.read_csv(WA / f"curve_{name}.csv")
    check(len(cv) >= 5 and list(cv.columns[:6]) == ["stage", "step", "n_steps", "train_loss", "val_loss", "val_pair_acc"] and cv.step.iloc[0] == 0,
          f"curve_{name}.csv {len(cv)}줄 (step {cv.step.tolist()})")
    for f in (f"pairexp_{name}_e1.pt", f"pairexp_{name}_full.pt"):
        check((WA / f).exists(), f"가중치 {f}")
T = json.load(open(WA / "times.json"))
check(all(c in T["pairs"]["gem"]["checks"] for c in ("T3", "T4", "T5", "T6")) and T["checks"]["T2"]["ok"]
      and all(k in T["pairs"]["gem"]["runs"] for k in ("e1", "e20", "e21", "full", "e2s0")) and "probe_s_per_step" in T["pairs"]["gem"]["runs"]["e1"]
      and T["pairs"]["gem"]["runs"]["e1"]["n_units"] == 200 and T["pairs"]["gem"]["runs"]["e1"]["n_steps"] == 25,
      f"times.json 점검·학습 기록 (gem E1 단위 {T['pairs']['gem']['runs']['e1'].get('n_units')}, 스텝 {T['pairs']['gem']['runs']['e1'].get('n_steps')})")
rc, outS = run_defs("check_s1h", H9_WORK=WA, H9_W=TINY_W)
m = re.findall(r"CHECK_S1H (\w+) ([\d.e+-]+)", outS)
check(len(m) == 2 and all(float(v) < 1e-4 for _, v in m), f"z_s1h = 작은 가중치 18칸 로짓 a − b (deb_predict로 따로 계산, {m})")
check("CHECK_W head (2, 32) dtype torch.float16 labels ['gemini-3.7-flash', 'gemini-3.8-flash'] pair gem all_fp16 True" in outS
      and "CHECK_W strict load ok" in outS, "전체 가중치 fp16, 2칸 머리, 라벨, strict로 다시 읽힘")

# B
rc, outB = step("B (다 끝난 뒤 다시)", WA, {})
check(rc == 0 and "== H9 TRAIN DONE ==" in outB and outB.count("저장된 OOF 파일이 있어 건너뜁니다") == 2, "B 두 쌍 모두 건너뜀")

# C: E2·E2s 2개 뒤 멈춤 -> 이어 하기
WC = SM / "work_C"
rc, outC1 = step("C1 (E2 학습 2개 뒤 멈춤)", WC, {"h9_pairs": "gem", "h9_stop_after_runs": 2})
pp = WC / "h9_gem_partial.npz"
check(rc == 3 and "== H9 FAIL == h9_stop_after_runs" in outC1 and pp.exists() and sorted(np.load(pp)["done"].tolist()) == ["e20", "e21"]
      and (WC / "pairexp_gem_e1.pt").exists() and not (WC / "ntl_pairexp_v14h9_gem_oof.npz").exists(), "C1 멈춤: E1 가중치 + 부분 파일(e20, e21)")
rc, outC2 = step("C2 (이어 하기)", WC, {"h9_pairs": "gem"})
check(rc == 0 and "== H9 TRAIN DONE ==" in outC2 and "저장된 E1 가중치를 씁니다" in outC2 and "부분 파일에서 이어 함" in outC2
      and "[gem-e20] 이미 끝남" in outC2 and "[gem-e21] 이미 끝남" in outC2 and "[gem-full] 단위" in outC2 and not pp.exists(),
      "C2 E1 가중치·부분 파일에서 이어 해서 끝까지 (부분 파일 지워짐)")
za, zc = np.load(WA / "ntl_pairexp_v14h9_gem_oof.npz"), np.load(WC / "ntl_pairexp_v14h9_gem_oof.npz")
dd = {k: float(np.nanmax(np.abs(za[k] - zc[k]))) for k in ("z", "zs", "z_e1", "z_s1h")}
check(all(v < 1e-4 for v in dd.values()) and all((np.isfinite(za[k]) == np.isfinite(zc[k])).all() for k in ("z", "zs")),
      f"C2 산출물 = A (최대 차이 {dd})")

# D: 시간 멈춤
WD = SM / "work_D"
rc, outD = step("D (시간 멈춤)", WD, {"h9_pairs": "gem", "h9_max_s_per_step": 1e-9})
check(rc == 3 and "== H9 FAIL == 시간 멈춤" in outD and not (WD / "pairexp_gem_e1.pt").exists(), "D 시간 멈춤: E1 가중치 저장 없이 실패 표시")

# E: T2 md5 어긋남
WE = SM / "work_E"
rc, outE = step("E (T2 md5 어긋남)", WE, {"h9_weights_md5": "0" * 32})
check(rc == 3 and "T2 어긋남" in outE and "== H9 FAIL ==" in outE and not list(WE.glob("ntl_pairexp_*")), "E T2 md5 어긋나면 멈춤")

print(f"\n점검 {sum(ok)}/{len(ok)} 맞음, {time.time() - T0:.0f}초", flush=True)
print("== SMOKE 끝 ==" if all(ok) else "== SMOKE 실패 ==", flush=True)
