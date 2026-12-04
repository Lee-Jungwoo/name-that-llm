"""재는 일 v15-R4 실행 사본의 동작 점검 (CPU, design.md 4.1). (analysis_v14/H22_pair_xenc/smoke_cpu.py의 A 단계 틀을 복사해 줄였습니다.)

작은 무작위 DeBERTa(out/v11/H4/smoke/tiny_base, 읽기만)와 그 구조로 만든 작은 'Stage 1b 가중치'로 실행 사본의 셀을 그대로 exec합니다
(Colab 준비 셀은 /content가 없어 건너뜀. NTL_CFG는 실행 사본의 Colab 준비 셀에 적힌 값을 읽어 그대로 넣습니다).
짝 파일·3자 짝·low 목록·needed_pairs는 진짜(읽기만). 쌍마다 학습 짝 50개(13스텝), 추론 순서쌍 100개, 검증 짝 40개.
  - S242: out/v15/R4/run/s242.ipynb (seed 242)
  - S142: out/v14/H22/run/s142.ipynb (seed 142, H51 실행 사본, 읽기만) -> 같은 작은 가중치로 돌려 시드가 무엇을 바꾸는지 봅니다
점검: 실행 사본 diff 1줄, T4 짝 수·T7 순서쌍이 H51 기록(out/v14/H22/s142/times_s142.json)과 같음, smoke 순서쌍이 xenc_scores_s142.parquet의 같은 키 행과 같음,
      두 시드의 순서쌍 목록·학습 전 점수는 같고 학습 짝 순서·학습 후 점수는 다름, 산출 이름·seed.
사용: out/v11/H4/smoke/venv/bin/python -I analysis_v15/R4_xenc_seed3/smoke_cpu.py   (run_smoke.sh가 로그를 남김)
"""
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SM = ROOT / "out/v15/R4/smoke"
NB = {"s242": ROOT / "out/v15/R4/run/s242.ipynb", "s142": ROOT / "out/v14/H22/run/s142.ipynb"}
REPO_NB = ROOT / "name_that_llm_v14_H22.ipynb"
H51 = ROOT / "out/v14/H22/s142"
TINY = ROOT / "out/v11/H4/smoke/tiny_base"
PAIR_DIR = ROOT / "data/aug_pairs/matched_v14"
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

if len(sys.argv) > 1 and sys.argv[1] == "--defs":  # 자식: 정의 셀만 exec하고 작은 가중치를 만듦 (v14-H22 smoke와 같음)
    import builtins
    cells = nb_cells(REPO_NB)
    g = {"__name__": "__main__", "__builtins__": builtins}
    for src in cells:
        if src.startswith(("import gc, glob, json", "import torch\n", "COMP = locate_competition_dir()")) \
                or src.startswith("# v11-H4: 파일 이름을 deb_file_tag로") or src.startswith("# v14-H22: 쌍 교차 인코더 정의"):
            exec(compile(src, "<defs>", "exec"), g)
    exec(compile('''
import torch
torch.manual_seed(0)
model, _ = build_deberta(os.environ["NTL_DEB_MODEL"], torch.device("cpu"))
with torch.no_grad():
    model.head.weight.normal_(0, 0.5)
cfg = {k: v for k, v in CFG.items() if k.startswith("deb_")}
cfg.update(deb_pooling="mean", deb_pool_mode="full", deb_drop_train_prompt_ids=True, deb_stage1_epochs_total=2)
out = Path(os.environ["H22_OUT"])
out.parent.mkdir(parents=True, exist_ok=True)
torch.save({"state": deb_state(model), "cfg": cfg, "labels": LABELS}, out)
print("작은 가중치:", out, sum(v.numel() for v in model.state_dict().values()), "개", flush=True)
''', "<tiny>", "exec"), g)
    sys.exit(0)

T0 = time.time()
import numpy as np
import pandas as pd
ok = []


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


# 0. 실행 사본 diff
ca, cb = nb_cells(NB["s142"]), nb_cells(NB["s242"])
la, lb = "\n#CELL\n".join(ca).splitlines(), "\n#CELL\n".join(cb).splitlines()
dif = [(x, y) for x, y in zip(la, lb) if x != y]
check(len(la) == len(lb) and len(dif) == 1 and dif[0][0].replace('"h22_seed": 142', '"h22_seed": 242') == dif[0][1],
      f"실행 사본 s242.ipynb와 H51 실행 사본 s142.ipynb의 코드 차이 {len(dif)}줄 (h22_seed 142 -> 242) | 줄 수 {len(la)} / {len(lb)}")
CFG_NB = {}
for k, cells in (("s142", ca), ("s242", cb)):
    m = re.search(r"NTL_CFG='(\{.*?\})'", "\n".join(cells))
    CFG_NB[k] = json.loads(m.group(1))
    print(f"  {k} 실행 사본의 NTL_CFG: {CFG_NB[k]}", flush=True)
check(CFG_NB["s242"]["h22_seed"] == 242 and {k: v for k, v in CFG_NB["s242"].items() if k != "h22_seed"} == {k: v for k, v in CFG_NB["s142"].items() if k != "h22_seed"},
      "NTL_CFG는 h22_seed만 다름 (242)")

assert SM.parent.name == "R4" and SM.name == "smoke"
shutil.rmtree(SM, ignore_errors=True)  # 이 smoke가 만드는 폴더만 지움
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
           PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
for k in ("NTL_STOP_AT", "NTL_CFG", "NTL_H22_SEED"):
    ENV.pop(k, None)
TINY_W = SM / "input/deb-init/ntl_deb_v11h4_stage1.pt"
r = subprocess.run([sys.executable, "-I", __file__, "--defs"], env=dict(ENV, H22_OUT=str(TINY_W)), cwd=str(SM), capture_output=True, text=True)
print("\n".join(l for l in (r.stdout + r.stderr).splitlines() if not re.search(r"Warning|warnings.warn|^\s*$", l)), flush=True)
check(r.returncode == 0 and TINY_W.exists(), "작은 Stage 1b 가중치 만듦")


def step(tag):
    work = SM / f"work_{tag}"
    work.mkdir(parents=True, exist_ok=True)
    env = dict(ENV, NTL_WORK=str(work), NTL_CFG=json.dumps({**CFG_NB[tag], **SMOKE}))
    print(f"\n######## {tag}: {NB[tag].relative_to(ROOT)} | NTL_WORK {work.name} | NTL_CFG {env['NTL_CFG']}", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, "-I", __file__, "--child", str(NB[tag])], env=env, cwd=str(work), capture_output=True, text=True)
    out = r.stdout + r.stderr
    print("\n".join(l for l in out.splitlines() if not re.search(r"Warning|warnings.warn|Loading weights|^\s*$", l)), flush=True)
    print(f"######## {tag} 끝: 종료 코드 {r.returncode}, {time.time() - t:.0f}초", flush=True)
    return r.returncode, out, work


KEY = ["i", "j", "pair"]
SAME = ["id_i", "id_j", "needed", "true_pair"]
REAL_T = json.load(open(H51 / "times_s142.json"))["checks"]
REAL = pd.read_parquet(H51 / "xenc_scores_s142.parquet")
print(f"\nH51 기록: times_s142.json T4 최종 { {n: v['final'] for n, v in REAL_T['T4']['info'].items()} }, T7 {REAL_T['T7']} | "
      f"xenc_scores_s142.parquet {len(REAL):,}행 (needed {int(REAL.needed.sum()):,}, 진짜 짝 {int(REAL.true_pair.sum()):,})", flush=True)

R = {}
for tag in ("s242", "s142"):
    seed = int(tag[1:])
    rc, out, W = step(tag)
    check(rc == 0 and "== H22 TRAIN DONE ==" in out and "== H22 FAIL ==" not in out, f"{tag} 끝 표시, 실패 표시 없음")
    check(f"v14-H22 seed {seed} |" in out and re.search(rf"\| seed {seed}$", out, re.M) is not None, f"{tag} 로그의 seed = {seed} (산출 이름·학습 줄)")
    T = json.load(open(W / f"times_{tag}.json"))
    check(T["seed"] == seed and all(T["checks"][k]["ok"] for k in ("T2", "T3", "T4", "T5", "T6", "T7")), f"{tag} times json seed {T['seed']}, T2~T7 맞음")
    check(T["checks"]["T4"]["info"] == REAL_T["T4"]["info"],
          f"{tag} T4 짝 수(파일/남음/3자/low/누수/최종/처음)가 H51 기록과 같음: " + ", ".join(f"{n} {v['final']}" for n, v in T["checks"]["T4"]["info"].items()))
    check(T["checks"]["T7"] == REAL_T["T7"], f"{tag} T7 순서쌍(needed·진짜 짝·합·두 순서·id)이 H51 기록과 같음: {T['checks']['T7']}")
    m = re.search(r"학습 짝 200개 \(쌍별 gem 50, glm 50, fg53 50, fgfl 50\) \| \(a, b\) 순서 비율 ([\d.]+) \| 첫 8개 \(쌍, 목표\) (\[.*?\])\s*$", out, re.M)
    check(m is not None, f"{tag} 학습 짝 쌍마다 50개")
    df = pd.read_parquet(W / f"xenc_scores_{tag}.parquet")
    mm = df.merge(REAL[KEY + SAME], on=KEY, how="left", suffixes=("", "_h51"), indicator=True)
    check(len(df) == 100 and (mm["_merge"] == "both").all() and all((mm[c].values == mm[c + "_h51"].values).all() for c in SAME),
          f"{tag} smoke 순서쌍 {len(df)}개가 모두 H51 표(xenc_scores_s142.parquet)에 있고 id_i·id_j·needed·true_pair가 같음")
    ck = __import__("torch").load(W / f"xenc_seed{seed}.pt", map_location="cpu", weights_only=True)
    check(ck["seed"] == seed and (W / f"val_scores_{tag}.parquet").exists() and (W / f"curve_{tag}.csv").exists() and (W / f"h22_s1h_{tag}.npz").exists(),
          f"{tag} 산출 이름(xenc_scores·val_scores·curve·times·h22_s1h·xenc_seed{seed}.pt), 가중치 안 seed {ck['seed']}")
    R[tag] = dict(df=df, first8=m.group(2) if m else None, coin=m.group(1) if m else None)

a, b = R["s242"]["df"], R["s142"]["df"]
check(all((a[c].values == b[c].values).all() for c in KEY + SAME), "두 시드의 순서쌍 목록(i, j, pair, id, needed, true_pair)이 같음 (시드가 추론 목록을 바꾸지 않음)")
d0 = float(np.abs(a.s_s1h.values - b.s_s1h.values).max())
d1 = float(np.abs(a.s.values - b.s.values).max())
check(d0 == 0.0, f"두 시드의 학습 전 점수 s_s1h 최대 차이 {d0:g} (기대 0)")
check(d1 > 1e-4, f"두 시드의 학습 후 점수 s가 다름 (최대 차이 {d1:.4f})")
check(R["s242"]["first8"] != R["s142"]["first8"] and R["s242"]["first8"] is not None,
      f"학습 짝 순서가 시드에 따라 다름: s242 {R['s242']['first8']} (a, b 비율 {R['s242']['coin']}) / s142 {R['s142']['first8']} (a, b 비율 {R['s142']['coin']})")

# avg3.py: 같은 표 세 장의 평균 = 그 표, 키가 다른 표는 멈춤
PY = [str(ROOT / ".venv/bin/python"), "-I", "-W", "ignore", str(ROOT / "analysis_v15/R4_xenc_seed3/avg3.py")]
fa = str(SM / "work_s242/xenc_scores_s242.parquet")
va = str(SM / "work_s242/val_scores_s242.parquet")
r = subprocess.run(PY + ["--tables", fa, fa, fa, "--val_tables", va, va, va, "--out", str(SM / "avg_same.parquet"), "--val_out", str(SM / "avg_same_val.parquet")],
                   capture_output=True, text=True)
print(r.stdout[-1500:] + r.stderr[-500:], flush=True)
same = pd.read_parquet(SM / "avg_same.parquet") if r.returncode == 0 else None
check(same is not None and list(same.columns) == list(a.columns) and all((same[c].values == a[c].values).all() for c in KEY + SAME)
      and float(np.abs(same.s.values - a.s.values).max()) < 1e-6 and "### R4 평균 표 끝" in r.stdout, "avg3.py: 같은 표 세 장의 평균 = 그 표 (열·키 같음, s 차이 < 1e-6)")
r = subprocess.run(PY + ["--tables", fa, fa, str(SM / "work_s142/xenc_scores_s142.parquet"), "--out", str(SM / "avg_mix.parquet"), "--no_val"], capture_output=True, text=True)
mix = pd.read_parquet(SM / "avg_mix.parquet") if r.returncode == 0 else None
check(mix is not None and float(np.abs(mix.s.values - (2 * a.s.values.astype(np.float64) + b.s.values.astype(np.float64)) / 3).max()) < 1e-6,
      "avg3.py: (s242, s242, s142) 평균 = (2·s242 + s142) / 3")
bad = a.copy()
bad.loc[0, "i"] = int(bad.i.max()) + 1
bad.to_parquet(SM / "bad_keys.parquet", index=False)
r = subprocess.run(PY + ["--tables", fa, fa, str(SM / "bad_keys.parquet"), "--out", str(SM / "avg_bad.parquet"), "--no_val"], capture_output=True, text=True)
check(r.returncode != 0 and "### R4 평균 표 실패" in r.stdout and not (SM / "avg_bad.parquet").exists(), "avg3.py: 키가 다른 표를 넣으면 멈춤(저장 없음)")

print(f"\n점검 {sum(ok)}/{len(ok)} 맞음, {time.time() - T0:.0f}초", flush=True)
print("== R4 SMOKE 끝 ==" if all(ok) else "== R4 SMOKE 실패 ==", flush=True)
