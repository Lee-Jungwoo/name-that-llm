"""재는 일 v15-R12 실행 사본의 동작 점검 (CPU, design.md 6장). (analysis_v15/R11_xenc_clean_s142/smoke_cpu.py를 복사해 seed 142 -> 242, 견주는 원 사본·기록을
H22 s142 -> R4 s242(out/v15/R4/run/s242.ipynb, out/v15/R4/s242/)로 바꿨습니다. 대리 순서쌍 목록 둘(h41, r7)은 그대로.)

작은 무작위 DeBERTa(out/v11/H4/smoke/tiny_base, 읽기만)와 그 구조로 만든 작은 'Stage 1b 가중치'로 실행 사본의 셀을 그대로 exec합니다
(Colab 준비 셀은 /content가 없어 건너뜀. NTL_CFG는 실행 사본의 Colab 준비 셀에 적힌 값을 읽어 그대로 넣습니다).
짝 파일·3자 짝·low 목록·needed_pairs·대리 sha1 목록·대리 본문·순서쌍 목록(R8이 만든 out/v15/R8/inputs/)은 진짜(읽기만). 쌍마다 학습 짝 50개(13스텝), 추론 순서쌍 100개, 검증 짝 40개.
  - CLEAN: out/v15/R12/run/clean_s242.ipynb (seed 242, 대리 행이 든 짝을 뺌)
  - S242 : out/v15/R4/run/s242.ipynb (R4 실행 사본, 읽기만) -> 같은 작은 가중치로 돌려 "바꾸지 않은 것"이 같은지 봅니다
  - PX   : colab/vm_px.py (추론만) -> CLEAN이 저장한 가중치로 같은 순서쌍을 다시 계산
사용: out/v11/H4/smoke/venv/bin/python -I analysis_v15/R12_xenc_clean_s242/smoke_cpu.py   (run_smoke.sh가 로그를 남김)
"""
import ast, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SM = ROOT / "out/v15/R12/smoke"
SEED, CT = 242, "clean_s242"   # v15-R12
NB = {"clean": ROOT / f"out/v15/R12/run/{CT}.ipynb", "s242": ROOT / "out/v15/R4/run/s242.ipynb"}
R8_NB = ROOT / "out/v15/R8/run/clean.ipynb"   # 읽기만 (seed·꼬리표 두 줄만 다른지 봄)
REPO_NB = ROOT / "name_that_llm_v14_H22.ipynb"
H22 = ROOT / "out/v15/R4/s242"   # 원 seed 242 기록 (R4, 읽기만)
TINY = ROOT / "out/v11/H4/smoke/tiny_base"
PAIR_DIR = ROOT / "data/aug_pairs/matched_v14"
INP = ROOT / "out/v15/R8/inputs"   # R8이 만든 목록, 읽기만
EXPECT = dict(train_ba=0.0, train_ba_tol=1.0, pairs=dict(gem=6166, glm=5860, fg53=4704, fgfl=5940),
              true_pairs=dict(gem=150, glm=150, fg53=149, fgfl=149), needed=13398)  # T2 BA는 작은 무작위 모델이라 보지 않음
SMOKE = {"force_lora": True, "h22_weights_md5": None, "h22_expect": EXPECT, "h22_limit_pairs": 50, "h22_limit_infer": 100,
         "h22_limit_val": 40, "h22_probe": [2, 12], "h22_curve_points": 4}
FILES = ["pair_gemini37_38_matched_clean.parquet", "pair_glm53_flash_matched_clean.parquet", "pair_fable_glm53_matched_clean.parquet",
         "pair_fable_glm53flash_matched_clean.parquet", "triples_fable_glm53_flash_v14.parquet"]
SAME_DEFS = ("h22_pair_table", "h22_tokenize", "h22_trunc", "H22Seqs", "H22XEnc", "h22_score", "h22_val_eval", "h22_save_weights", "h22_load_weights", "h22_train")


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


# 0. 실행 사본: 정의 원문이 같은지, NTL_CFG
ca, cb = nb_cells(NB["s242"]), nb_cells(NB["clean"])


def defs(cells):
    out = {}
    for s in cells:
        for n in ast.parse(s).body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                out[n.name] = ast.get_source_segment(s, n)
    return out


da, db = defs(ca), defs(cb)
check(all(da[k] == db[k] for k in da) and sorted(set(db) - set(da)) == ["r8_norm_sha1", "r8_px_run"],
      f"{CT}.ipynb의 함수·클래스 {len(da)}개 원문이 s242.ipynb와 모두 같고(학습·추론 {len(SAME_DEFS)}개 포함: {all(da[k] == db[k] for k in SAME_DEFS)}), 더한 정의는 {sorted(set(db) - set(da))}")
check(len(ca) == len(cb) and sum(x != y for x, y in zip(ca, cb)) == 3, f"셀 {len(cb)}개 중 다른 셀 {sum(x != y for x, y in zip(ca, cb))}개 (Colab 준비, 교차 인코더 정의, 실행)")
CFG_NB = {}
for k, cells in (("s242", ca), ("clean", cb)):
    CFG_NB[k] = json.loads(re.search(r"NTL_CFG='(\{.*\})'", "\n".join(cells)).group(1))
R8X = json.loads((HERE / "r8_expect.json").read_text(encoding="utf-8"))
print(f"  s242 NTL_CFG: {CFG_NB['s242']}\n  clean NTL_CFG: {CFG_NB['clean']}", flush=True)
cr = nb_cells(R8_NB)
dl = [(x, y) for cx, cy in zip(cr, cb) for x, y in zip(cx.splitlines(), cy.splitlines()) if x != y]
check(len(cr) == len(cb) and all(len(x.splitlines()) == len(y.splitlines()) for x, y in zip(cr, cb)) and len(dl) == 2
      and dl[0][0].replace('"h22_seed": 42', '"h22_seed": 242') == dl[0][1] and dl[1] == ('H22_TAG = "clean"  # v15-R8: 산출 이름 꼬리표 (H22는 f"s{H22_SEED}")', f'H22_TAG = "{CT}"  # v15-R8: 산출 이름 꼬리표 (H22는 f"s{{H22_SEED}}")'),
      f"R8 실행 사본 clean.ipynb와 다른 줄은 {len(dl)}개 (NTL_CFG의 h22_seed 42 -> 242, H22_TAG clean -> {CT})")
check({k: v for k, v in CFG_NB["clean"].items() if k != "r8_expect"} == CFG_NB["s242"] and CFG_NB["clean"]["h22_seed"] == SEED
      and CFG_NB["clean"]["r8_expect"]["scope_rows"] == 6295
      and all(CFG_NB["clean"]["r8_expect"]["pairs"][n][k] == R8X["pairs"][n][k] for n in R8X["pairs"] for k in ("first", "dropped", "kept", "val")),
      "NTL_CFG는 s242와 r8_expect만 다름 (seed 242, 대리 6,295행, 쌍별 수 = r8_expect.json)")

assert SM.parent.name == "R12" and SM.name == "smoke"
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
for f in ("r8_cand_sha1.parquet", "r8_px_texts.parquet", "r8_px_h41.parquet", "r8_px_r7.parquet"):
    os.symlink(INP / f, SM / "input/h22" / f)

ENV = dict(os.environ, NTL_INPUT=str(SM / "input"), NTL_DEB_MODEL=str(TINY), NTL_FOLD_REF=str(ROOT / "analysis_v4/oof_v4.npz"),
           PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
for k in ("NTL_STOP_AT", "NTL_CFG", "NTL_H22_SEED"):
    ENV.pop(k, None)
TINY_W = SM / "input/deb-init/ntl_deb_v11h4_stage1.pt"
r = subprocess.run([sys.executable, "-I", __file__, "--defs"], env=dict(ENV, H22_OUT=str(TINY_W)), cwd=str(SM), capture_output=True, text=True)
print("\n".join(l for l in (r.stdout + r.stderr).splitlines() if not re.search(r"Warning|warnings.warn|^\s*$", l)), flush=True)
check(r.returncode == 0 and TINY_W.exists(), "작은 Stage 1b 가중치 만듦")


def step(tag, cmd=None, work=None):
    work = work or SM / f"work_{tag}"
    work.mkdir(parents=True, exist_ok=True)
    env = dict(ENV, NTL_WORK=str(work), NTL_CFG=json.dumps({**CFG_NB[tag if tag in CFG_NB else "clean"], **SMOKE}))
    cmd = cmd or [sys.executable, "-I", __file__, "--child", str(NB[tag])]
    print(f"\n######## {tag}: {' '.join(str(c) for c in cmd[2:])} | NTL_WORK {work.name}", flush=True)
    t = time.time()
    r = subprocess.run(cmd, env=env, cwd=str(work), capture_output=True, text=True)
    out = r.stdout + r.stderr
    print("\n".join(l for l in out.splitlines() if not re.search(r"Warning|warnings.warn|Loading weights|^\s*$", l)), flush=True)
    print(f"######## {tag} 끝: 종료 코드 {r.returncode}, {time.time() - t:.0f}초", flush=True)
    return r.returncode, out, work


KEY = ["i", "j", "pair"]
SAME = ["id_i", "id_j", "needed", "true_pair"]
REAL_T = json.load(open(H22 / "times_s242.json"))["checks"]
REAL = pd.read_parquet(H22 / "xenc_scores_s242.parquet")
print(f"\nR4 원 seed 242 기록: times_s242.json T4 최종 { {n: v['final'] for n, v in REAL_T['T4']['info'].items()} }, T7 {REAL_T['T7']} | "
      f"xenc_scores_s242.parquet {len(REAL):,}행 (needed {int(REAL.needed.sum()):,}, 진짜 짝 {int(REAL.true_pair.sum()):,})", flush=True)

R = {}
for tag, ftag, wname in (("clean", CT, "xenc_clean_seed242.pt"), ("s242", "s242", "xenc_seed242.pt")):
    rc, out, W = step(tag)
    check(rc == 0 and "== H22 TRAIN DONE ==" in out and "== H22 FAIL ==" not in out, f"{tag} 끝 표시, 실패 표시 없음")
    T = json.load(open(W / f"times_{ftag}.json"))
    check(T["seed"] == SEED and all(T["checks"][k]["ok"] for k in ("T2", "T3", "T4", "T5", "T6", "T7")), f"{tag} times json seed {T['seed']}, T2~T7 맞음")
    check(T["checks"]["T4"]["info"] == REAL_T["T4"]["info"],
          f"{tag} T4 짝 수(빼기 전: 파일/남음/3자/low/누수/최종/처음)가 원 s242 기록(R4)과 같음: " + ", ".join(f"{n} {v['final']}" for n, v in T["checks"]["T4"]["info"].items()))
    check(T["checks"]["T7"] == REAL_T["T7"], f"{tag} T7 순서쌍(needed·진짜 짝·합·두 순서·id)이 원 s242 기록(R4)과 같음: {T['checks']['T7']}")
    m = re.search(r"학습 짝 200개 \(쌍별 gem 50, glm 50, fg53 50, fgfl 50\) \| \(a, b\) 순서 비율 ([\d.]+) \| 첫 8개 \(쌍, 목표\) (\[.*?\])\s*$", out, re.M)
    check(m is not None, f"{tag} 학습 짝 쌍마다 50개")
    df = pd.read_parquet(W / f"xenc_scores_{ftag}.parquet")
    mm = df.merge(REAL[KEY + SAME], on=KEY, how="left", suffixes=("", "_h22"), indicator=True)
    check(len(df) == 100 and (mm["_merge"] == "both").all() and all((mm[c].values == mm[c + "_h22"].values).all() for c in SAME),
          f"{tag} smoke 순서쌍 {len(df)}개가 모두 원 s242 표(xenc_scores_s242.parquet)에 있고 id_i·id_j·needed·true_pair가 같음")
    ck = __import__("torch").load(W / wname, map_location="cpu", weights_only=True)
    check(ck["seed"] == SEED and (W / f"val_scores_{ftag}.parquet").exists() and (W / f"curve_{ftag}.csv").exists() and (W / f"h22_s1h_{ftag}.npz").exists(),
          f"{tag} 산출 이름(xenc_scores·val_scores·curve·times·h22_s1h _{ftag}, {wname}), 가중치 안 seed {ck['seed']}")
    R[tag] = dict(df=df, out=out, T=T, W=W, first8=m.group(2) if m else None)

# clean만의 점검: T4c, 대리 순서쌍 점수
T, out, W = R["clean"]["T"], R["clean"]["out"], R["clean"]["W"]
c4 = T["checks"].get("T4c", {})
check(c4.get("ok") is True and c4.get("left") == 0 and c4.get("scope_rows") == 6295
      and all(c4["info"][n][k] == R8X["pairs"][n][k] for n in R8X["pairs"] for k in ("first", "cand_a", "cand_b", "dropped", "kept", "val"))
      and c4["kept"] == R8X["total"]["kept"],
      f"T4c: 쌍별 (처음/a 지문/b 지문/뺀 짝/남은 짝/검증 짝)이 r8_expect.json과 같음, 남은 짝 {c4.get('kept')} (기대 {R8X['total']['kept']}), 남은 짝 중 대리 행 {c4.get('left')}")
check("T4c" not in R["s242"]["T"]["checks"] and "T4c" not in R["s242"]["out"], "s242 실행 사본에는 T4c가 없음 (빼기는 clean에만)")
mv = re.search(r"검증 짝\(crc32 % 20 == 0\): (.*?) \| 합 (\d+) / (\d+) -> 학습 짝 (\d+)", out)
check(mv is not None and (int(mv.group(2)), int(mv.group(3)), int(mv.group(4))) == (R8X["total"]["val"], R8X["total"]["kept"], R8X["total"]["train"]),
      f"clean 검증 짝 / 남은 짝 / 학습 짝 = {mv and mv.groups()[1:]} (기대 {R8X['total']['val']} / {R8X['total']['kept']} / {R8X['total']['train']})")
a, b = R["clean"]["df"], R["s242"]["df"]
check(all((a[c].values == b[c].values).all() for c in KEY + SAME), "clean과 s242의 OOF 순서쌍 목록(i, j, pair, id, needed, true_pair)이 같음")
d0 = float(np.abs(a.s_s1h.values - b.s_s1h.values).max())
check(d0 == 0.0, f"clean과 s242의 학습 전 점수 s_s1h 최대 차이 {d0:g} (기대 0: 짝 표와 무관)")
print(f"  학습 짝 첫 8개: clean {R['clean']['first8']} / s242 {R['s242']['first8']} | 학습 후 s 최대 차이 {float(np.abs(a.s.values - b.s.values).max()):.4f} (짝 수가 달라 순서가 다르면 0이 아님)", flush=True)
check("== R8 PX DONE == ['h41', 'r7']" in out and "R8 PX FAILED" not in out, "clean 대리 순서쌍 점수 끝 표시(목록 둘: h41, r7), 실패 표시 없음")
SC = ["s_gem", "s_glm", "s_fg53", "s_fgfl"]
PXS = {}
for nm in ("h41", "r7"):
    LIST = pd.read_parquet(INP / f"r8_px_{nm}.parquet")
    px = pd.read_parquet(W / f"r8_pxs_{nm}.parquet") if (W / f"r8_pxs_{nm}.parquet").exists() else pd.DataFrame(columns=["id_i", "id_j"] + SC)
    kp = set(zip(px.id_i, px.id_j))
    check(len(px) == len(LIST) > 0 and kp == set(zip(LIST.id_i, LIST.id_j)) and all((j, i) in kp for i, j in kp)
          and list(px.columns) == ["id_i", "id_j"] + SC and bool(np.isfinite(px[SC].values.astype(float)).all()),
          f"r8_pxs_{nm}.parquet {len(px)}행 = 목록 {len(LIST)}행(두 순서 모두), 열 {list(px.columns)}, 값 유한")
    check(T.get("r8_px", {}).get(nm, {}).get("pairs") == len(LIST) and "r8_px_failed" not in T, f"times json r8_px[{nm}] {T.get('r8_px', {}).get(nm)}")
    PXS[nm] = (LIST, px)
check(not (set(zip(PXS["h41"][0].id_i, PXS["h41"][0].id_j)) & set(zip(PXS["r7"][0].id_i, PXS["r7"][0].id_j))), "목록 h41과 r7에 겹치는 순서쌍 없음")

# PX: 추론만 실행(vm_px.py). r7 목록을 다른 이름으로 하나 더 두고, 저장된 가중치로 다시 계산한 값이 학습 실행의 값과 같은지
LIST, px = PXS["r7"]
os.symlink(INP / "r8_px_r7.parquet", SM / "input/h22/r8_px_again.parquet")
rc, out2, _ = step("px", [sys.executable, "-I", str(HERE / "colab/vm_px.py"), str(NB["clean"])], W)
check(rc == 0 and "== R8 PX DONE == ['again', 'h41', 'r7']" in out2 and "== R8 PX FAIL ==" not in out2 and "h41: r8_pxs_h41.parquet이 이미 있어 건너뜁니다" in out2
      and "r7: r8_pxs_r7.parquet이 이미 있어 건너뜁니다" in out2 and "seed 242" in out2, "vm_px.py 끝 표시, 이미 있는 h41·r7은 건너뜀, 가중치 seed 242")
ag = pd.read_parquet(W / "r8_pxs_again.parquet") if (W / "r8_pxs_again.parquet").exists() else None
dmax = float(np.abs(ag.set_index(["id_i", "id_j"]).loc[list(zip(px.id_i, px.id_j))].values - px[SC].values).max()) if ag is not None and len(px) else np.inf
check(dmax <= 1e-5, f"추론만 실행(저장된 가중치를 새로 읽음)의 점수 = 학습 실행의 점수(r7 목록 {len(LIST)}개), 최대 차이 {dmax:.2e} (≤ 1e-5)")
tp = json.load(open(W / "times_px.json")) if (W / "times_px.json").exists() else {}
check(tp.get("r8_px", {}).get("again", {}).get("pairs") == len(LIST), f"times_px.json {tp.get('r8_px')}")

print(f"\n점검 {sum(ok)}/{len(ok)} 맞음, {time.time() - T0:.0f}초", flush=True)
print("== R12 SMOKE 끝 ==" if all(ok) else "== R12 SMOKE 실패 ==", flush=True)
sys.exit(0 if all(ok) else 1)
