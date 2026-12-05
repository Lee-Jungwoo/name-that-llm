"""재는 일 v15-R14 실행 사본의 동작 점검 (CPU, design.md 6장). (analysis_v15/R11_xenc_clean_s142/smoke_cpu.py를 복사해 견주는 사본을 R8 clean 실행 사본으로,
쌍을 일곱으로(새 쌍 짝 파일·needed_pairs_r14·대리 새 순서쌍 목록), 기대값을 r14_expect.json으로 바꿨습니다.)

작은 무작위 DeBERTa(out/v11/H4/smoke/tiny_base, 읽기만)와 그 구조로 만든 작은 'Stage 1b 가중치'로 실행 사본의 셀을 그대로 exec합니다.
  - CLEAN: out/v15/R14/run/pairs7.ipynb (쌍 일곱, seed 42)
  - S142 자리: out/v15/R8/run/clean.ipynb (R8 실행 사본, 읽기만) -> 같은 작은 가중치로 돌려 "바꾸지 않은 것"(네 쌍 짝 표·학습 전 점수)이 같은지 봅니다
  - PX   : colab/vm_px.py (추론만) -> CLEAN이 저장한 가중치로 같은 순서쌍을 다시 계산
사용: out/v11/H4/smoke/venv/bin/python -I analysis_v15/R14_xenc_pairs/smoke_cpu.py   (run_smoke.sh가 로그를 남김)
"""
import ast, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SM = ROOT / "out/v15/R14/smoke"
SEED, CT = 42, "pairs7"   # v15-R14
NB = {"clean": ROOT / f"out/v15/R14/run/{CT}.ipynb", "s142": ROOT / "out/v15/R8/run/clean.ipynb"}   # "s142" 자리 = R8 clean
R8_NB = ROOT / "out/v15/R8/run/clean.ipynb"   # 읽기만 (seed·꼬리표 두 줄만 다른지 봄)
REPO_NB = ROOT / "name_that_llm_v14_H22.ipynb"
H22 = ROOT / "out/v15/R8/clean"
INP14 = ROOT / "out/v15/R14/inputs"
X14 = json.loads((HERE / "r14_expect.json").read_text(encoding="utf-8"))
NEW = ("lusol", "g55k3", "solte")
TINY = ROOT / "out/v11/H4/smoke/tiny_base"
PAIR_DIR = ROOT / "data/aug_pairs/matched_v14"
INP = ROOT / "out/v15/R8/inputs"   # R8이 만든 목록, 읽기만
EXPECT = dict(train_ba=0.0, train_ba_tol=1.0, pairs=X14["pairs"], true_pairs=X14["true_pairs"], needed=X14["needed"])
EXPECT8 = dict(train_ba=0.0, train_ba_tol=1.0, pairs=dict(gem=6166, glm=5860, fg53=4704, fgfl=5940),
               true_pairs=dict(gem=150, glm=150, fg53=149, fgfl=149), needed=13398)  # T2 BA는 작은 무작위 모델이라 보지 않음
SMOKE = {"force_lora": True, "h22_weights_md5": None, "h22_expect": EXPECT, "h22_limit_pairs": 50, "h22_limit_infer": 100,
         "h22_limit_val": 40, "h22_probe": [2, 12], "h22_curve_points": 4, "h22_max_s_per_step": 60.0}  # 시간 한도는 smoke에서 보지 않음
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
ca, cb = nb_cells(NB["s142"]), nb_cells(NB["clean"])


def defs(cells):
    out = {}
    for s in cells:
        for n in ast.parse(s).body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                out[n.name] = ast.get_source_segment(s, n)
    return out


da, db = defs(ca), defs(cb)
check(da == db, f"{CT}.ipynb의 함수·클래스 {len(db)}개 원문이 R8 clean.ipynb와 모두 같음 (학습·추론 {len(SAME_DEFS)}개 포함)")
check(len(ca) == len(cb) and sum(x != y for x, y in zip(ca, cb)) == 2, f"셀 {len(cb)}개 중 다른 셀 {sum(x != y for x, y in zip(ca, cb))}개 (Colab 준비, 교차 인코더 정의)")
# 0b. Colab 경로(이 CPU 점검은 /content 분기를 타지 않음): 실행 사본이 읽는 /content 파일·h22_find 이름을 bootstrap.sh가 모두 올리는가
#     (v15-R14 VM 1 실패 01:23: Colab 분기 assert가 needed_pairs.parquet를 요구, bootstrap은 needed_pairs_r14.parquet를 올림)
BS = (HERE / "colab/bootstrap.sh").read_text(encoding="utf-8")
NBT = "\n".join(cb)


def uploaded(path):
    d, b = path.rsplit("/", 1)
    return path in BS or (f"{d}/$f" in BS and re.search(rf"\bfor f in [^;\n]*\b{re.escape(b)}\b", BS) is not None) or (f"{d}/$(basename $f)" in BS and b.startswith("r8_px_"))


CP = sorted(set(re.findall(r'"(/content/(?:data|run)/[^"*${}]+\.[a-z]+)"', NBT)))
HF = sorted(set(re.findall(r'h22_find\("([^"]+)"\)', NBT)) | set(re.findall(r'"([\w.]+\.parquet)"\),?\s*(?:#[^\n]*)?\n', re.search(r"H22_PAIRS = \{.*?\n\}", NBT, re.S).group(0)))
            | {re.search(r'H22_NEEDED = "([^"]+)"', NBT).group(1)})
bad = [p for p in CP if not uploaded(p)] + [n for n in HF if n not in BS]
check(CP and "/content/data/h22/needed_pairs_r14.parquet" in CP and "/content/data/h22/needed_pairs.parquet" not in NBT and not bad,
      f"Colab 분기가 읽는 /content 파일 {len(CP)}개 {CP}와 h22_find 이름 {len(HF)}개를 bootstrap.sh가 모두 올림 (안 올리는 것 {bad})")
CFG_NB = {}
for k, cells in (("s142", ca), ("clean", cb)):
    CFG_NB[k] = json.loads(re.search(r"NTL_CFG='(\{.*\})'", "\n".join(cells)).group(1))
print(f"  R8 clean NTL_CFG: {CFG_NB['s142']}\n  R14 NTL_CFG: {CFG_NB['clean']}", flush=True)
check(sorted(k for k in set(CFG_NB["clean"]) | set(CFG_NB["s142"]) if CFG_NB["clean"].get(k) != CFG_NB["s142"].get(k)) == ["h22_expect", "h22_max_s_per_step", "r8_expect"]
      and CFG_NB["clean"]["h22_seed"] == SEED and CFG_NB["clean"]["r8_expect"]["pairs"] == X14["r8"] and CFG_NB["clean"]["h22_expect"]["pairs"] == X14["pairs"]
      and CFG_NB["clean"]["h22_max_s_per_step"] == 4.7,
      "NTL_CFG는 R8 clean과 r8_expect·h22_expect(일곱 쌍 = r14_expect.json)·h22_max_s_per_step 4.7만 다름, seed 42")
R8X = dict(pairs={n: dict(v, cand_a=None, cand_b=None) for n, v in X14["r8"].items()}, total=X14["total"])

assert SM.parent.name == "R14" and SM.name == "smoke"
shutil.rmtree(SM, ignore_errors=True)  # 이 smoke가 만드는 폴더만 지움
for d in ("input/name-that-llm", "input/aug_pairs", "input/h22"):
    (SM / d).mkdir(parents=True)
for f in ("train.csv", "test.csv", "sample_submission.parquet"):
    os.symlink(ROOT / "data/name-that-llm" / f, SM / "input/name-that-llm" / f)
for f in FILES:
    os.symlink(PAIR_DIR / f, SM / "input/aug_pairs" / f)
os.symlink(ROOT / "out/v14/H22/inputs/glm53_low_texts_pool.parquet", SM / "input/aug_pairs/glm53_low_texts_pool.parquet")
os.symlink(ROOT / "out/v14/H22/s2/needed_pairs.parquet", SM / "input/h22/needed_pairs.parquet")
for f in ("needed_pairs_r14.parquet", "r8_px_r14new.parquet"):
    os.symlink(INP14 / f, SM / "input/h22" / f)
for n in NEW:
    os.symlink(INP14 / f"r14_pair_{n}.parquet", SM / "input/aug_pairs" / f"r14_pair_{n}.parquet")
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
    env = dict(ENV, NTL_WORK=str(work), NTL_CFG=json.dumps({**CFG_NB[tag if tag in CFG_NB else "clean"], **SMOKE, **({"h22_expect": EXPECT8} if tag == "s142" else {})}))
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
REAL_T = json.load(open(H22 / "times_clean.json"))["checks"]
REAL = pd.read_parquet(H22 / "xenc_scores_clean.parquet")
NEED14 = pd.read_parquet(INP14 / "needed_pairs_r14.parquet")
print(f"\nR8 기록: times_clean.json T4 최종 { {n: v['final'] for n, v in REAL_T['T4']['info'].items()} }, T7 {REAL_T['T7']} | xenc_scores_clean.parquet {len(REAL):,}행", flush=True)

R = {}
for tag, ftag, wname, names in (("clean", CT, "xenc_pairs7_seed42.pt", list(X14["pairs"])), ("s142", "clean", "xenc_clean_seed42.pt", ["gem", "glm", "fg53", "fgfl"])):
    rc, out, W = step(tag)
    check(rc == 0 and "== H22 TRAIN DONE ==" in out and "== H22 FAIL ==" not in out, f"{tag} 끝 표시, 실패 표시 없음")
    T = json.load(open(W / f"times_{ftag}.json"))
    check(T["seed"] == SEED and all(T["checks"][k]["ok"] for k in ("T2", "T3", "T4", "T5", "T6", "T7")), f"{tag} times json seed {T['seed']}, T2~T7 맞음")
    info = T["checks"]["T4"]["info"]
    check(list(info) == names and all(info[n] == REAL_T["T4"]["info"][n] for n in ("gem", "glm", "fg53", "fgfl"))
          and all(info[n]["final"] == X14["pairs"][n] and info[n]["struct_ok"] for n in names),
          f"{tag} T4: 쌍 {list(info)}, 네 쌍 수는 R8 기록과 같고 새 쌍 최종 짝 = r14_expect: " + ", ".join(f"{n} {v['final']}" for n, v in info.items()))
    t7 = T["checks"]["T7"]
    want7 = (X14["needed"], {n: X14["true_pairs"][n] for n in names}) if tag == "clean" else (REAL_T["T7"]["needed"], REAL_T["T7"]["true_pairs"])
    check((t7["needed"], t7["true_pairs"]) == want7 and t7["ok"] and t7["both_orders"] and t7["ids"], f"{tag} T7 {t7}")
    pat = r"학습 짝 (\d+)개 \(쌍별 (.*?)\) \| \(a, b\) 순서 비율 ([\d.]+) \| 첫 8개 \(쌍, 목표\) (\[.*?\])\s*$"
    m = re.search(pat, out, re.M)
    check(m is not None and int(m.group(1)) == 50 * len(names) and m.group(2) == ", ".join(f"{n} 50" for n in names), f"{tag} 학습 짝 쌍마다 50개 ({m and m.group(2)})")
    df = pd.read_parquet(W / f"xenc_scores_{ftag}.parquet")
    ref = NEED14 if tag == "clean" else REAL
    mm = df.merge(ref[KEY + ["id_i", "id_j"]], on=KEY, how="left", suffixes=("", "_ref"), indicator=True)
    inref = (mm["_merge"] == "both").values
    tid = pd.read_csv(ROOT / "data/name-that-llm/train.csv").id.astype(str).values
    # clean: needed 행 = needed_pairs_r14에 있는 행, 나머지는 진짜 짝(노트북 T7이 더함). id는 train 행 번호의 id
    check(len(df) == 100 and ((inref == df.needed.values).all() if tag == "clean" else inref.all()) and (df.needed | df.true_pair).all()
          and (df.id_i.values == tid[df.i.values]).all() and (df.id_j.values == tid[df.j.values]).all()
          and [c for c in df.columns if c.startswith("s_") and c != "s_s1h"] == [f"s_{n}" for n in names],
          f"{tag} smoke 순서쌍 {len(df)}개: needed 행은 {'needed_pairs_r14' if tag == 'clean' else 'R8 표'}에 있고 나머지는 진짜 짝, id = train id, 머리 열 {len(names)}개")
    ck = __import__("torch").load(W / wname, map_location="cpu", weights_only=True)
    check(ck["seed"] == SEED and list(ck["pairs"]) == names and ck["state"]["head.weight"].shape[0] == len(names) and (W / f"val_scores_{ftag}.parquet").exists()
          and (W / f"curve_{ftag}.csv").exists() and (W / f"h22_s1h_{ftag}.npz").exists(),
          f"{tag} 산출 이름(_{ftag}, {wname}), 가중치 안 seed {ck['seed']}, 쌍 {list(ck['pairs'])}, 머리 {tuple(ck['state']['head.weight'].shape)}")
    R[tag] = dict(df=df, out=out, T=T, W=W, first8=m.group(4) if m else None)

# clean만의 점검: T4c, 대리 순서쌍 점수
T, out, W = R["clean"]["T"], R["clean"]["out"], R["clean"]["W"]
c4 = T["checks"].get("T4c", {})
check(c4.get("ok") is True and c4.get("left") == 0 and c4.get("scope_rows") == 6295
      and all(c4["info"][n][k] == R8X["pairs"][n][k] for n in R8X["pairs"] for k in ("first", "dropped", "kept", "val"))
      and all(c4["info"][n] == R["s142"]["T"]["checks"]["T4c"]["info"][n] for n in ("gem", "glm", "fg53", "fgfl"))
      and c4["kept"] == R8X["total"]["kept"],
      f"T4c: 쌍별 (처음/뺀 짝/남은 짝/검증 짝)이 r14_expect.json과 같고 네 쌍은 R8 사본 실행과 같음, 남은 짝 {c4.get('kept')} (기대 {R8X['total']['kept']}), 남은 짝 중 대리 행 {c4.get('left')}")
mv = re.search(r"검증 짝\(crc32 % 20 == 0\): (.*?) \| 합 (\d+) / (\d+) -> 학습 짝 (\d+)", out)
check(mv is not None and (int(mv.group(2)), int(mv.group(3)), int(mv.group(4))) == (R8X["total"]["val"], R8X["total"]["kept"], R8X["total"]["train"]),
      f"clean 검증 짝 / 남은 짝 / 학습 짝 = {mv and mv.groups()[1:]} (기대 {R8X['total']['val']} / {R8X['total']['kept']} / {R8X['total']['train']})")
s1 = np.load(R["clean"]["W"] / f"h22_s1h_{CT}.npz")
s0 = np.load(R["s142"]["W"] / "h22_s1h_clean.npz")
k1 = {(int(i), int(j)): r for r, (i, j) in enumerate(zip(s1["i"], s1["j"]))}
com = [(r, k1[(int(i), int(j))]) for r, (i, j) in enumerate(zip(s0["i"], s0["j"])) if (int(i), int(j)) in k1]
d0 = float(np.abs(s0["s"][[a for a, _ in com]] - s1["s"][[b for _, b in com]][:, :4]).max()) if com else np.inf
check(len(com) > 0 and d0 <= 1e-5, f"같은 (i, j) {len(com)}개에서 학습 전 점수: R14 머리 앞 넷 = R8 사본 머리 넷, 최대 차이 {d0:g} (머리 초기값·순전파가 같음)")
print(f"  학습 짝 첫 8개: R14 {R['clean']['first8']} / R8 사본 {R['s142']['first8']}", flush=True)
check("== R8 PX DONE == ['h41', 'r14new', 'r7']" in out and "R8 PX FAILED" not in out, "clean 대리 순서쌍 점수 끝 표시(목록 셋: h41, r14new, r7), 실패 표시 없음")
SC = [f"s_{n}" for n in X14["pairs"]]
PXS = {}
for nm in ("h41", "r7", "r14new"):
    LIST = pd.read_parquet((INP14 if nm == "r14new" else INP) / f"r8_px_{nm}.parquet")
    px = pd.read_parquet(W / f"r8_pxs_{nm}.parquet") if (W / f"r8_pxs_{nm}.parquet").exists() else pd.DataFrame(columns=["id_i", "id_j"] + SC)
    kp = set(zip(px.id_i, px.id_j))
    check(len(px) == len(LIST) > 0 and kp == set(zip(LIST.id_i, LIST.id_j)) and all((j, i) in kp for i, j in kp)
          and list(px.columns) == ["id_i", "id_j"] + SC and bool(np.isfinite(px[SC].values.astype(float)).all()),
          f"r8_pxs_{nm}.parquet {len(px)}행 = 목록 {len(LIST)}행(두 순서 모두), 열 {list(px.columns)}, 값 유한")
    check(T.get("r8_px", {}).get(nm, {}).get("pairs") == len(LIST) and "r8_px_failed" not in T, f"times json r8_px[{nm}] {T.get('r8_px', {}).get(nm)}")
    PXS[nm] = (LIST, px)
check(not (set(zip(PXS["h41"][0].id_i, PXS["h41"][0].id_j)) & set(zip(PXS["r7"][0].id_i, PXS["r7"][0].id_j))), "목록 h41과 r7에 겹치는 순서쌍 없음")
check(not (set(zip(PXS["r14new"][0].id_i, PXS["r14new"][0].id_j)) & (set(zip(PXS["h41"][0].id_i, PXS["h41"][0].id_j)) | set(zip(PXS["r7"][0].id_i, PXS["r7"][0].id_j)))), "목록 r14new는 R8 목록과 겹치지 않음")

# PX: 추론만 실행(vm_px.py). r7 목록을 다른 이름으로 하나 더 두고, 저장된 가중치로 다시 계산한 값이 학습 실행의 값과 같은지
LIST, px = PXS["r14new"]
os.symlink(INP14 / "r8_px_r14new.parquet", SM / "input/h22/r8_px_again.parquet")
rc, out2, _ = step("px", [sys.executable, "-I", str(HERE / "colab/vm_px.py"), str(NB["clean"])], W)
check(rc == 0 and "== R8 PX DONE == ['again', 'h41', 'r14new', 'r7']" in out2 and "== R8 PX FAIL ==" not in out2 and "h41: r8_pxs_h41.parquet이 이미 있어 건너뜁니다" in out2
      and "r7: r8_pxs_r7.parquet이 이미 있어 건너뜁니다" in out2 and "seed 42" in out2, "vm_px.py 끝 표시, 이미 있는 h41·r7은 건너뜀, 가중치 seed 42")
ag = pd.read_parquet(W / "r8_pxs_again.parquet") if (W / "r8_pxs_again.parquet").exists() else None
dmax = float(np.abs(ag.set_index(["id_i", "id_j"]).loc[list(zip(px.id_i, px.id_j))].values - px[SC].values).max()) if ag is not None and len(px) else np.inf
check(dmax <= 1e-5, f"추론만 실행(저장된 가중치를 새로 읽음)의 점수 = 학습 실행의 점수(r14new 목록 {len(LIST)}개), 최대 차이 {dmax:.2e} (≤ 1e-5)")
tp = json.load(open(W / "times_px.json")) if (W / "times_px.json").exists() else {}
check(tp.get("r8_px", {}).get("again", {}).get("pairs") == len(LIST), f"times_px.json {tp.get('r8_px')}")

print(f"\n점검 {sum(ok)}/{len(ok)} 맞음, {time.time() - T0:.0f}초", flush=True)
print("== R14 SMOKE 끝 ==" if all(ok) else "== R14 SMOKE 실패 ==", flush=True)
sys.exit(0 if all(ok) else 1)
