"""재는 일 v15-R13 실행 사본(2 epoch)의 동작 점검 (CPU, design.md 6장). (analysis_v15/R11_xenc_clean_s142/smoke_cpu.py를 복사해 앞부분(작은 가중치, 입력 링크)은 그대로 두고
실행 셋을 바꿨습니다: FULL = 끊김 없는 2 epoch, STOP = epoch 경계에서 멈춤(h22_force_epoch_stop), RESUME = STOP의 작업 폴더에서 이어 하기.
RESUME의 학습 끝 점수가 FULL과 같아야 합니다(≤ 1e-5). 아래는 R11 설명 원문입니다.)
원 설명:

작은 무작위 DeBERTa(out/v11/H4/smoke/tiny_base, 읽기만)와 그 구조로 만든 작은 'Stage 1b 가중치'로 실행 사본의 셀을 그대로 exec합니다
(Colab 준비 셀은 /content가 없어 건너뜀. NTL_CFG는 실행 사본의 Colab 준비 셀에 적힌 값을 읽어 그대로 넣습니다).
짝 파일·3자 짝·low 목록·needed_pairs·대리 sha1 목록·대리 본문·순서쌍 목록(R8이 만든 out/v15/R8/inputs/)은 진짜(읽기만). 쌍마다 학습 짝 50개(13스텝), 추론 순서쌍 100개, 검증 짝 40개.
  - CLEAN: out/v15/R11/run/clean_s142.ipynb (seed 142, 대리 행이 든 짝을 뺌)
  - S142 : out/v14/H22/run/s142.ipynb (H22 실행 사본, 읽기만) -> 같은 작은 가중치로 돌려 "바꾸지 않은 것"이 같은지 봅니다
  - PX   : colab/vm_px.py (추론만) -> CLEAN이 저장한 가중치로 같은 순서쌍을 다시 계산
사용: out/v11/H4/smoke/venv/bin/python -I analysis_v15/R11_xenc_clean_s142/smoke_cpu.py   (run_smoke.sh가 로그를 남김)
"""
import ast, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SM = ROOT / "out/v15/R13/smoke"
SEED, CT = 42, "clean_ep2"   # v15-R13
NB = {"clean": ROOT / f"out/v15/R13/run/{CT}.ipynb"}
R8_NB = ROOT / "out/v15/R8/run/clean.ipynb"   # 읽기만 (seed·꼬리표 두 줄만 다른지 봄)
REPO_NB = ROOT / "name_that_llm_v14_H22.ipynb"
R8C = ROOT / "out/v15/R8/clean"   # R8 clean seed 42 기록 (읽기만)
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


# 0. 실행 사본 NTL_CFG
cb = nb_cells(NB["clean"])
CFG_NB = {"clean": json.loads(re.search(r"NTL_CFG='(\{.*\})'", "\n".join(cb)).group(1))}
R8CFG = json.loads(re.search(r"NTL_CFG='(\{.*\})'", "\n".join(nb_cells(R8_NB))).group(1))
R8X = json.loads((HERE / "r8_expect.json").read_text(encoding="utf-8"))
print(f"  clean_ep2 NTL_CFG: {CFG_NB['clean']}", flush=True)
dk = {k: (R8CFG.get(k), CFG_NB["clean"].get(k)) for k in set(R8CFG) | set(CFG_NB["clean"]) if R8CFG.get(k) != CFG_NB["clean"].get(k)}
check(dk == {"h22_epochs": (None, 2), "h22_curve_points": (None, 20)} and CFG_NB["clean"]["h22_seed"] == SEED, f"NTL_CFG가 R8 clean과 다른 키는 h22_epochs·h22_curve_points뿐: {dk}")

assert SM.parent.name == "R13" and SM.name == "smoke"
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


def step(tag, work, extra=None):
    work.mkdir(parents=True, exist_ok=True)
    env = dict(ENV, NTL_WORK=str(work), NTL_CFG=json.dumps({**CFG_NB["clean"], **SMOKE, **(extra or {})}))
    cmd = [sys.executable, "-I", __file__, "--child", str(NB["clean"])]
    print(f"\n######## {tag}: NTL_WORK {work.name} 추가 {extra}", flush=True)
    t = time.time()
    r = subprocess.run(cmd, env=env, cwd=str(work), capture_output=True, text=True)
    out = r.stdout + r.stderr
    print("\n".join(l for l in out.splitlines() if not re.search(r"Warning|warnings.warn|Loading weights|^\s*$", l)), flush=True)
    print(f"######## {tag} 끝: 종료 코드 {r.returncode}, {time.time() - t:.0f}초", flush=True)
    return r.returncode, out


KEY = ["i", "j", "pair"]
SAME = ["id_i", "id_j", "needed", "true_pair"]
SC = ["s", "s_gem", "s_glm", "s_fg53", "s_fgfl"]
REAL_T = json.load(open(R8C / "times_clean.json"))["checks"]
REAL = pd.read_parquet(R8C / "xenc_scores_clean.parquet")
F = dict(scores=f"xenc_scores_{CT}.parquet", val=f"val_scores_{CT}.parquet", curve=f"curve_{CT}.csv", times=f"times_{CT}.json", s1h=f"h22_s1h_{CT}.npz",
         w=f"xenc_clean_ep2_seed{SEED}.pt", w1=f"xenc_clean_ep2e1_seed{SEED}.pt", res=f"xenc_clean_ep2resume_seed{SEED}.pt",
         e1=f"xenc_scores_{CT}_e1.parquet", v1=f"val_scores_{CT}_e1.parquet")
WF, WR = SM / "work_full", SM / "work_resume"

# FULL: 끊김 없는 2 epoch
rc, out = step("FULL", WF)
check(rc == 0 and "== H22 TRAIN DONE ==" in out and "== H22 FAIL ==" not in out and "== H22 EPOCH1 DONE ==" in out, "FULL 끝 표시, epoch 1 끝 표시, 실패 표시 없음")
T = json.load(open(WF / F["times"]))
check(T["seed"] == SEED and all(T["checks"][k]["ok"] for k in ("T2", "T3", "T4", "T4c", "T5", "T6", "T7")), "FULL times json seed 42, T2~T7·T4c 맞음")
check(T["checks"]["T4"]["info"] == REAL_T["T4"]["info"] and T["checks"]["T7"] == REAL_T["T7"]
      and all(T["checks"]["T4c"]["info"][n][k] == R8X["pairs"][n][k] for n in R8X["pairs"] for k in ("first", "dropped", "kept", "val")),
      "FULL T4·T7이 R8 clean 실행 기록과 같고 T4c 쌍별 수 = r8_expect.json")
tr = T.get("train", {})
spe = T.get("epoch1", {}).get("step")
check(spe is not None and tr.get("steps") == tr.get("n_steps") == 2 * spe and tr.get("warmup") == max(1, int(tr["n_steps"] * 0.1)),
      f"스텝: epoch 1 끝 {spe}, 전체 {tr.get('steps')} / {tr.get('n_steps')} (= 2 × {spe}), warmup {tr.get('warmup')} (전체의 10%)")
m = re.findall(r"epoch (\d)/2 시작: 스텝 (\d+), 첫 짝 번호 (\[.*?\])", out)
check(len(m) == 2 and m[0][:2] == ("1", "0") and m[0][2] == "[0, 1, 2, 3]" and m[1][:2] == ("2", str(spe)) and m[1][2] != "[0, 1, 2, 3]",
      f"epoch 1은 원 순서, epoch 2는 다시 섞음: {m}")
cv = pd.read_csv(WF / F["curve"])
cs = sorted(set(cv.step))
check(cs[0] == 0 and cs[-1] == tr.get("n_steps") and spe in cs and len(cs) >= 6, f"FULL 곡선 스텝 {cs} (0, epoch 1 끝 {spe}, 끝 포함)")
df = pd.read_parquet(WF / F["scores"])
e1 = pd.read_parquet(WF / F["e1"])
mm = df.merge(REAL[KEY + SAME + ["s_s1h"]], on=KEY, how="left", suffixes=("", "_r8"), indicator=True)
check(len(df) == len(e1) == 100 and (mm["_merge"] == "both").all() and all((mm[c].values == mm[c + "_r8"].values).all() for c in SAME)
      and all((df[c].values == e1[c].values).all() for c in KEY + SAME + ["s_s1h"]),
      f"OOF 순서쌍 {len(df)}개(2 epoch)·{len(e1)}개(1 epoch)가 R8 clean 표에 있고 id·needed·true_pair가 같음, 두 표의 키·s_s1h 같음")
d1 = float(np.abs(df.s.values - e1.s.values).max())
check(d1 > 0, f"1 epoch 끝 점수와 2 epoch 끝 점수가 다름 (최대 차이 {d1:.4f})")
for nm in ("h41", "r7"):
    L = pd.read_parquet(INP / f"r8_px_{nm}.parquet")
    for pre_ in ("r8_pxs_", "r8_pxs_e1_"):
        p = WF / f"{pre_}{nm}.parquet"
        px = pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=["id_i", "id_j"])
        check(len(px) == len(L) and set(zip(px.id_i, px.id_j)) == set(zip(L.id_i, L.id_j)) and np.isfinite(px.filter(like="s_").values.astype(float)).all(),
              f"{p.name} {len(px)}행 = 목록 {len(L)}행, 값 유한")
ck = __import__("torch").load(WF / F["w"], map_location="cpu", weights_only=True)
ck1 = __import__("torch").load(WF / F["w1"], map_location="cpu", weights_only=True)
check(ck["seed"] == SEED == ck1["seed"] and (WF / F["res"]).exists() and (WF / F["v1"]).exists() and T["epoch1"]["guard"]["go"] is True
      and set(T["epoch1"]["md5"]) == {F["e1"], F["v1"], F["w1"]}, f"FULL 산출 이름 {sorted(F.values())}, 가중치 안 seed {ck['seed']}, 시간 점검 go True")

# STOP: epoch 경계에서 멈춤 -> RESUME: 같은 작업 폴더에서 이어 하기
rc, out_s = step("STOP", WR, {"h22_force_epoch_stop": True})
check(rc != 0 and "== H22 FAIL ==" in out_s and "epoch 경계 멈춤" in out_s and "== H22 TRAIN DONE ==" not in out_s
      and (WR / F["res"]).exists() and (WR / F["e1"]).exists() and not (WR / F["w"]).exists(), "STOP: epoch 경계 멈춤 실패 표시, 1 epoch 산출·이어 하기 파일은 있고 학습 끝 가중치는 없음")
es = pd.read_parquet(WR / F["e1"])
check(float(np.abs(es[SC].values - e1[SC].values).max()) == 0.0, "STOP의 1 epoch 점수 = FULL의 1 epoch 점수 (최대 차이 0)")
n_curve_stop = len(pd.read_csv(WR / F["curve"]))
rc, out_r = step("RESUME", WR)
check(rc == 0 and "== H22 TRAIN DONE ==" in out_r and "이어 하기:" in out_r and "학습 전 s: 부분 파일" in out_r and "== H22 EPOCH1 DONE ==" not in out_r,
      "RESUME: 이어 하기 줄, 학습 전 점수는 파일에서 읽음, epoch 1은 다시 하지 않음, 끝 표시")
dr = pd.read_parquet(WR / F["scores"])
dmax = float(np.abs(dr[SC].values - df[SC].values).max())
check(dmax <= 1e-5, f"RESUME의 학습 끝 점수 = FULL의 학습 끝 점수, 최대 차이 {dmax:.2e} (≤ 1e-5)")
cr = pd.read_csv(WR / F["curve"])
check(len(cr) == len(cv) and n_curve_stop < len(cr) and float(np.abs(cr.val_acc.values - cv.val_acc.values).max()) <= 1e-4,
      f"RESUME 곡선은 STOP 곡선({n_curve_stop}줄)에 이어 써서 FULL과 같은 {len(cr)}줄, val_acc 최대 차이 {float(np.abs(cr.val_acc.values - cv.val_acc.values).max()):.1e}")
TR_ = json.load(open(WR / F["times"])).get("train", {})
check(TR_.get("steps") == tr.get("steps") and TR_.get("resumed", {}).get("step") == spe, f"RESUME times: 스텝 {TR_.get('steps')}, 이어 한 곳 {TR_.get('resumed')}")

print(f"\n점검 {sum(ok)}/{len(ok)} 맞음, {time.time() - T0:.0f}초", flush=True)
print("== R13 SMOKE 끝 ==" if all(ok) else "== R13 SMOKE 실패 ==", flush=True)
sys.exit(0 if all(ok) else 1)
