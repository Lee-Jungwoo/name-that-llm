"""실험 14-H14 학습 노트북·Kaggle 실행 사본의 동작 점검 (CPU, 작은 무작위 Qwen3). 숫자는 의미 없고 코드 경로·형식만 봅니다.
(analysis_v14/H12_lora_s1b_clean/smoke_cpu.py를 본떠 새로 씀)

- 모델: 무작위 작은 Qwen3(18층, hidden 32). 토크나이저는 로컬 캐시의 Qwen2.5-Coder-0.5B(Qwen 계열 BPE). max_len 96.
- v9 Stage 1 가중치: 그 작은 모델의 학습 파라미터로 만든 가짜 ntl_lora_v9_stage1.pt (입력 폴더 lora_v9/).
- 짝 데이터: out/v14/H14/pairs/ (h14_data.py 결과). 없으면 h14_data.build로 smoke 폴더에 만듭니다.
단계:
  T5   자식 프로세스 셋에서 학습 노트북 셀(설정·데이터·fold·LoRA 정의)만 실행하고, fold 0 학습 행 앞 64개로 Stage 2(배치 4 × 누적 2, 16스텝)를 돌려
       검증 행 앞 40개의 로짓을 비교합니다: v12-H4 노트북 = v14-H14 노트북(lora_pair_con=False, 군 실행 기록 켬)이어야 하고,
       lora_pair_con=True는 달라야 합니다. 그리고 forward(return_feats) 로짓 = 보통 forward, predict_logits_feats 로짓 = predict_logits,
       L_con 단위 점검(네 특징이 같으면 log 3, 손으로 계산한 예와 1e-6 안, 맞힌 앵커 수).
  A    P0 실행 사본, NTL_STOP_AT = 1      -> Stage 1 기록 뒤 C0_42 첫 갱신 경계에서 멈춤 ("== H14 STOP ==", 결과 없음)
  B    P0 실행 사본, 이어서 끝까지          -> 4개 군 fold 0 (540스텝, H14는 사각 묶음 1,080개), 점검 줄 T1~T4·T6·T8, 파일 형식, 끝 표시
  C    같은 폴더 다시                      -> 모두 건너뜀, 끝 표시
  D    H14_42 결과 npz만 지우고 다시        -> 저장된 가중치로 예측만, 로짓·특징이 B와 같음
  E    새 폴더 + 입력에 B 산출             -> 맨 앞 셀이 복사해 이어 하기, 학습 없이 끝 표시
  F    짝 파일 없음                        -> "== H14 FAIL =="
  G    본 단계 꼴(H14_42 fold 1 + full, 시간 예산 짧게) -> fold 1 결과(E-ext 없음), full test 로짓, "== H14 TRAIN DONE a =="
사용: OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 out/v11/H4/smoke/venv/bin/python -I -W ignore analysis_v14/H14_pair_supcon/smoke_cpu.py
"""
import glob, json, math, os, re, shutil, subprocess, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SM = ROOT / "out/v14/H14/smoke"
SMOKE = {"force_lora": True, "max_len": 96}
KNB = HERE / "kernel_p0/ntl-v14h14-p0.ipynb"
TRAIN_NB = ROOT / "name_that_llm_v14_H14.ipynb"
V12_NB = ROOT / "name_that_llm_v12_H4.ipynb"
T5_CELLS = ("import gc, glob, json", "COMP = locate_competition_dir()", "cv_folds = list(", "import torch")


def child():
    mode, nb_path = sys.argv[1:3]
    import builtins
    nb = json.load(open(nb_path, encoding="utf-8"))
    g = {"__name__": "__main__", "__builtins__": builtins}
    codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    if mode == "t5":
        codes = [s for s in codes if s.startswith(T5_CELLS)]
        assert len(codes) == 4, len(codes)
    for i, src in enumerate(codes):
        try:
            exec(compile(src, f"<cell {i}>", "exec"), g)
        except SystemExit as e:
            print(f"자식 SystemExit (cell {i}): {e}", flush=True)
            sys.exit(3)
        except BaseException as e:  # expq가 'Traceback' 문자열을 실패로 보므로 바꿔 찍음
            tb = traceback.format_exc().replace("Traceback (most recent call last)", "TB (most recent call last)")
            print("".join("TB| " + l + "\n" for l in tb.splitlines()[-14:]), flush=True)
            print(f"자식 예외 (cell {i}): {type(e).__name__}: {e}", flush=True)
            sys.exit(4)
        if mode == "run" and i == 0 and os.environ.get("SMOKE_CFG"):  # 실행 사본 맨 앞 셀이 넣은 NTL_CFG에 점검용 덮어쓰기
            os.environ["NTL_CFG"] = json.dumps({**json.loads(os.environ["NTL_CFG"]), **json.loads(os.environ["SMOKE_CFG"])})
            print("점검용 NTL_CFG:", os.environ["NTL_CFG"], flush=True)
        if mode == "init" and src.startswith("import torch"):
            import torch
            m, _ = g["build_classifier"](os.environ["NTL_BASE_MODEL"], g["pick_device"]())
            out = Path(os.environ["NTL_INPUT"]) / "lora_v9/ntl_lora_v9_stage1.pt"
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": g["trainable_state"](m), "cfg": dict(g["CFG"]), "labels": g["LABELS"]}, out)
            print("가짜 v9 Stage 1 가중치:", out, flush=True)
            sys.exit(0)
    if mode == "t5":
        t5_child(g)
    sys.exit(0)


def t5_child(g):
    import numpy as np
    import torch
    out = Path(os.environ["T5_OUT"])
    dev = g["pick_device"]()
    torch.manual_seed(0)
    model, tok = g["build_classifier"](os.environ["NTL_BASE_MODEL"], dev)
    g["load_lora"](model, Path(os.environ["NTL_INPUT"]) / "lora_v9/ntl_lora_v9_stage1.pt")
    a, b = g["cv_folds"][0]
    tr, va = a[:64], b[:40]
    texts = g["train"].text.values
    g["train_stage"](model, tok, dev, texts[tr].tolist(), g["y"][tr], 2, 5e-5, 1.0, "stage2-fold0")
    lg = g["predict_logits"](model, tok, dev, texts[va])
    np.save(out / "logits.npy", lg)
    res = {}
    if "predict_logits_feats" in g:
        lg2, ft = g["predict_logits_feats"](model, tok, dev, texts[va])
        res["feats_logits_equal"] = bool(np.array_equal(lg, lg2))
        res["feats_shape"], res["feats_dtype"] = list(ft.shape), str(ft.dtype)
        ids, mask, pool = g["collate"](*g["tokenize_all"](tok, texts[va[:4]]), list(range(4)), tok.pad_token_id, dev)
        with torch.no_grad():
            z0 = model(ids, mask, pool)
            z1, f1 = model(ids, mask, pool, return_feats=True)
        res["forward_equal"] = bool(torch.equal(z0, z1))
        res["feat_dim"] = int(f1.shape[1])
        F = torch.nn.functional
        v = torch.randn(1, 50).repeat(4, 1)
        l_eq, c_eq = g["pair_con_loss"](v, 0.1)
        res["equal_feats_loss"], res["log3"] = float(l_eq), math.log(3)
        torch.manual_seed(1)
        f = torch.randn(4, 8, dtype=torch.float64)
        l_h, c_h = g["pair_con_loss"](f, 0.1)
        u = (f / f.norm(dim=1, keepdim=True)).numpy()
        c = u @ u.T / 0.1
        pos = [2, 3, 0, 1]
        man = np.mean([-(c[i, pos[i]] - np.log(sum(np.exp(c[i, o]) for o in range(4) if o != i))) for i in range(4)])
        man_cor = sum(int(max((o for o in range(4) if o != i), key=lambda o: c[i, o]) == pos[i]) for i in range(4))
        res["hand_loss"], res["hand_manual"], res["hand_cor"], res["hand_manual_cor"] = float(l_h), float(man), int(c_h), int(man_cor)
        # 만든 특징: 같은 라벨끼리 같은 방향이면 손실이 작고 4개 다 맞힘
        sA, sB = torch.randn(16), torch.randn(16)
        l_s, c_s = g["pair_con_loss"](torch.stack([sA, sB, sA, sB]) + 1e-3 * torch.randn(4, 16), 0.1)
        res["style_loss"], res["style_cor"] = float(l_s), int(c_s)
        res["info"] = {k: {kk: vv for kk, vv in v_.items() if kk not in ("curve", "sq_per_step")} for k, v_ in g["H14_INFO"].items()}
        res["curve"] = {k: v_.get("curve") for k, v_ in g["H14_INFO"].items()}
    json.dump(res, open(out / "res.json", "w"), indent=1, default=str)
    print("T5 자식 결과:", json.dumps({k: v for k, v in res.items() if k != "curve"}, default=str), flush=True)


if len(sys.argv) > 1:
    child()

T0 = time.time()
ok = []


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3Model

shutil.rmtree(SM, ignore_errors=True)  # 이 점검이 만드는 임시 폴더만 지움
INP, MODEL = SM / "input", SM / "tiny_qwen3"
(INP / "competitions/name-that-llm").mkdir(parents=True)
for f in ("train.csv", "test.csv", "sample_submission.parquet"):
    os.symlink(ROOT / "data/name-that-llm" / f, INP / "competitions/name-that-llm" / f)
PAIRS = ROOT / "out/v14/H14/pairs"
(INP / "pairs").mkdir()
if not (PAIRS / "pairs_train.parquet").exists():
    sys.path.insert(0, str(HERE))
    import h14_data
    h14_data.build(INP / "pairs", verbose=False)
    print("짝 데이터: out/v14/H14/pairs가 없어 smoke 폴더에 만들었습니다.", flush=True)
else:
    for f in ("pairs_train.parquet", "pairs_heldout.parquet", "eext_squares.json"):
        os.symlink(PAIRS / f, INP / "pairs" / f)
    print("짝 데이터:", PAIRS, flush=True)

tok_dir = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-0.5B-Instruct/snapshots/*/"))[0]
tok = AutoTokenizer.from_pretrained(tok_dir)
torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=18, num_attention_heads=2,
                  num_key_value_heads=1, head_dim=16, max_position_embeddings=1024)
Qwen3Model(cfg).save_pretrained(MODEL)
tok.save_pretrained(MODEL)
print("가짜 모델:", MODEL, flush=True)

ENV = dict(os.environ, NTL_INPUT=str(INP), NTL_BASE_MODEL=str(MODEL), PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
for k in ("NTL_STOP_AT", "NTL_CFG", "NTL_WORK", "SMOKE_CFG"):
    ENV.pop(k, None)


def run_child(name, mode, nb, work, env_extra=None):
    w = SM / "work" / work
    w.mkdir(parents=True, exist_ok=True)
    env = dict(ENV, NTL_WORK=str(w), **(env_extra or {}))
    print(f"\n######## {name}: {Path(nb).name} | 실행 폴더 {w}" + "".join(f" | {k} {v}" for k, v in (env_extra or {}).items()), flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, "-I", "-W", "ignore", __file__, mode, str(nb)], env=env, cwd=str(w), capture_output=True, text=True)
    out = r.stdout + r.stderr
    keep = [l for l in out.splitlines() if not re.search(r"Warning|warnings.warn|Loading weights|^\s*$", l)]
    print("\n".join(keep).replace("Traceback (most recent call last)", "TB (most recent call last)"), flush=True)
    print(f"######## {name} 끝: 종료 코드 {r.returncode}, {time.time() - t:.0f}초", flush=True)
    return r.returncode, out, w


def run_kernel(name, work, smoke_cfg=None, env_extra=None):
    return run_child(name, "run", KNB, work, dict(env_extra or {}, SMOKE_CFG=json.dumps({**SMOKE, **(smoke_cfg or {})})))


rc, out, _ = run_child("init (가짜 v9 Stage 1 가중치)", "init", TRAIN_NB, "init", {"NTL_CFG": json.dumps(SMOKE)})
check(rc == 0 and (INP / "lora_v9/ntl_lora_v9_stage1.pt").exists(), "가짜 v9 Stage 1 가중치")

# ---------------- T5
GROUP_DUMMY = [{"name": "C0_42", "seed": 42, "pair_con": False, "folds": [0]}]
t5 = {}
for nm, nb, extra in (("v12H4", V12_NB, {}),
                      ("H14_off", TRAIN_NB, {"lora_pair_con": False, "lora_h14_groups": GROUP_DUMMY}),
                      ("H14_on", TRAIN_NB, {"lora_pair_con": True, "lora_pair_file": str(INP / "pairs/pairs_train.parquet")})):
    o = SM / "t5" / nm
    o.mkdir(parents=True, exist_ok=True)
    rc, out, _ = run_child(f"T5 {nm}", "t5", nb, f"t5_{nm}", {"NTL_CFG": json.dumps({**SMOKE, "batch_size": 4, "grad_accum": 2, **extra}), "T5_OUT": str(o)})
    check(rc == 0 and (o / "logits.npy").exists(), f"T5 {nm} 자식 실행")
    t5[nm] = (np.load(o / "logits.npy") if (o / "logits.npy").exists() else None,
              json.load(open(o / "res.json")) if (o / "res.json").exists() else {}, out)
lv, loff, lon = t5["v12H4"][0], t5["H14_off"][0], t5["H14_on"][0]
check(lv is not None and loff is not None and np.array_equal(lv, loff),
      f"T5 lora_pair_con=False(군 실행 기록 켬) 로짓 = v12-H4 노트북 로짓 (정확히 같음, 최대 차 {np.abs(lv - loff).max() if lv is not None and loff is not None else None})")
check(lon is not None and lv is not None and not np.array_equal(lv, lon), f"T5 lora_pair_con=True 로짓은 다름 (최대 차 {np.abs(lv - lon).max() if lon is not None else None})")
for nm in ("H14_off", "H14_on"):
    r = t5[nm][1]
    check(r.get("forward_equal") and r.get("feats_logits_equal") and r.get("feats_shape") == [40, 32 * 7] and r.get("feats_dtype") == "float16",
          f"T5 {nm} forward(return_feats) 로짓 = 보통 forward, predict_logits_feats 로짓 = predict_logits, 특징 {r.get('feats_shape')} {r.get('feats_dtype')}")
r = t5["H14_on"][1]
check(abs(r.get("equal_feats_loss", 0) - math.log(3)) < 1e-6, f"T5 L_con 네 특징이 같으면 앵커마다 log 3: {r.get('equal_feats_loss')} vs {math.log(3)}")
check(abs(r.get("hand_loss", 0) - r.get("hand_manual", 1)) < 1e-6 and r.get("hand_cor") == r.get("hand_manual_cor"),
      f"T5 L_con 손으로 만든 예: {r.get('hand_loss')} vs 손 계산 {r.get('hand_manual')} (1e-6 안), 맞힌 앵커 {r.get('hand_cor')} = {r.get('hand_manual_cor')}")
check(r.get("style_cor") == 4 and r.get("style_loss", 9) < 0.01, f"T5 같은 라벨 특징이 같으면 손실 {r.get('style_loss')} ≈ 0, 4개 다 맞힘 ({r.get('style_cor')})")
inf_on = r.get("info", {}).get("stage2-fold0", {})
check(inf_on.get("n_steps") == 16 and inf_on.get("squares") == 32 and inf_on.get("steps_done") == 16 and inf_on.get("status") == "done"
      and sum(inf_on.get("sq_meta", {}).get("squares_by_kind", {}).values()) == 32,
      f"T5 H14_on 기록: 스텝 {inf_on.get('steps_done')}/{inf_on.get('n_steps')}, 사각 묶음 {inf_on.get('squares')} (기대 32), 종류별 {inf_on.get('sq_meta')}")
cv = r.get("curve", {}).get("stage2-fold0") or []
check(len(cv) == 1 and cv[0]["step"] == 16 and cv[0]["con_ema"] is not None and 0 <= cv[0]["sq_acc_recent"] <= 1,
      f"T5 H14_on 기록 줄 (스텝 16에서 한 번): {cv}")
inf_off = t5["H14_off"][1].get("info", {}).get("stage2-fold0", {})
check(inf_off.get("squares") == 0 and inf_off.get("pair_con") is False and inf_off.get("steps_done") == 16
      and inf_off.get("batch_hash") == inf_on.get("batch_hash"), f"T5 H14_off 기록: 사각 묶음 0, 배치 순서 해시 = H14_on ({inf_off.get('batch_hash')})")
check("[stage2-fold0] 행 64개 | 스텝 16 | warmup 1" in t5["H14_on"][2] and "사각 묶음 순서: seed 14042" in t5["H14_on"][2],
      "T5 H14_on 시작 줄 (행 64, 스텝 16, warmup 1), 사각 묶음 순서 seed 14042")

if os.environ.get("SMOKE_ONLY") == "t5":  # 개발 중 빠른 점검용 (expq 실행에서는 쓰지 않음)
    print(f"\nsmoke(T5만) {'통과' if all(ok) else '실패'}: 점검 {sum(ok)}/{len(ok)} | {(time.time() - T0) / 60:.1f}분", flush=True)
    sys.exit(0 if all(ok) else 1)

# ---------------- P0 실행 사본
v4 =np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
f0 = np.where(v4["fold"] == 0)[0]
eq = json.load(open(INP / "pairs/eext_squares.json"))
NE = len(eq["eext_rows"])
GROUPS = ["C0_42", "H14_42", "C0_43", "H14_43"]

rc, outA, W = run_kernel("A (P0, NTL_STOP_AT = 1)", "p0", env_extra={"NTL_STOP_AT": "1"})
check(rc == 3 and "== H14 STOP ==" in outA and "NTL_STOP_AT 도달, 0/540 스텝에서 멈춤" in outA and (W / "h14_stage1_fold0.npz").exists()
      and not list(W.glob("h14_C0_42*")) and not list(W.glob("*.pt")), "A 멈춤 표시, Stage 1 기록만 있음, C0_42 저장 안 함")
check(re.search(r"T1 StratifiedGroupKFold가 Kaggle 커널 분할과 같은가: \w+", outA) is not None and "T1 fold 0 행 수: 540 (기대 540)" in outA
      and "프롬프트 그룹 KFold BA: 0.3145" in outA, "A T1 줄 (바꾼 뒤 fold 0 540행, KFold BA 0.3145 = Kaggle 분할)")
check(re.search(r"T2 Stage 1 가중치 .*ntl_lora_v9_stage1\.pt md5 [0-9a-f]{32} \(기대 8dc7e64718c355674cf5af37126e1fa7", outA) is not None
      and re.search(r"T2 Stage 1만 fold 0 BA [\d.]+ \(기대 0\.5611 ± 0\.003 -> ", outA) is not None, "A T2 md5·Stage 1 fold 0 BA 줄")
check(f"E-ext " in outA and f"고유 행 {NE:,}개, 고정 사각 묶음 600개" in outA, f"A E-ext 줄 (고유 행 {NE}, 사각 묶음 600)")

rc, outB, W = run_kernel("B (P0, 이어서 끝까지)", "p0")
check(rc == 0 and "== H14 TRAIN DONE p0 ==" in outB and "== H14 FAIL ==" not in outB, "B 끝 표시")
check(all(f"== H14 군 {g}" in outB for g in GROUPS) and outB.index("== H14 군 C0_42") < outB.index("== H14 군 H14_42")
      < outB.index("== H14 군 C0_43") < outB.index("== H14 군 H14_43"), "B 군 순서 C0_42 → H14_42 → C0_43 → H14_43")
check(outB.count("[stage2-fold0] 행 2,159개 | 스텝 540 | warmup 27") == 4, "B 시작 줄 4번 (fold 0 학습 2,159행, 540스텝, warmup 27)")
t3 = re.findall(r"T3 (\w+_fold0): 스텝 540/540, 비정상 손실로 건너뜀 0회, 사각 묶음 (\d+)개\(기대 (\d+)\), L_con 건너뜀 0회, fp16 overflow \d+회, 상태 done -> 맞음", outB)
check(sorted(t3) == sorted([("C0_42_fold0", "0", "0"), ("H14_42_fold0", "1080", "1080"), ("C0_43_fold0", "0", "0"), ("H14_43_fold0", "1080", "1080")]),
      f"B T3 줄 4개 맞음 {t3}")
t4 = re.findall(r"T4 (H14_4\d_fold0): 첫 epoch CE 배치 순서 해시 C0 (\w+) / H14 (\w+) -> 같음", outB)
check(len(t4) == 2 and t4[0][1] != t4[1][1], f"B T4 같은 시드끼리 같음, 시드끼리 다름 {t4}")
check(len(re.findall(r"T8 H14_4\d_fold0: 학습 시간 H14 [\d.]+분 / C0 [\d.]+분 = [\d.]+배 \(기준 ≤ 2\.5\) -> ", outB)) == 2, "B T8 줄 2개")
check(len(re.findall(r"T6 C0_4\d_fold0 LoRA BA [\d.]+ vs (V11 0\.5870|S43 0\.5759) ± 0\.02 -> ", outB)) == 2, "B T6 줄 2개")
check(outB.count("사각 묶음 순서: seed 14042") == 1 and outB.count("사각 묶음 순서: seed 14043") == 1, "B 사각 묶음 순서 seed 14042, 14043")
info = json.load(open(W / "h14_info.json"))
for g in GROUPS:
    z = np.load(W / f"h14_{g}_fold0.npz")
    okz = (sorted(z.files) == sorted(["logits", "idx", "ids", "y", "fold", "feats", "eext_logits", "eext_sha1", "eext_feats"])
           and z["logits"].shape == (540, 18) and z["logits"].dtype == np.float32 and z["feats"].shape == (540, 224) and z["feats"].dtype == np.float16
           and (z["idx"] == f0).all() and (z["y"] == v10["y"][f0]).all() and (z["ids"] == v10["ids"].astype(str)[f0]).all() and int(z["fold"]) == 0
           and z["eext_logits"].shape == (NE, 18) and z["eext_feats"].shape == (NE, 224) and (z["eext_sha1"] == np.array(eq["eext_rows"])).all()
           and np.isfinite(z["logits"]).all() and np.isfinite(z["eext_feats"].astype(np.float32)).all())
    cu = pd.read_csv(W / f"curve_{g}_fold0.csv")
    r = info.get(f"{g}_fold0", {})
    pc = g.startswith("H14")
    okc = (cu.step.tolist() == list(range(50, 540, 50)) + [540] and (cu.con_ema.notna().all() if pc else cu.con_ema.isna().all())
           and set(["ce_ema", "sq_acc_recent", "lam", "overflow", "minutes"]) <= set(cu.columns))
    okr = (r.get("squares") == (1080 if pc else 0) and r.get("pair_con") == pc and "train_sec" in r and "ba" in r and len(r.get("gap", [])) == 3
           and "eext_square_acc" in r and (("sq_acc_first50" in r and "sq_acc_last50" in r and sum(r["sq_meta"]["squares_by_kind"].values()) == 1080) if pc else True))
    check(okz and okc and okr and (W / f"ntl_lora_v14h14_{g}_fold0.pt").exists(),
          f"B {g}: npz 키·모양·fold 0 위치·y·ids·E-ext, 곡선 {cu.step.tolist()}, 기록(사각 묶음 {r.get('squares')}, 처음/끝 50 {r.get('sq_acc_first50')}/{r.get('sq_acc_last50')}), 가중치")
z1 = np.load(W / "h14_stage1_fold0.npz")
check(z1["logits"].shape == (540, 18) and z1["eext_feats"].shape == (NE, 224) and "stage1" in info and "eext_square_acc" in info["stage1"],
      "B Stage 1 기록 (fold 0 로짓·특징, E-ext 특징, 사각 정확도)")
lam = pd.read_csv(W / "curve_H14_42_fold0.csv").lam.tolist()
check(abs(lam[0] - 0.5 * min(1, 49 / 54)) < 1e-4 and lam[-1] == 0.5, f"B λ 램프 (스텝 49 λ {lam[0]}, 기대 {0.5 * 49 / 54:.4f}; 끝 {lam[-1]})")
sv = torch.load(W / "ntl_lora_v14h14_H14_42_fold0.pt", map_location="cpu", weights_only=True)
check(sv["cfg"]["lora_pair_con"] is True and sv["cfg"]["lora_stage2_seed"] == 42 and sv["cfg"]["lora_pair_lambda"] == 0.5, "B H14_42 가중치의 저장 cfg")

rc, outC, _ = run_kernel("C (같은 폴더 다시)", "p0")
check(rc == 0 and "== H14 TRAIN DONE p0 ==" in outC and "[stage2-fold" not in outC and outC.count("이 있어 건너뜁니다") == 4, "C 모두 건너뜀, 끝 표시")

bk = np.load(W / "h14_H14_42_fold0.npz")
bk = {k: bk[k] for k in bk.files}
os.remove(W / "h14_H14_42_fold0.npz")
rc, outD, _ = run_kernel("D (H14_42 결과만 지우고 다시)", "p0")
zd = np.load(W / "h14_H14_42_fold0.npz")
check(rc == 0 and "H14_42_fold0: 저장된 가중치" in outD and "[stage2-fold" not in outD and all(np.array_equal(bk[k], zd[k]) for k in bk),
      "D 저장된 가중치로 예측만, 로짓·특징·E-ext가 B와 같음")

shutil.copytree(W, INP / "prev_p0")
rc, outE, WE = run_kernel("E (새 폴더 + 입력에 B 산출)", "p0_resume")
check(rc == 0 and outE.count("이어 하기: 입력에서 복사") == 4 + 4 + 1 + 4 + 1 and "[stage2-fold" not in outE and "== H14 TRAIN DONE p0 ==" in outE,
      "E 맨 앞 셀이 입력의 npz 5·가중치 4·곡선 4·기록 1을 복사, 학습 없이 끝")
shutil.rmtree(INP / "prev_p0")

rc, outF, WF = run_kernel("F (짝 파일 없음)", "p0_nopairs", {"lora_pair_file": "no_such_pairs.parquet", "lora_h14_groups": [
    {"name": "H14_42", "seed": 42, "pair_con": True, "folds": [0], "full": False, "eext": False}]})
check(rc == 4 and "== H14 FAIL ==" in outF and not list(WF.glob("h14_H14_42*")), "F 실패 표시")

rc, outG, WG = run_kernel("G (본 단계 꼴: H14_42 fold 1 + full, 시간 예산 짧게)", "a", {
    "stage2_budget_h": 0.002, "lora_h14_stage": "a", "lora_run_folds": None, "lora_skip_full": False,
    "lora_h14_groups": [{"name": "H14_42", "seed": 42, "pair_con": True, "folds": [1], "full": True, "eext": False}]})
zg = np.load(WG / "h14_H14_42_fold1.npz") if (WG / "h14_H14_42_fold1.npz").exists() else None
zf = np.load(WG / "h14_H14_42_full.npz") if (WG / "h14_H14_42_full.npz").exists() else None
check(rc == 0 and "== H14 TRAIN DONE a ==" in outG and zg is not None and sorted(zg.files) == sorted(["logits", "idx", "ids", "y", "fold", "feats"])
      and (zg["idx"] == np.where(v4["fold"] == 1)[0]).all() and zf is not None and zf["test"].shape == (3, 18)
      and "[stage2-full] 행 2,699개 | 스텝 676 | warmup 33" in outG and (WG / "ntl_lora_v14h14_H14_42_full.pt").exists() and "시간 예산 도달" in outG,
      "G fold 1 결과(E-ext 없음), full 시작 줄(2,699행, 676스텝), full 가중치·test 로짓, 끝 표시 a")

print(f"\nsmoke {'통과' if all(ok) else '실패'}: 점검 {sum(ok)}/{len(ok)} | {(time.time() - T0) / 60:.1f}분", flush=True)
sys.exit(0 if all(ok) else 1)
