"""실험 11-H11 실행 사본의 동작 점검 (CPU, 작은 DeBERTa, 작은 풀). 숫자는 의미 없고 코드 경로만 봅니다.

analysis_v11/H4_deb_stage1_ep2/smoke_cpu.py와 같은 방식입니다(실행 사본 셀을 그대로 exec, Colab 준비 셀은 /content가 없어 건너뜀).
H4가 만든 가상환경 out/v11/H4/smoke/venv와 out/v10/ntl_deb_base는 읽기만 합니다. 쓰는 곳은 out/v11/H11/smoke/.
- 입력: 대회 train/test, 고정판 풀에서 라벨당 40행, 공개 행 out/v11/H11/ntl_h11_aug_stage2.csv(입력 폴더 deb-aug/에 링크),
  DeBERTa는 ntl_deb_base 토크나이저 + 층 2개·hidden 32의 작은 config(무작위 가중치).
- S0: 'v10 Stage 1' 역할 가중치 만들기 (tag smk0, 시작 가중치 없음, Stage 1 학습, 공개 행 끔, 전체 학습 건너뜀)
- B: H11 (tag smk1, 시작 가중치 = smk0 Stage 1, 노트북 기본값 deb_stage1b False · deb_stage2_aug True) -> fold 5개 + 전체 학습
- C: C0b (tag smk2, 공개 행 끔, 전체 학습 건너뜀)
- D: 공개 행 파일 이름을 없는 것으로 -> assert로 멈춰야 함
점검: B의 fold 줄(train 2,159 / 공개 2,400, 가중치 값), 학습 행 4,559, 전체 학습 줄(2,699 / 2,400), B와 C의 fold 0 0스텝 검증이 같음,
      C의 weights=None 경로, D의 assert, 파일 이름, 저장 cfg의 deb_stage2_aug 키.
사용: OMP_NUM_THREADS=1 out/v11/H4/smoke/venv/bin/python -I analysis_v11/H11_aug_stage2/smoke_cpu.py > analysis_v11/H11_aug_stage2/logs/smoke_cpu.log 2>&1
"""
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SM = ROOT / "out/v11/H11/smoke"
RUN = ROOT / "out/v11/H11/work/run"
AUG = ROOT / "out/v11/H11/ntl_h11_aug_stage2.csv"
BASE = {"use_lora": False, "ngram_train_weights": [12.0], "deb_grad_ckpt": True}  # make_deb_run.py의 BASE
SMOKE = {"force_lora": True, "deb_val_points": [4, 2], "deb_stage2_epochs": 1, "deb_batch_size": 8}

if len(sys.argv) > 1:  # 자식: 실행 사본 하나를 exec
    nb_path, = sys.argv[1:]
    import builtins
    nb = json.load(open(nb_path, encoding="utf-8"))
    g = {"__name__": "__main__", "__builtins__": builtins}
    for i, c in enumerate(nb["cells"]):
        src = "".join(c["source"])
        try:
            exec(compile(src, f"<cell {i}>", "exec"), g)
        except SystemExit as e:
            print(f"SystemExit (cell {i}): {e}", flush=True)
            sys.exit(3)
    sys.exit(0)

T0 = time.time()
assert AUG.exists(), f"공개 행 파일이 없습니다: {AUG}"
shutil.rmtree(SM, ignore_errors=True)
for d in ("input/name-that-llm", "input/open-pool", "input/deb-aug", "work"):
    (SM / d).mkdir(parents=True)
for f in ("train.csv", "test.csv", "sample_submission.parquet"):
    os.symlink(ROOT / "data/name-that-llm" / f, SM / "input/name-that-llm" / f)
os.symlink(AUG, SM / "input/deb-aug/ntl_h11_aug_stage2.csv")
import numpy as np
import pandas as pd
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model", "match_weight", "prompt_group"])
pool.groupby("model").sample(n=40, random_state=0).reset_index(drop=True).to_parquet(SM / "input/open-pool/ntl_open_pool.parquet")
del pool
tiny = SM / "tiny_base"
shutil.copytree(ROOT / "out/v10/ntl_deb_base", tiny)
cfg = json.load(open(tiny / "config.json"))
cfg.update(hidden_size=32, intermediate_size=64, num_attention_heads=2, num_hidden_layers=2, pooler_hidden_size=32, dtype="float32")
json.dump(cfg, open(tiny / "config.json", "w"), indent=1)
import torch
from transformers import AutoConfig, AutoModel
torch.manual_seed(0)
AutoModel.from_config(AutoConfig.from_pretrained(tiny)).save_pretrained(tiny, safe_serialization=False)
print(f"작은 DeBERTa config {tiny}, 공개 행 {AUG} (링크)", flush=True)

ENV = dict(os.environ, NTL_INPUT=str(SM / "input"), NTL_WORK=str(SM / "work"), NTL_DEB_MODEL=str(tiny),
           NTL_FOLD_REF=str(ROOT / "analysis_v4/oof_v4.npz"), PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
ENV.pop("NTL_STOP_AT", None)
W = SM / "work"
ok = []


def step(name, nb, extra):
    env = dict(ENV, NTL_CFG=json.dumps({**BASE, **SMOKE, **extra}))
    print(f"\n######## {name}: {nb.name} | NTL_CFG {env['NTL_CFG']}", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, "-I", __file__, str(nb)], env=env, cwd=str(W), capture_output=True, text=True)
    out = r.stdout + r.stderr
    print("\n".join(l for l in out.splitlines() if not re.search(r"Warning|warnings.warn|Loading weights|^\s*$", l)), flush=True)
    print(f"######## {name} 끝: 종료 코드 {r.returncode}, {time.time() - t:.0f}초", flush=True)
    return r.returncode, out


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


H11, C0 = RUN / "v11h11_deb.ipynb", RUN / "v11h11c0_deb.ipynb"
# 서버에는 /content가 없어 실행 사본의 Colab 준비 셀(NTL_CFG)이 건너뛰어지므로, make_deb_run.py에 준 설정을 여기서도 줌
rc, out0 = step("S0 ('v10 Stage 1' 만들기)", C0, {"deb_file_tag": "smk0", "deb_stage1_init": None, "deb_stage1b": True, "deb_stage1_lr": 2e-5,
                                                 "deb_stage1_warmup": 0.1, "deb_stage1_seed_offset": 0, "deb_stage2_aug": False, "deb_skip_full": True})
check(rc == 0 and (W / "ntl_deb_smk0_stage1.pt").exists() and (W / "ntl_deb_smk0_oof.npz").exists(), "S0 끝까지, Stage 1 가중치와 OOF")

rc, outB = step("B (H11)", H11, {"deb_file_tag": "smk1", "deb_stage1_init": "ntl_deb_smk0_stage1.pt", "deb_stage1b": False, "deb_stage2_aug": True})
check(rc == 0 and "== DEB RUN DONE ==" in outB, "B 끝까지")
check("Stage 1b 안 함" in outB and "md5" in outB and "[deb-stage1]" not in outB, "B 시작 가중치 md5 출력, Stage 1b 안 함, Stage 1 학습 없음")
check(re.search(r"v11-H11: Stage 2 공개 행 .*: 2,400행", outB) is not None, "B 공개 행 2,400행 읽음")
m = re.search(r"\[deb-stage2-fold0\] Stage 2 학습 행: train ([\d,]+) / 공개 ([\d,]+) \| φ ([\d.]+) \| 정규화 상수 ([\d.]+) \| "
              r"가중치 대상 아닌 train ([\d.]+) / 대상 train ([\d.]+) / 공개 \[([\d., ]+)\] \| 라벨별 무게 합\(정규화 전\) 최소 ([\d.]+) / 최대 ([\d.]+)", outB)
print("B fold 0 가중치 줄:", m.groups() if m else None, flush=True)
check(m and m.group(1) == "2,159" and m.group(2) == "2,400" and m.group(4) == "2.1116" and m.group(5) == "2.1116" and m.group(6) == "1.4078"
      and m.group(7) == "0.140775" and m.group(8) == "120.0" and m.group(9) == "120.0",
      "B fold 0: train 2,159 / 공개 2,400, 상수 2.1116, 가중치 2.1116 / 1.4078 / 0.140775, 라벨별 무게 합 120")
check(re.search(r"\[deb-stage2-fold0\] 행 4,559개 \| 스텝 285 \(epoch 1", outB) is not None, "B fold 0 학습 행 4,559 (점검 설정 epoch 1이라 스텝 285, 실제 2 epoch는 570)")
check(re.search(r"\[deb-stage2-full\] Stage 2 학습 행: train 2,699 / 공개 2,400", outB) is not None
      and re.search(r"\[deb-stage2-full\] 행 5,099개", outB) is not None, "B 전체 학습: train 2,699 / 공개 2,400 = 5,099행")
check(all((W / f).exists() for f in ("ntl_deb_smk1_oof.npz", "ntl_deb_smk1_full.pt", "deb_curve_smk1.csv")) and not (W / "ntl_deb_smk1_stage1.pt").exists(),
      "B 파일 이름 (stage1.pt는 만들지 않음)")
ck = torch.load(W / "ntl_deb_smk1_full.pt", map_location="cpu", weights_only=True)
check(ck["cfg"].get("deb_stage2_aug") is True and ck["cfg"].get("deb_stage2_aug_file") == "ntl_h11_aug_stage2.csv"
      and abs(ck["cfg"].get("deb_stage2_aug_share", 0) - 1 / 3) < 1e-12, f"저장 cfg에 deb_stage2_aug* 키 ({ {k: v for k, v in ck['cfg'].items() if 'aug' in k} })")
oB = np.load(W / "ntl_deb_smk1_oof.npz")
check(oB["oof"].shape == (2699, 18) and (oB["fold"] == np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["fold"]).all(), "B OOF 모양·fold")

rc, outC = step("C (C0b)", C0, {"deb_file_tag": "smk2", "deb_stage1_init": "ntl_deb_smk0_stage1.pt", "deb_stage1b": False,
                               "deb_stage2_aug": False, "deb_skip_full": True})
check(rc == 0 and "== DEB RUN DONE ==" in outC and "deb_stage2_aug=False" in outC and "가중치 없음(weights=None)" in outC
      and "deb_skip_full" in outC, "C 끝까지, 공개 행 없음, weights=None, 전체 학습 건너뜀")
check((W / "ntl_deb_smk2_oof.npz").exists() and not (W / "ntl_deb_smk2_full.pt").exists(), "C 파일 (OOF만)")
vB = re.search(r"\[deb-stage2-fold0\] val 0/\d+: loss ([\d.]+), BA ([\d.]+)", outB)
vC = re.search(r"\[deb-stage2-fold0\] val 0/\d+: loss ([\d.]+), BA ([\d.]+)", outC)
check(vB and vC and vB.groups() == vC.groups(), f"B와 C의 fold 0 0스텝 검증이 같음 ({vB.groups() if vB else None} / {vC.groups() if vC else None})")
o0, oC = np.load(W / "ntl_deb_smk0_oof.npz"), np.load(W / "ntl_deb_smk2_oof.npz")
d = float(np.abs(o0["oof"] - oC["oof"]).max())
print(f"(참고) C OOF 대 S0 OOF 최대 절대 차이 {d:.3g} (S0는 Stage 1 학습으로 난수를 더 써서 dropout이 달라 같지 않아도 됨)", flush=True)
dB = float(np.abs(oB["oof"] - oC["oof"]).max())
check(dB > 0, f"B OOF가 C와 다름 (공개 행이 학습에 들어감, 최대 절대 차이 {dB:.3g})")

rc, outD = step("D (공개 행 파일 없음)", H11, {"deb_file_tag": "smk3", "deb_stage1_init": "ntl_deb_smk0_stage1.pt", "deb_stage1b": False,
                                          "deb_stage2_aug": True, "deb_stage2_aug_file": "no_such_file.csv"})
check(rc != 0 and "AssertionError" in outD and "공개 행 파일 no_such_file.csv" in outD and not (W / "ntl_deb_smk3_oof_partial.npz").exists(),
      "D assert로 멈춤 (조용히 건너뛰지 않음)")
print(f"\n점검 {sum(ok)}/{len(ok)} 맞음, {time.time() - T0:.0f}초", flush=True)
print("== SMOKE 끝 ==" if all(ok) else "== SMOKE 실패 ==", flush=True)
