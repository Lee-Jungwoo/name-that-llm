"""실험 14-H13 train_h13.py 동작 점검 (CPU, 작은 무작위 Qwen3 모델). 숫자(정확도 등)는 의미 없고 코드 경로만 봅니다.

작은 모델: 실제 config(/home/linux/jw/models/Qwen3-4B-Base/config.json)를 층 6·은닉 64·중간 128·헤드 2(KV 1, head_dim 32)로 줄인
무작위 Qwen3ForCausalLM을 out/v14/H13/smoke/tiny에 저장합니다(토크나이저는 진짜 것을 복사). 학습은 앞 4층(keep_layers 4, 깊이 [2, 4])만 씁니다.

- U1 잘라 읽기: 누락 키 0개, 잘린 몸통 은닉 상태(깊이 0~4) = 6층 전체 모델의 같은 깊이
- U2 탐침 규칙(choose_probe_config를 train_h13.py에서 꺼내 가짜 값으로): 10.0GiB 넘는 후보 제외, 5% 동률이면 순서, 모두 OOM이면 멈춤,
     예상 E1 > 3.0시간이면 멈춤
- U3 unit 묶음(pack_units를 꺼내): 실제 E1 39,761행에서 스텝 수(4,418 ± 50), 모든 행 한 번씩, 나뉜 3자 짝 0, seed 142 순서 해시 ≠ seed 42.
     smoke 부분(3자 짝 60 + 짝 없는 120 = 300행)도 같은 점검
- A  seed 42, 예산 0.001시간(스텝마다 0.3초 쉼): E1이 예산에 닿아 체크포인트 저장, "== H13 FAIL ==", 종료 코드 1, E1 가중치 없음.
     가짜 탐침 P1 11.0GiB(제외), P2 OOM, P3·P4 5% 안 동률 -> 순서로 P3
- B  같은 명령: 체크포인트에서 이어 E1 끝 -> E2 fold 0·1 + 전체 -> npz(키·모양·ids·y·fold, fold 0·1 행만 유한) -> "== H13 P0 DONE =="
- C  seed 42, 끊지 않음(다른 폴더): E1 가중치·E1 곡선·z·z_e1이 B와 같음 (끊기·이어 하기가 결과를 바꾸지 않음)
- D  seed 142 --no-full (가짜 탐침으로 P4 = 3 x 3 checkpointing): unit 순서 해시가 seed 42와 다름, E2 순서 해시 다름, z가 B와 다름 -> "== H13S DONE =="
- E  모든 후보 가짜 OOM -> 탐침 멈춤 -> "== H13 FAIL ==", E1 가중치 없음
- F  가짜 s/스텝 400초 -> 예상 E1 > 3.0시간 -> 시간 멈춤 -> "== H13 FAIL =="
사용: /home/linux/jw/venv-ntl/bin/python analysis_v14/H13_fg3_expert/smoke_cpu.py > analysis_v14/H13_fg3_expert/logs/smoke_cpu.log 2>&1
"""
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PY = "/home/linux/jw/venv-ntl/bin/python"
REAL = Path("/home/linux/jw/models/Qwen3-4B-Base")
SM = ROOT / "out/v14/H13/smoke"
TINY = SM / "tiny"
KEEP = 4
T0 = time.time()
RESULTS = []


def log(*a):
    print(*a, flush=True)


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    log(f"  [{'통과' if ok else '실패'}] {name} {detail}")


def make_tiny():
    from transformers import AutoConfig, Qwen3ForCausalLM
    cfg = AutoConfig.from_pretrained(REAL)
    cfg.update(dict(num_hidden_layers=6, hidden_size=64, intermediate_size=128, num_attention_heads=2, num_key_value_heads=1,
                    head_dim=32, max_window_layers=6))
    if getattr(cfg, "layer_types", None) is not None:
        cfg.layer_types = cfg.layer_types[:6]
    torch.manual_seed(0)
    m = Qwen3ForCausalLM(cfg).eval()
    TINY.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(TINY)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        shutil.copy2(REAL / f, TINY / f)
    log(f"  작은 모델 저장: {TINY} | 층 {cfg.num_hidden_layers}, 은닉 {cfg.hidden_size}, 헤드 {cfg.num_attention_heads}/{cfg.num_key_value_heads}, "
        f"파일 {sorted(p.name for p in TINY.iterdir())}")
    return cfg


def tiny_expect(cfg):
    """작은 모델 앞 KEEP층 + LoRA r16 + 깊이 [2, 4] + 3칸 머리의 학습 파라미터 수 (설계 1장 식과 같은 계산)."""
    h, r = cfg.hidden_size, 16
    q, kv = cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim
    per = (r * h + q * r) + 2 * (r * h + kv * r) + (r * q + h * r)
    nd = len([d for d in [2, 4] if d <= KEEP])
    return dict(model_type="qwen3", hidden_size=h, num_hidden_layers=cfg.num_hidden_layers, keep=KEEP, n_lora=4 * KEEP,
                n_trainable=per * KEEP + nd * 2 * h + h * nd * 3 + 3)


def pull(names):
    """train_h13.py에서 함수·상수 정의만 꺼냅니다(스크립트를 실행하지 않음)."""
    src = (HERE / "train_h13.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Tuple) and any(getattr(e, "id", "") in names for e in t.elts)
                                                   or getattr(t, "id", "") in names for t in n.targets))]
    ns = dict(np=np, math=__import__("math"), CFG=dict(eff_batch=9, stage1_epochs=1))
    exec(compile(ast.Module(body=keep, type_ignores=[]), "train_h13.py", "exec"), ns)
    return ns


def run(tag, args, cfg, env_extra=None):
    env = dict(os.environ, NTL_BASE_MODEL=str(TINY), NTL_CFG=json.dumps(cfg), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4",
               MKL_NUM_THREADS="4", **(env_extra or {}))
    t = time.time()
    p = subprocess.run([PY, str(HERE / "train_h13.py"), *args], cwd=ROOT, env=env, capture_output=True, text=True)
    out = p.stdout + p.stderr
    (SM / f"log_{tag}.txt").write_text(out, encoding="utf-8")
    last = [l for l in out.splitlines() if l.strip()][-1] if out.strip() else ""
    log(f"  [{tag}] 종료 코드 {p.returncode} | {time.time() - t:.0f}초 | 마지막 줄: {last[:160]} | 로그 {SM / f'log_{tag}.txt'}")
    return p.returncode, out


def grep(pat, out):
    return [l for l in out.splitlines() if re.search(pat, l)]


def main():
    if SM.exists():
        shutil.rmtree(SM)  # 이 점검이 만든 폴더만 지움
    SM.mkdir(parents=True)
    log(f"== 0. 작은 Qwen3 모델 [{time.time() - T0:.0f}초]")
    tcfg = make_tiny()
    EXP = tiny_expect(tcfg)
    log(f"  T2 기대값(작은 모델): {EXP}")

    log("\n== U1 잘라 읽기")
    from transformers import AutoConfig, AutoModel
    full = AutoModel.from_pretrained(TINY, dtype=torch.float32, attn_implementation="sdpa").eval()
    mc = AutoConfig.from_pretrained(TINY)
    mc.num_hidden_layers, mc.use_cache = KEEP, False
    if getattr(mc, "layer_types", None) is not None:
        mc.layer_types = mc.layer_types[:KEEP]
    cut, info = AutoModel.from_pretrained(TINY, config=mc, dtype=torch.float32, attn_implementation="sdpa", output_loading_info=True)
    cut.eval()
    ids = torch.randint(0, 1000, (2, 37))
    am = torch.ones_like(ids)
    am[1, 30:] = 0
    with torch.no_grad():
        hf = full(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states
        hc = cut(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states
    diff = max(float((hf[d] - hc[d]).abs().max()) for d in range(KEEP))  # 마지막 깊이 KEEP은 잘린 모델에서 norm이 붙으므로 KEEP 전까지
    check("U1 누락 키 0", len(info["missing_keys"]) == 0, f"(누락 {len(info['missing_keys'])}, 남는 키 {len(info['unexpected_keys'])})")
    check("U1 은닉 상태 깊이 0~3 = 전체 모델", diff < 1e-6, f"(최대 차이 {diff:.2e})")

    log("\n== U2 탐침 규칙 (가짜 값)")
    ns = pull({"choose_probe_config", "PROBE_MAX_GIB", "PROBE_TIE", "PROBE_MAX_STAGE1_H"})
    choose = ns["choose_probe_config"]

    def R(name, peak, sps, oom=False):
        return dict(name=name, oom=oom, peak_gib=peak, s_per_step=sps)
    pick, why = choose([R("P1", 11.0, 1.0), R("P2", None, None, True), R("P3", 6.3, 1.60), R("P4", 7.0, 1.55)], 4418)
    check("U2 10.0GiB 넘는 P1 제외, P3·P4 5% 동률 -> 순서로 P3", pick and pick["name"] == "P3", why)
    pick, why = choose([R("P1", 9.0, 2.0), R("P2", 8.0, 1.2), R("P3", 6.3, 1.6), R("P4", 7.0, 1.3)], 4418)
    check("U2 가장 빠른 P2", pick and pick["name"] == "P2", why)
    pick, why = choose([R("P1", 10.0, 1.0), R("P2", 10.01, 0.5)], 4418)
    check("U2 경계 10.0GiB는 통과, 10.01은 제외", pick and pick["name"] == "P1", why)
    pick, why = choose([R(n, None, None, True) for n in ("P1", "P2", "P3", "P4")], 4418)
    check("U2 모두 OOM -> 멈춤", pick is None, why)
    pick, why = choose([R("P3", 6.3, 2.5)], 4418)
    check("U2 2.5 s/스텝 x 4,418 = 3.07시간 > 3.0 -> 멈춤", pick is None, why)
    pick, why = choose([R("P3", 6.3, 2.4)], 4418)
    check("U2 2.4 s/스텝 x 4,418 = 2.95시간 -> 고름", pick is not None and pick["name"] == "P3", why)

    log("\n== U3 unit 묶음 (실제 E1 행)")
    ns = pull({"pack_units", "split_units", "batch_order_hash"})
    pack, split, bh = ns["pack_units"], ns["split_units"], ns["batch_order_hash"]
    d = pd.read_parquet(ROOT / "out/v14/H13/data/e1_rows.parquet", columns=["unit", "is_triple", "y3"])
    for nm, sub in (("전체", d), ("smoke 300행", None)):
        if sub is None:
            tu = pd.unique(d.loc[d.is_triple, "unit"])[:60]
            su = pd.unique(d.loc[~d.is_triple, "unit"])[:120]
            sub = d[d.unit.isin(np.concatenate([tu, su]))].reset_index(drop=True)
        u = sub.unit.values
        st42, st142 = pack(u, 9, 42), pack(u, 9, 142)
        allrows = np.sort(np.concatenate(st42))
        sizes = np.array([len(s) for s in st42])
        exp = int(np.ceil(len(sub) / 9))
        tri_in = all(sorted(sub.y3.values[s][np.isin(u[s], sub.unit[sub.is_triple].values)].tolist()).count(k) ==
                     np.isin(u[s], sub.unit[sub.is_triple].values).sum() // 3 for s in st42 for k in range(3))
        check(f"U3 {nm}: 스텝 수 {len(st42)} (ceil(행/9) {exp}{', 설계 4,418 ± 50' if nm == '전체' else ''})",
              abs(len(st42) - exp) <= 50 and (nm != "전체" or abs(len(st42) - 4418) <= 50),
              f"| 9행 아닌 스텝 {int((sizes != 9).sum())}개 (크기 {sorted(set(sizes.tolist()))})")
        check(f"U3 {nm}: 모든 행 한 번씩", len(allrows) == len(sub) and (allrows == np.arange(len(sub))).all())
        check(f"U3 {nm}: 스텝 사이에 나뉜 unit 0 (seed 42 / 142)", split(st42, u) == 0 and split(st142, u) == 0,
              f"({split(st42, u)} / {split(st142, u)}) | 스텝 안 3자 짝은 세 라벨 하나씩 {tri_in}")
        check(f"U3 {nm}: seed 142 순서 해시 ≠ seed 42", bh(st42) != bh(st142), f"({bh(st42)} / {bh(st142)})")
        check(f"U3 {nm}: 같은 seed 다시 = 같은 해시", bh(pack(u, 9, 42)) == bh(st42))

    base = dict(force_lora=True, keep_layers=KEEP, depths=[2, 4], h13_expect=EXP, h13_smoke_units=[60, 120], h13_smoke_limit=18,
                lora_fold_subset=[0, 1, "full"], stage1_ckpt_min=30)
    fake_p3 = dict(h6_fake_probe=dict(P1=11.0, P2=5.0, P3=6.3, P4=7.0), h6_fake_oom=["P2"], h6_fake_s_per_step=dict(P1=1.0, P3=1.60, P4=1.55))
    OUT_B = "out/v14/H13/smoke/ntl_fg3_smk_oof.npz"
    OUT_C = "out/v14/H13/smoke/nocut/ntl_fg3_smk_oof.npz"
    OUT_D = "out/v14/H13/smoke/h13s/ntl_fg3_smks_oof.npz"

    log(f"\n== A seed 42, 예산 0.001시간 [{time.time() - T0:.0f}초]")
    rc, out = run("A", ["--seed", "42", "--work", "out/v14/H13/smoke/run", "--out", OUT_B],
                  dict(base, **fake_p3, stage1_budget_h=0.001, h13_smoke_step_sleep=0.3))
    check("A 종료 코드 1, == H13 FAIL ==", rc == 1 and "== H13 FAIL ==" in out)
    check("A 예산 도달 -> 체크포인트 저장", (SM / "run/ntl_fg3_smk_e1_ckpt.pt").exists() and "시간 예산 도달" in out,
          "| " + " / ".join(grep(r"시간 예산 도달|체크포인트 저장", out))[:200])
    check("A E1 가중치 없음", not (SM / "run/ntl_fg3_smk_e1.pt").exists())
    pj = json.load(open(SM / "run/probe.json"))
    check("A 탐침: P1(11.0GiB) 제외, P2 OOM, P3·P4 동률 -> P3 (1 x 9, checkpointing 끔)",
          pj["chosen"] == "P3" and pj["batch_size"] == 1 and pj["grad_accum"] == 9 and not pj["lora_grad_ckpt"], pj["reason"])
    check("A T1·T2·T3·T8 줄 참", all(any(l.startswith(t) and l.rstrip().endswith("True") for l in out.splitlines())
                                    for t in ("T1 ", "T2 ", "T3 ")) and any(l.startswith("T8") for l in out.splitlines()),
          "| " + " | ".join(l[:90] for l in grep(r"^T[1238] ", out)))

    log(f"\n== B 같은 명령 (이어 하기) [{time.time() - T0:.0f}초]")
    rc, outB = run("B", ["--seed", "42", "--work", "out/v14/H13/smoke/run", "--out", OUT_B], dict(base, **fake_p3))
    check("B 종료 코드 0, == H13 P0 DONE ==", rc == 0 and "== H13 P0 DONE ==" in outB and "Traceback" not in outB)
    check("B 체크포인트에서 이어 함", bool(grep(r"체크포인트에서 이어 하기", outB)), "| " + " ".join(grep(r"체크포인트에서 이어 하기", outB))[:150])
    check("B 탐침 다시 안 함(probe.json 씀)", "탐침 결과를 씁니다" in outB and "[probe] P1" not in outB)
    t4 = grep(r"^T4 ", outB)
    check("B T4 줄 참 (나뉜 3자 짝 0)", t4 and t4[0].endswith("True"), "| " + (t4[0] if t4 else ""))
    t5 = grep(r"^T5 ", outB)
    check("B T5 fold 0·1 (fold k 지문 0행, 모두 세 라벨)", len(t5) == 2 and all("fold" in l and "0행 (기대 0)" in l and "True" in l for l in t5),
          "| " + " | ".join(t5))
    t7 = grep(r"^\[[^]]+\] T7 첫 갱신", outB)
    check("B T7 첫 갱신 LoRA B grad norm > 0, sdpa", t7 and all("-> True" in l and "sdpa" in l for l in t7), f"({len(t7)}줄)")
    t6 = grep(r"^T6 ", outB)
    check("B T6 줄 참", t6 and t6[0].endswith("True"), "| " + (t6[0][:200] if t6 else ""))
    z = np.load(ROOT / OUT_B)
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    keys_ok = sorted(z.files) == sorted(["z", "z_e1", "labels3", "ids", "y", "fold", "test_z", "test_ids"])
    rows01 = np.isin(v4["fold"], [0, 1])
    check("B npz 키·모양", keys_ok and z["z"].shape == (2699, 3) and z["z_e1"].shape == (2699, 3) and z["test_z"].shape == (3, 3),
          f"{sorted(z.files)} z {z['z'].shape} z_e1 {z['z_e1'].shape} test_z {z['test_z'].shape}")
    check("B npz ids·y = oof_v10, fold = oof_v4, labels3",
          (z["ids"] == v10["ids"].astype(str)).all() and (z["y"] == v10["y"]).all() and (z["fold"] == v4["fold"]).all()
          and list(z["labels3"]) == ["claude-fable-5", "glm-5.3", "glm-5.3-flash"])
    check("B z: fold 0·1 행 유한, 나머지 NaN (부분 실행), z_e1 전부 유한",
          np.isfinite(z["z"][rows01]).all() and np.isnan(z["z"][~rows01]).all() and np.isfinite(z["z_e1"]).all())
    curve = pd.read_csv(SM / "run/e1_curve.csv")
    check("B E1 곡선 10점 (끊기 전 점 + 이어 한 점)", len(curve) == 10 and (curve.n_rows == 449).all(), f"step {curve.step.tolist()}")
    files = sorted(p.name for p in (SM / "run").iterdir())
    check("B 파일 (e1, fold0·1, full, probe, curve, times), 체크포인트 지워짐",
          {"ntl_fg3_smk_e1.pt", "ntl_fg3_smk_fold0.pt", "ntl_fg3_smk_fold1.pt", "ntl_fg3_smk_full.pt", "probe.json", "e1_curve.csv",
           "times.json"} <= set(files) and "ntl_fg3_smk_e1_ckpt.pt" not in files, str(files))

    log(f"\n== C seed 42, 끊지 않음 [{time.time() - T0:.0f}초]")
    rc, outC = run("C", ["--seed", "42", "--work", "out/v14/H13/smoke/nocut", "--out", OUT_C], dict(base, **fake_p3))
    check("C 종료 코드 0", rc == 0 and "== H13 P0 DONE ==" in outC)
    sB = torch.load(SM / "run/ntl_fg3_smk_e1.pt", weights_only=True)["state"]
    sC = torch.load(SM / "nocut/ntl_fg3_smk_e1.pt", weights_only=True)["state"]
    dmax = max(float((sB[k] - sC[k]).abs().max()) for k in sB)
    check("C E1 가중치 = B (끊기·이어 하기가 결과를 바꾸지 않음)", sB.keys() == sC.keys() and dmax == 0.0, f"(최대 차이 {dmax:.3g})")
    zc = np.load(ROOT / OUT_C)
    check("C z·z_e1·test_z = B", np.array_equal(zc["z"], z["z"], equal_nan=True) and np.array_equal(zc["z_e1"], z["z_e1"])
          and np.array_equal(zc["test_z"], z["test_z"]))
    cc = pd.read_csv(SM / "nocut/e1_curve.csv")
    check("C E1 곡선 = B", np.allclose(cc[["step", "loss3", "acc3"]].values, curve[["step", "loss3", "acc3"]].values, atol=0, rtol=0))

    log(f"\n== D seed 142 --no-full [{time.time() - T0:.0f}초]")
    fake_p4 = dict(h6_fake_probe=dict(P1=11.0, P2=5.0, P3=6.3, P4=7.0), h6_fake_oom=["P2"], h6_fake_s_per_step=dict(P1=1.0, P3=1.60, P4=1.20))
    rc, outD = run("D", ["--seed", "142", "--work", "out/v14/H13/smoke/h13s", "--out", OUT_D, "--no-full"],
                   dict(base, **fake_p4, lora_fold_subset=[0, 1]))
    check("D 종료 코드 0, == H13S DONE ==", rc == 0 and "== H13S DONE ==" in outD)
    pjd = json.load(open(SM / "h13s/probe.json"))
    check("D 탐침 P4 (3 x 3, checkpointing)", pjd["chosen"] == "P4" and pjd["batch_size"] == 3 and pjd["lora_grad_ckpt"], pjd["reason"])
    h = grep(r"^\[e1\] .*순서 해시", outD)
    m = re.search(r"seed 42 (\w+) / 실행 seed 142 (\w+)", h[0]) if h else None
    check("D E1 unit 순서 해시 seed 142 ≠ seed 42", m and m.group(1) != m.group(2), "| " + (h[0][-80:] if h else ""))
    hB = grep(r"^\[e1\] .*순서 해시", outB)
    mB = re.search(r"실행 seed 42 (\w+)", hB[0]) if hB else None
    check("D의 seed 42 해시 = B 실제 실행 해시", m and mB and m.group(1) == mB.group(1))
    h2 = grep(r"^\[e2-fold0\] .*순서 해시", outD)
    m2 = re.search(r"seed 42 (\w+) / 실행 seed 142 (\w+)", h2[0]) if h2 else None
    check("D E2 행 순서 해시 seed 142 ≠ seed 42", m2 and m2.group(1) != m2.group(2), "| " + (h2[0][-80:] if h2 else ""))
    zd = np.load(ROOT / OUT_D)
    check("D z ≠ B z (fold 0·1), test_z는 fold 평균", not np.allclose(zd["z"][rows01], z["z"][rows01]) and "fold 모델 평균" in outD
          and not (SM / "h13s/ntl_fg3_smks_full.pt").exists())
    check("D T7 checkpointing True", any("gradient checkpointing True" in l for l in grep(r"^\[[^]]+\] T7 첫 갱신", outD)))

    log(f"\n== E 모든 후보 가짜 OOM [{time.time() - T0:.0f}초]")
    rc, outE = run("E", ["--seed", "42", "--work", "out/v14/H13/smoke/oom", "--out", "out/v14/H13/smoke/oom/ntl_fg3_smk_oof.npz"],
                   dict(base, h6_fake_oom=["P1", "P2", "P3", "P4"]))
    check("E 탐침 멈춤 -> == H13 FAIL ==, 종료 코드 1, E1 가중치 없음",
          rc == 1 and "== H13 FAIL ==" in outE and "탐침 멈춤" in outE and not (SM / "oom/ntl_fg3_smk_e1.pt").exists(),
          "| " + " ".join(grep(r"\[probe\] 멈춤", outE)))

    log(f"\n== F 가짜 s/스텝 400초 -> 시간 멈춤 [{time.time() - T0:.0f}초]")
    rc, outF = run("F", ["--seed", "42", "--work", "out/v14/H13/smoke/slow", "--out", "out/v14/H13/smoke/slow/ntl_fg3_smk_oof.npz"],
                   dict(base, h6_fake_s_per_step=dict(P1=400.0, P2=400.0, P3=400.0, P4=400.0)))
    check("F 예상 E1 > 3.0시간 -> == H13 FAIL ==, E1 시작 안 함",
          rc == 1 and "== H13 FAIL ==" in outF and "시간을 넘음" in outF and not (SM / "slow/ntl_fg3_smk_e1.pt").exists(),
          "| " + " ".join(grep(r"\[probe\] 멈춤", outF)))

    n_ok = sum(ok for _, ok in RESULTS)
    log(f"\n== 요약: {n_ok}/{len(RESULTS)} 통과 [{time.time() - T0:.0f}초]")
    for n, ok in RESULTS:
        if not ok:
            log(f"  실패: {n}")
    log("### H13 smoke 끝" if n_ok == len(RESULTS) else "### H13 smoke 실패")
    sys.exit(0 if n_ok == len(RESULTS) else 1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print("### H13 smoke 실패", flush=True)
        sys.exit(1)
