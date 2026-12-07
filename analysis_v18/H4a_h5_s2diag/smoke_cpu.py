"""실험 18-H4 (가) train_h4a.py·run_h4a_gpu.sh 동작 점검 (CPU, 작은 무작위 Llama). 숫자(BA 등)는 의미 없고 코드 경로만 봅니다 (설계 6장).
analysis_v16/H5_llama8b_l24/smoke_cpu.py의 작은 모델·실행 틀을 복사해 H4a용으로 줄였습니다.

작은 모델: 실제 config를 층 32 그대로·은닉 64·FFN 128·헤드 4(KV 2)·head_dim 16으로 줄인 무작위 LlamaForCausalLM(seed 0, 이 점검 안에서 새로 만듦,
남의 가중치 아님). 토크나이저는 실제 Llama-3.1-8B 것을 복사. CPU fp32, 양자화 없음. 산출은 모두 out/v18/H4a/smoke/ 아래.

- S0 작은 H5: H5 원본 train_h5.py(고치지 않음)를 smoke 설정(풀 640행, 가짜 탐침)으로 끝까지 돌려 작은 Stage 1 가중치·probe.json·fold 0 조각을 만듦
- E0 같은 설정 재현: train_h4a.py에 H5 Stage 2 설정(lr 5e-5, 2 epoch)을 주면 fold 0 로짓이 H5 fold 0 조각과 같음 (Stage 1 가중치를 제대로 읽음)
- E1·E2 run_h4a_gpu.sh fold0: lr1e4 (lr 1e-4·머리 5e-4·2 epoch, 160스텝·warmup 8) 다음 ep3 (lr 5e-5·3 epoch, 240스텝·warmup 12),
     풀 안 읽음·탐침·Stage 1 없음, md5 대조 True, fold 0 조각(test 포함)만·oof.npz 없음, T8, 단계 끝 줄
- E3 run_h4a_gpu.sh rest lr1e4: fold 0은 저장된 조각을 다시 씀, fold 1~4 학습, oof.npz 키·모양·dtype·ids·y·fold·labels = H3m out/v15/H3/oof.npz,
     oof fold 0 행 = E1 조각, fold 1~4 BA 줄
- E4 Stage 1 가중치 md5가 다르면 학습 전에 "== H4a FAIL ==" (종료 코드 1, 조각 없음)
- E5 실제 H5 파일(out/v16/H5/run_main/ntl_lora_v16h5_stage1.pt·probe.json)과 H5 원본 train_h5.py의 md5가 점검 전후 그대로
사용: /home/linux/jw/venv-ntl/bin/python analysis_v18/H4a_h5_s2diag/smoke_cpu.py > analysis_v18/H4a_h5_s2diag/logs/smoke_cpu.log 2>&1
끝 표시: "### H4a SMOKE 통과" / "### H4a SMOKE 실패"
"""
import hashlib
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
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
H5_SCRIPT = ROOT / "analysis_v16/H5_llama8b_l24/train_h5.py"
PY = "/home/linux/jw/venv-ntl/bin/python"
REAL = Path("/home/linux/jw/models/Llama-3.1-8B")
H3M_OOF = ROOT / "out/v15/H3/oof.npz"
SM = ROOT / "out/v18/H4a/smoke"
TINY = SM / "tiny"
H4A = SM / "h4a"  # H4A_OUT_ROOT
KEEP = 24
THREADS = "4"
T0 = time.time()
RESULTS = []
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
REAL_H5 = [ROOT / "out/v16/H5/run_main/ntl_lora_v16h5_stage1.pt", ROOT / "out/v16/H5/run_main/probe.json", H5_SCRIPT]
torch.set_num_threads(int(THREADS))


def log(*a):
    print(*a, flush=True)


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    log(f"  [{'통과' if ok else '실패'}] {name} {detail}")


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def make_tiny():
    from transformers import LlamaConfig, LlamaForCausalLM
    d = json.load(open(REAL / "config.json"))
    d.update(num_hidden_layers=32, hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    for k in ("architectures", "torch_dtype", "transformers_version"):
        d.pop(k, None)
    cfg = LlamaConfig(**d)
    torch.manual_seed(0)
    m = LlamaForCausalLM(cfg).eval()
    TINY.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(TINY, safe_serialization=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy2(REAL / f, TINY / f)
    log(f"  작은 모델 저장(seed 0, 새로 만듦): {TINY} | 층 {cfg.num_hidden_layers} | 은닉 {cfg.hidden_size}")
    return m


def expect_t2(full_lm):
    n_tr = 0
    for li in range(KEEP):
        at = full_lm.model.layers[li].self_attn
        for nm in TARGETS:
            lin = getattr(at, nm)
            n_tr += 16 * lin.in_features + lin.out_features * 16
    n_tr += 8 * (64 * 2) + (64 * 8 * 18 + 18)
    return dict(model_type="llama", hidden_size=64, num_hidden_layers=32, keep=KEEP, n_linear4bit=0, n_lora=KEEP * len(TARGETS),
                n_trainable=n_tr, missing=0, unexpected=73)


def env_base(cfg, **extra):
    return dict(os.environ, NTL_BASE_MODEL=str(TINY), NTL_CFG=json.dumps(cfg), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=THREADS,
                MKL_NUM_THREADS=THREADS, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", PY=PY, **extra)


def show(txt):
    for line in txt.splitlines():
        if re.match(r"(T\d|H4a|H5 |\[probe\]|\[stage1|\[stage2|stage2-|합친|== H|저장|Open Pool|테스트 로짓|OOF fold|\[20)", line) \
                or "Traceback" in line or "Error" in line:
            log("   | " + line[:400])


def run_py(script, args, env, tag, expect_rc):
    lp = SM / f"{tag}.log"
    t = time.time()
    with open(lp, "w") as f:
        rc = subprocess.run([PY, "-W", "ignore", str(script)] + args, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    txt = lp.read_text(encoding="utf-8")
    log(f"\n== {tag}: 종료 코드 {rc} (기대 {expect_rc}), {time.time() - t:.0f}초, 로그 {lp.relative_to(ROOT)}")
    show(txt)
    check(f"{tag} 종료 코드 {expect_rc}", rc == expect_rc)
    if expect_rc == 0:
        check(f"{tag} Traceback 없음", "Traceback" not in txt)
    return txt


def run_sh(args, env, tag):
    lp = SM / f"{tag}.log"
    t = time.time()
    rc = subprocess.run(["bash", str(HERE / "run_h4a_gpu.sh")] + args, cwd=str(ROOT), env=dict(env, H4A_LOG=str(lp))).returncode
    txt = lp.read_text(encoding="utf-8")
    log(f"\n== {tag}: run_h4a_gpu.sh {' '.join(args)} 종료 코드 {rc}, {time.time() - t:.0f}초, 로그 {lp.relative_to(ROOT)}")
    show(txt)
    check(f"{tag} Traceback 없음", "Traceback" not in txt)
    return txt


def stats(variant):
    return json.load(open(H4A / variant / "h4a_gpu.json"))


def main():
    real_md5 = {str(p): md5(p) for p in REAL_H5}
    log(f"== 실제 H5 파일 md5 (점검 전): {real_md5}")
    if SM.exists():
        shutil.rmtree(SM)  # 이 점검이 만든 폴더만 지움 (out/v18/H4a/smoke)
    SM.mkdir(parents=True)
    full_lm = make_tiny()
    t2 = expect_t2(full_lm)
    fake = dict(h5_fake_probe={"P1": 3.0, "P2": 11.0, "P3": 3.0, "P4": 5.0}, h5_fake_s_per_step={"P1": 1.50, "P2": 1.0, "P3": 1.52, "P4": 1.45})

    # S0: 작은 H5 (H5 원본 스크립트, 고치지 않음)
    h5_run, h5_out = SM / "h5_run", SM / "h5_out"
    txt = run_py(H5_SCRIPT, ["--stage", "main"], env_base(dict(force_lora=True, h5_smoke_limit=640, h5_expect=t2, **fake),
                                                           NTL_WORK=str(h5_run), NTL_OUT=str(h5_out)), "S0_tiny_h5", 0)
    s1, pj = h5_run / "ntl_lora_v16h5_stage1.pt", h5_run / "probe.json"
    check("S0: 작은 H5 Stage 1 가중치·probe.json·fold 0 조각·MAIN DONE", s1.exists() and pj.exists() and (h5_run / "ntl_lora_v16h5_oof_fold0_s42.npz").exists()
          and "== H5 MAIN GPU DONE ==" in txt)
    h4 = dict(force_lora=True, h5_smoke_limit=640, h5_expect=t2, h4a_stage1_src=str(s1), h4a_stage1_md5=md5(s1), h4a_probe_src=str(pj), h4a_probe_md5=md5(pj))

    # E0: H5 Stage 2 설정 재현
    e0 = SM / "e0"
    txt = run_py(HERE / "train_h4a.py", ["--stage", "main", "--variant", "lr1e4"],
                 env_base(dict(h4, stage2_lr=5e-5, stage2_epochs=2), NTL_WORK=str(e0 / "run"), NTL_OUT=str(e0)), "E0_same_as_h5", 0)
    a = np.load(e0 / "run/ntl_lora_v18h4a_lr1e4_oof_fold0_s42.npz")
    b = np.load(h5_run / "ntl_lora_v16h5_oof_fold0_s42.npz")
    d_oof, d_test = float(np.abs(a["oof"] - b["oof"]).max()), float(np.abs(a["test"] - b["test"]).max())
    check("E0: H5 설정(lr 5e-5, 2 epoch)이면 fold 0 로짓·test 로짓이 작은 H5 fold 0 조각과 같음 (최대 차이 ≤ 1e-4), 행·ids 같음",
          d_oof <= 1e-4 and d_test <= 1e-4 and (a["idx"] == b["idx"]).all() and (a["ids"] == b["ids"]).all(), f"최대 차이 oof {d_oof:.2e} test {d_test:.2e}")

    # E1·E2: fold0 단계 (lr1e4 -> ep3)
    env = env_base(h4, H4A_OUT_ROOT=str(H4A))
    txt = run_sh(["fold0"], env, "E12_fold0")
    check("E12: 판 두 번 GPU DONE, 단계 끝 줄 (종료 코드 0, 0)", txt.count("== H4a GPU DONE ==") == 2
          and re.search(r"== H4a STEP fold0 끝 == lr1e4 종료 코드 0, ep3 종료 코드 0", txt) is not None and "== H4a FAIL ==" not in txt)
    check("E12: 설정 줄 lr1e4 lr 0.0001 (머리 0.0005) 2 epoch / ep3 lr 5e-05 (머리 0.00025) 3 epoch, fold [0]",
          "H4a 설정: 판 lr1e4 | Stage 2 lr 0.0001 (머리 0.0005) | Stage 2 2 epoch | warmup n_steps // 20 | fold [0]" in txt
          and "H4a 설정: 판 ep3 | Stage 2 lr 5e-05 (머리 0.00025) | Stage 2 3 epoch | warmup n_steps // 20 | fold [0]" in txt)
    check("E12: Stage 1 가중치·probe.json md5 대조 True (판마다 2줄씩)", len(re.findall(r"^H4a (Stage 1 가중치|배치 설정 probe\.json): .* -> True$", txt, re.M)) == 4)
    check("E12: 풀 안 읽음, 탐침·Stage 1 학습 없음, 저장된 Stage 1 가중치·탐침 결과를 씀",
          txt.count("Open Pool: 읽지 않음") == 2 and "[probe]" not in txt and "[stage1" not in txt and "Open Pool 파일" not in txt
          and txt.count("저장된 Stage 1 가중치를 사용합니다") == 2 and txt.count("탐침 결과를 씁니다") == 2)
    for v, lr, ep, n, wu in (("lr1e4", 1e-4, 2, 160, 8), ("ep3", 5e-5, 3, 240, 12)):
        st = stats(v)["run"].get("stage2-fold0-s42", {})
        check(f"E12 {v}: 기록 lr {lr:g}, {ep} epoch, {n}스텝 (= {ep} x ⌈640/8⌉), warmup {wu} (= {n} // 20), 건너뜀 0",
              st.get("lr") == lr and st.get("epochs") == ep and st.get("n_steps") == st.get("step") == n and st.get("warmup") == wu and st.get("skipped") == 0,
              {k: st.get(k) for k in ("lr", "epochs", "step", "n_steps", "warmup", "skipped")})
        # 중간 epoch BA 줄은 마지막 epoch 앞까지(ep - 1개), 마지막 epoch BA는 최종 예측 줄 "(epoch ep)" (H5 코드 그대로)
        check(f"E12 {v}: T4 줄 True, 중간 epoch BA 줄 {ep - 1}개 + 최종 '(epoch {ep})' 줄", re.search(rf"^T4 stage2-fold0-s42: 행 640 \| 스텝 {n}/{n} \(식 {n}\) \| warmup {wu} .* -> True$", txt, re.M) is not None
              and len(re.findall(rf"\[stage2-fold0-s42\] epoch \d/{ep} 끝", txt)) == ep - 1
              and re.search(rf"^stage2-fold0-s42: fold 0 단독 BA [\d.]+ \(epoch {ep}\)", txt, re.M) is not None)
        pf = H4A / v / "run" / f"ntl_lora_v18h4a_{v}_oof_fold0_s42.npz"
        z = np.load(pf) if pf.exists() else None
        check(f"E12 {v}: fold 0 조각 (540, 18)·test (3, 18) 유한, 어댑터 있음, oof.npz 없음",
              z is not None and z["oof"].shape == (540, 18) and z["test"].shape == (3, 18) and np.isfinite(z["oof"]).all()
              and (H4A / v / "run" / f"ntl_lora_v18h4a_{v}_fold0_s42.pt").exists() and not (H4A / v / "oof.npz").exists())
    check("E12: fold [0]만 돌림 줄·T8 True 두 번", txt.count("H4a: fold [0]만 돌림 -> oof.npz 안 만듦") == 2 and len(re.findall(r"^T8 .* -> True$", txt, re.M)) == 2)
    za, zb = np.load(H4A / "lr1e4/run/ntl_lora_v18h4a_lr1e4_oof_fold0_s42.npz"), np.load(H4A / "ep3/run/ntl_lora_v18h4a_ep3_oof_fold0_s42.npz")
    check("E12: 두 판 fold 0 로짓이 서로 다르고 E0(H5 설정)와도 다름", not np.allclose(za["oof"], zb["oof"]) and not np.allclose(za["oof"], a["oof"])
          and not np.allclose(zb["oof"], a["oof"]))

    # E3: rest lr1e4
    lr_piece = za["oof"].copy()
    txt = run_sh(["rest", "lr1e4"], env, "E3_rest_lr1e4")
    check("E3: GPU DONE, 단계 끝 줄 (종료 코드 0), NTL_CFG에 fold 0~4", "== H4a GPU DONE ==" in txt and "== H4a STEP rest 끝 == lr1e4 종료 코드 0" in txt
          and '"lora_fold_subset": [0, 1, 2, 3, 4]' in txt)
    check("E3: fold 0은 저장된 가중치·조각을 다시 씀(학습 안 함), fold 1~4만 학습",
          "stage2-fold0-s42: 저장된 가중치·조각 ntl_lora_v18h4a_lr1e4_oof_fold0_s42.npz를 씁니다" in txt and "[stage2-fold0-s42] 학습 행" not in txt
          and all(f"[stage2-fold{k}-s42] 학습 행 640개 | fold {k} 행과 겹치는 행 번호 0개 | fold {k} 지문(md5)과 같은 학습 지문 0개 -> True" in txt for k in (1, 2, 3, 4)))
    zm, zh = np.load(H4A / "lr1e4/oof.npz"), np.load(H3M_OOF)
    same_keys = sorted(zm.files) == sorted(zh.files)
    same_shape = same_keys and all(zm[k].shape == zh[k].shape and zm[k].dtype.kind == zh[k].dtype.kind for k in zh.files)
    same_meta = same_keys and all((zm[k] == zh[k]).all() for k in ("y", "fold", "ids", "test_ids", "labels"))
    f0 = zm["fold"] == 0
    check("E3: oof.npz 키·모양·dtype 종류·y·fold·ids·test_ids·labels = H3m oof.npz, oof float32 유한", same_shape and same_meta
          and zm["oof"].dtype == np.float32 and np.isfinite(zm["oof"]).all(), {k: (zm[k].shape, str(zm[k].dtype)) for k in zm.files})
    check("E3: oof fold 0 행 = E1 fold 0 조각 (그대로)", np.array_equal(zm["oof"][f0], lr_piece))
    check("E3: 합친 OOF 줄에 fold 1~4 BA, T8 True", re.search(r"^합친 OOF BA [\d.]+ \(fold 0 고르기에 씀\) \| fold 1~4 BA [\d.]+ \|", txt, re.M) is not None
          and re.search(r"^T8 .* -> True$", txt, re.M) is not None and "oof_f1_4" in stats("lr1e4")["run"]["ba"])

    # E4: md5 다름
    e4 = SM / "e4"
    txt = run_py(HERE / "train_h4a.py", ["--stage", "main", "--variant", "ep3"],
                 env_base(dict(h4, h4a_stage1_md5="0" * 32), NTL_WORK=str(e4 / "run"), NTL_OUT=str(e4)), "E4_md5_mismatch", 1)
    check("E4: md5 대조 False -> 학습 전에 '== H4a FAIL ==', 조각·어댑터 없음", re.search(r"^H4a Stage 1 가중치: .* -> False$", txt, re.M) is not None
          and "== H4a FAIL ==" in txt and "[stage2" not in txt and not list((e4 / "run").glob("*.npz")) and not list((e4 / "run").glob("*.pt")))

    # E5: 실제 H5 파일 그대로
    after = {str(p): md5(p) for p in REAL_H5}
    check("E5: 실제 H5 stage1.pt·probe.json·train_h5.py md5 점검 전후 같음", after == real_md5, after)
    check("E5: 실제 산출 폴더 out/v18/H4a/lr1e4·ep3 안 만듦 (smoke는 out/v18/H4a/smoke 아래만)",
          not (ROOT / "out/v18/H4a/lr1e4").exists() and not (ROOT / "out/v18/H4a/ep3").exists())


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        RESULTS.append(("예외 없이 끝남", False))
    bad = [n for n, ok in RESULTS if not ok]
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
    except Exception:
        rss = float("nan")
    log(f"\n== 요약: 점검 {len(RESULTS)}개, 실패 {len(bad)}개 {bad} | {(time.time() - T0) / 60:.1f}분 | 하위 실행 최대 RSS {rss:.2f}GB")
    log("### H4a SMOKE 통과" if not bad else "### H4a SMOKE 실패")
    sys.exit(0 if not bad else 1)
