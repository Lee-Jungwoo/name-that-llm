"""실험 14-H6 train_h6.py 동작 점검 (CPU, 작은 무작위 Gemma4 텍스트 모델). 숫자(BA 등)는 의미 없고 코드 경로만 봅니다.

작은 모델: 실제 config(/home/linux/jw/models/gemma-4-E4B/config.json)의 text_config를 층 6·은닉 64·PLE 16·헤드 2(KV 1)로 줄이고
layer_types [s, s, s, f, s, f], KV 공유 2층으로 만든 무작위 가중치를 model.safetensors(`model.language_model.*` + 가짜 vision 키)로
저장합니다(out/v14/H6/smoke/tiny). 토크나이저는 실제 것을 복사합니다. 앞 4층(마지막이 전역 층)을 잘라 씁니다.

- U1 잘라 읽기: 누락·남는 키 0개, 잘린 몸통 은닉 상태(깊이 0~4) = 6층 전체 모델의 같은 깊이 (작은 T2b)
- U2 탐침 규칙(choose_probe_config를 train_h6.py에서 꺼내 가짜 값으로): 10.0GiB 넘는 후보 제외, 5% 동률이면 순서, 모두 OOM이면 멈춤,
     예상 Stage 1 > 3.0시간이면 멈춤
- A  P0 1회 (예산 0.001시간): 표본 풀 44,984행·라벨별 수(S2 logs/s2_tok_len.log와 같음), 표본 지문 md5 = v12-H6 Stage 1 표본,
     탐침(가짜 메모리 P1 11.0GiB, 가짜 s/스텝으로 P2 고름), Stage 1 예산에 닿아 체크포인트 저장, "== H6 FAIL ==", 종료 코드 1
- B  P0 2회 (같은 폴더): 체크포인트에서 이어 Stage 1 끝 -> fold 0 조각(oof [540 x 18], idx = Kaggle fold 0) -> "== H6 P0 DONE =="
- C  본 학습: fold 1~4 + 전체 -> 합치기 (키·ids·fold = oof_v10·oof_v4) -> "== H6 MAIN DONE ==", 복사본
- D  H6s: C와 같은 Stage 1, seed 142, fold 0~4 -> 배치 순서 해시가 seed 42와 다름, OOF가 C와 다름 -> "== H6S DONE =="
- E  P0, 모든 후보 가짜 OOM -> 탐침 멈춤 -> "== H6 FAIL ==", Stage 1 가중치 없음
사용: /home/linux/jw/venv-ntl/bin/python analysis_v14/H6_gemma_lora/smoke_cpu.py > analysis_v14/H6_gemma_lora/logs/smoke_cpu.log 2>&1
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
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gemma_trunk import load_trunk, lookup  # noqa: E402

PY = "/home/linux/jw/venv-ntl/bin/python"
REAL = Path("/home/linux/jw/models/gemma-4-E4B")
SM = ROOT / "out/v14/H6/smoke"
TINY = SM / "tiny"
RUN, H6S, OOMD = SM / "run", SM / "h6s", SM / "oom"
H12_ROWS = ROOT / "out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1_rows.npz"
KEEP = 4
T0 = time.time()
RESULTS = []


def log(*a):
    print(*a, flush=True)


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    log(f"  [{'통과' if ok else '실패'}] {name} {detail}")


def make_tiny():
    from safetensors.torch import save_file
    from transformers import AutoConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel
    full = json.load(open(REAL / "config.json"))
    tc = full["text_config"]
    tc.update(num_hidden_layers=6, hidden_size=64, intermediate_size=128, num_attention_heads=2, num_key_value_heads=1,
              head_dim=32, global_head_dim=64, hidden_size_per_layer_input=16, num_kv_shared_layers=2,
              layer_types=["sliding_attention"] * 3 + ["full_attention", "sliding_attention", "full_attention"])
    TINY.mkdir(parents=True, exist_ok=True)
    json.dump(full, open(TINY / "config.json", "w"), indent=1)
    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(REAL / f, TINY / f)
    cfg = AutoConfig.from_pretrained(TINY).text_config
    torch.manual_seed(0)
    m = Gemma4TextModel(cfg).eval()
    sd = {f"model.language_model.{k}": v.detach().contiguous().clone() for k, v in m.state_dict().items()
          if not k.endswith("embed_scale") and "rotary" not in k}
    sd["model.vision_tower.dummy.weight"] = torch.zeros(3)
    save_file(sd, str(TINY / "model.safetensors"))
    log(f"  작은 모델 저장: {TINY} | 텐서 {len(sd)}개 | layer_types {cfg.layer_types} | KV 공유 {cfg.num_kv_shared_layers}")
    return m, cfg


def u1(full_model, cfg):
    log("\n== U1 잘라 읽기 + 작은 T2b")
    trunk, emb, emb_ple, info = load_trunk(TINY, KEEP, torch.float32)
    trunk.norm = torch.nn.Identity()  # train_h6.py와 같음 (마지막 hidden_states는 norm 뒤 값이므로)
    check("누락·남는 키 0", not info["missing"] and not info["unexpected"],
          f"(누락 {info['missing'][:3]}, 남는 {info['unexpected'][:3]}, 읽음 {info['n_loaded']}, 건너뜀 {info['n_skipped']})")
    check("마지막 남긴 층 = full_attention", info["last_layer_type"] == "full_attention", info["layer_types"])
    check("PLE 표 잘림", tuple(emb_ple.weight.shape) == (cfg.vocab_size_per_layer_input, KEEP * 16), tuple(emb_ple.weight.shape))
    ids = torch.tensor([[2, 9259, 1902, 108, 9259, 1902, 7, 99, 1000]])
    with torch.no_grad():
        ref = full_model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
        ie, pl = lookup(emb, emb_ple, ids, KEEP, 16)
        got = trunk.eval()(inputs_embeds=ie, per_layer_inputs=pl, output_hidden_states=True, use_cache=False).hidden_states
    cos = [torch.nn.functional.cosine_similarity(ref[d].flatten(), got[d].flatten(), dim=0).item() for d in range(KEEP + 1)]
    mx = [float((ref[d] - got[d]).abs().max()) for d in range(KEEP + 1)]
    check("잘린 몸통 은닉 상태 = 전체 모델 (깊이 0~4, 코사인 ≥ 0.9999)", min(cos) >= 0.9999, f"코사인 {[round(c, 6) for c in cos]}, 최대 차이 {mx}")


def u2():
    log("\n== U2 탐침 규칙 (train_h6.py의 choose_probe_config, 가짜 값)")
    src = (HERE / "train_h6.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    g = {"math": __import__("math"), "CFG": {"stage1_epochs": 1}}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("choose_probe_config", "stage1_n_steps"):
            exec(compile(ast.Module([node], []), "train_h6.py", "exec"), g)
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PROBE_CANDIDATES" for t in getattr(node.targets[0], "elts", [node.targets[0]])):
            exec(compile(ast.Module([node], []), "train_h6.py", "exec"), g)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple) and "PROBE_MAX_GIB" in [t.id for t in node.targets[0].elts]:
            exec(compile(ast.Module([node], []), "train_h6.py", "exec"), g)
    check("후보 순서·설정", g["PROBE_CANDIDATES"] == [("P1", 2, 4, False), ("P2", 4, 2, True), ("P3", 1, 8, False), ("P4", 8, 1, True)],
          g["PROBE_CANDIDATES"])
    check("상수 10.0GiB / 5% / 3.0시간", (g["PROBE_MAX_GIB"], g["PROBE_TIE"], g["PROBE_MAX_STAGE1_H"]) == (10.0, 0.05, 3.0))
    choose = g["choose_probe_config"]

    def R(peaks, sps, ooms=()):
        return [dict(name=n, batch_size=bs, grad_accum=ac, grad_ckpt=ck, oom=n in ooms, peak_gib=None if n in ooms else peaks[i],
                     s_per_step=None if n in ooms else sps[i]) for i, (n, bs, ac, ck) in enumerate(g["PROBE_CANDIDATES"])]
    n = 44984
    cases = [
        ("S2 실측 비슷 (P1 1.422, P2 1.447 -> 5% 안 동률 -> P1)", R([7.81, 4.41, 6.0, 5.56], [1.422, 1.447, 1.6, 1.750]), "P1"),
        ("P1 10.0GiB 초과 -> 제외, P4 가장 빠르고 P2가 5% 안 -> P2", R([11.0, 6.0, 3.0, 5.0], [1.0, 1.50, 1.52, 1.45]), "P2"),
        ("정확히 10.0GiB는 통과", R([10.0, 6.0, 3.0, 5.0], [1.0, 1.50, 1.52, 1.45]), "P1"),
        ("P1·P2 OOM, P3 느림, P4 빠름 -> P4", R([0, 0, 3.0, 5.0], [0, 0, 1.9, 1.5], ooms=("P1", "P2")), "P4"),
        ("모두 OOM -> 멈춤", R([0] * 4, [0] * 4, ooms=("P1", "P2", "P3", "P4")), None),
        ("모두 10.0GiB 초과 -> 멈춤", R([10.5, 10.2, 10.1, 11.0], [1, 1, 1, 1]), None),
        ("예상 Stage 1 = 1.93 x 5,623스텝 = 3.01시간 > 3.0 -> 멈춤", R([7, 4, 6, 5], [1.93, 2.0, 2.0, 2.0]), None),
        ("예상 Stage 1 = 1.92 x 5,623스텝 = 2.999시간 -> P1", R([7, 4, 6, 5], [1.92, 2.0, 2.0, 2.0]), "P1"),
    ]
    for name, res, want in cases:
        pick, reason = choose(res, n)
        got = pick["name"] if pick else None
        check(f"{name}", got == want, f"-> {got} ({reason})")
    check("스텝 수: P1 2x4 / P2 4x2 / P3 1x8 / P4 8x1 모두 5,623", {g["stage1_n_steps"](n, bs, ac) for _, bs, ac, _ in g["PROBE_CANDIDATES"]} == {5623})


def run(stage, work, cfg, tag, expect_rc):
    env = dict(os.environ, NTL_BASE_MODEL=str(TINY), NTL_WORK=str(work), NTL_CFG=json.dumps(cfg), CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="8", PYTHONUNBUFFERED="1")
    lp = SM / f"{tag}.log"
    t = time.time()
    with open(lp, "w") as f:
        rc = subprocess.run([PY, "-W", "ignore", str(HERE / "train_h6.py"), "--stage", stage], cwd=str(ROOT), env=env,
                            stdout=f, stderr=subprocess.STDOUT).returncode
    txt = lp.read_text(encoding="utf-8")
    log(f"\n== {tag}: stage {stage}, 작업 폴더 {work.relative_to(ROOT)}, 종료 코드 {rc} (기대 {expect_rc}), {time.time() - t:.0f}초, 로그 {lp.relative_to(ROOT)}")
    for line in txt.splitlines():
        if re.match(r"(T\d|\[probe\]|\[tok\]|\[stage1|\[stage2|fold \d|합친|== H6|체크포인트|복사|STAGE1|Stage 1|저장된|탐침|시간 예산|테스트 로짓|Open Pool 파일)", line) \
                or "배치 순서 해시" in line or "체크포인트" in line:
            log("   | " + line[:400])
    check(f"{tag} 종료 코드 {expect_rc}", rc == expect_rc)
    if expect_rc == 0:
        check(f"{tag} Traceback 없음", "Traceback" not in txt)
    return txt


def main():
    import pandas as pd
    for d in (RUN, H6S, OOMD):
        if d.exists():
            shutil.rmtree(d)  # 이 점검이 만든 폴더만 지움
        d.mkdir(parents=True)
    log("== 0. 작은 모델 만들기")
    full_model, cfg = make_tiny()
    u1(full_model, cfg)
    u2()

    expect = dict(model_type="gemma4_text", hidden_size=64, num_hidden_layers=6, hidden_size_per_layer_input=16, keep=KEEP,
                  last_layer_type="full_attention", n_lora=KEEP * 4)
    base = dict(force_lora=True, keep_layers=KEEP, depths=[1, 2, 3, 4], h6_smoke_limit=640, stage2_epochs=1,
                lora_stage1_eval_points=3, h6_fake_probe={"P1": 11.0, "P2": 6.0, "P3": 3.0, "P4": 5.0},
                h6_fake_s_per_step={"P1": 1.0, "P2": 1.50, "P3": 1.52, "P4": 1.45})
    # 학습 파라미터 수는 첫 실행 로그에서 읽어 기대값을 채웁니다(작은 모델이라 v9 값과 무관). 먼저 모르는 값으로 두면 T2가 막으므로 계산합니다.
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel  # noqa
    n_tr = 0
    for li in range(KEEP):
        at = full_model.layers[li].self_attn
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lin = getattr(at, nm)
            n_tr += 16 * lin.in_features + lin.out_features * 16
    n_tr += 4 * (64 * 2) + (64 * 4 * 18 + 18)
    expect["n_trainable"] = n_tr
    base["h6_expect"] = expect

    # A: 예산으로 끊기
    txt = run("p0", RUN, dict(base, stage1_budget_h=0.001), "A_p0_cut", 1)
    m = re.search(r"T3 Stage 1 데이터 \(sample\): ([\d,]+)행 \| 라벨별 최소 ([\d,]+) / 최대 ([\d,]+)", txt)
    s2 = (HERE / "logs/s2_tok_len.log").read_text(encoding="utf-8")
    m2 = re.search(r"뺀 행 (\d+), 남은 행 ([\d,]+), 라벨별 최소 (\d+) 최대 (\d+)", s2)
    drop = re.search(r"train prompt_id와 같은 풀 행 (\d+)개를 뺍니다", txt)
    check("표본 풀 44,984행·라벨별 최소·최대·뺀 행 = S2 logs/s2_tok_len.log", m and m2 and drop and
          tuple(x.replace(",", "") for x in (m.group(1), m.group(2), m.group(3), drop.group(1)))
          == tuple(x.replace(",", "") for x in (m2.group(2), m2.group(3), m2.group(4), m2.group(1))),
          f"내 값 {m.groups() if m else None} 뺀 {drop.group(1) if drop else None} / S2 {m2.groups() if m2 else None}")
    rows = np.load(RUN / "ntl_lora_v14h6_stage1_rows.npz")
    if H12_ROWS.exists():
        ref = np.load(H12_ROWS)
        check("표본 지문 md5·라벨 = v12-H6 Stage 1 표본 (순서까지)", len(rows["md5"]) == len(ref["md5"]) and (rows["md5"] == ref["md5"]).all()
              and (rows["label"] == ref["label"]).all(), f"{len(rows['md5'])}행 vs {len(ref['md5'])}행")
    pj = json.load(open(RUN / "probe.json"))
    check("탐침이 P2를 고름 (P1 가짜 11.0GiB 제외, P4 1.45의 5% 안 P2 1.50)", pj["chosen"] == "P2" and pj["batch_size"] == 4 and pj["grad_accum"] == 2
          and pj["lora_grad_ckpt"] is True, f"{pj['chosen']} {pj['reason']}")
    check("A: 체크포인트 있음·Stage 1 가중치 없음·FAIL 표시", (RUN / "ntl_lora_v14h6_stage1_ckpt.pt").exists()
          and not (RUN / "ntl_lora_v14h6_stage1.pt").exists() and "== H6 FAIL ==" in txt and "시간 예산 도달" in txt)
    ckp = RUN / "ntl_lora_v14h6_stage1_ckpt.pt"
    ck = torch.load(ckp, map_location="cpu", weights_only=False) if ckp.exists() else dict(step=-1, n_steps=-1, epoch=-1, bi=-1, batch_size=-1, grad_accum=-1)
    log(f"  체크포인트: step {ck['step']}/{ck['n_steps']}, epoch {ck['epoch']}, bi {ck['bi']}, 배치 {ck['batch_size']} x {ck['grad_accum']}")
    check("A: 중간에서 끊김 (0 < step < n_steps)", 0 < ck["step"] < ck["n_steps"], f"{ck['step']}/{ck['n_steps']}")
    check("A: T2 줄·BOS 첫 토큰 True", "T2 백본 config: model_type gemma4_text" in txt and "BOS가 모든 입력의 첫 토큰 True" in txt)

    # B: 이어 하기
    txt = run("p0", RUN, dict(base), "B_p0_resume", 0)
    check("B: 체크포인트에서 이어 하기", "체크포인트에서 이어 하기" in txt and "탐침 결과를 씁니다" in txt)
    check("B: Stage 1 가중치·체크포인트 지움·P0 DONE", (RUN / "ntl_lora_v14h6_stage1.pt").exists() and not (RUN / "ntl_lora_v14h6_stage1_ckpt.pt").exists()
          and "== H6 P0 DONE ==" in txt)
    gm = re.search(r"T7 첫 갱신 LoRA B grad norm ([\d.e+-]+)", txt)
    check("T7 LoRA B grad norm > 0 (Stage 1 또는 Stage 2 첫 갱신)", gm and float(gm.group(1)) > 0, gm.group(1) if gm else None)
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    f0 = np.where(v4["fold"] == 0)[0]
    z = np.load(RUN / "ntl_lora_v14h6_oof_fold0.npz")
    check("fold 0 조각 키·모양·idx·ids·y", sorted(z.files) == ["fold", "ids", "idx", "oof", "test", "test_ids", "y"] and z["oof"].shape == (540, 18)
          and (z["idx"] == f0).all() and (z["ids"] == v10["ids"].astype(str)[f0]).all() and (z["y"] == v10["y"][f0]).all() and int(z["fold"]) == 0,
          f"{sorted(z.files)} {z['oof'].shape}")
    val = [json.loads(l) for l in open(RUN / "ntl_lora_v14h6_stage1_val.jsonl")]
    check("Stage 1 곡선 점 (eval_points 3)", len(val) == 3, [(v["step"], round(v["val_ba"], 4)) for v in val])
    st = json.load(open(RUN / "ntl_lora_v14h6_times_p0.json"))
    check("시간 기록 (stage1 이어 한 실행, stage2-fold0)", st["stage1"]["done"] and st["stage1"]["resumed_from"] == ck["step"] and "stage2-fold0" in st,
          {k: st[k] for k in ("stage1", "stage2-fold0")})

    # C: 본 학습
    txt = run("main", RUN, dict(base, h6_merge_copy_to=str(SM)), "C_main", 0)
    z = np.load(RUN / "ntl_lora_v14h6_oof.npz")
    check("C: 합친 OOF 키·모양", sorted(z.files) == ["fold", "ids", "oof", "test", "test_ids", "y"] and z["oof"].shape == (2699, 18), sorted(z.files))
    check("C: T6 fold = oof_v4, ids·y = oof_v10", (z["fold"] == v4["fold"]).all() and (z["ids"] == v10["ids"].astype(str)).all() and (z["y"] == v10["y"]).all())
    check("C: fold 1~4 + 전체 가중치, fold 0은 P0 것 재사용(다시 학습 안 함)", all((RUN / f"ntl_lora_v14h6_fold{k}.pt").exists() for k in range(5))
          and (RUN / "ntl_lora_v14h6_full.pt").exists() and "stage2-fold0" not in txt and "stage2-full" in txt)
    check("C: 복사본·MAIN DONE", (SM / "ntl_lora_v14h6_oof.npz").exists() and "== H6 MAIN DONE ==" in txt)
    z0 = np.load(RUN / "ntl_lora_v14h6_oof_fold0.npz")
    check("C: 합친 OOF의 fold 0 = P0 조각", np.array_equal(z["oof"][f0], z0["oof"]))
    t_full = np.load(RUN / "ntl_lora_v14h6_test_full.npz")
    check("C: test = 전체 학습 모델 로짓", np.array_equal(z["test"], t_full["test"]))

    # D: H6s
    txt = run("h6s", H6S, dict(base, lora_stage1_src=str(RUN / "ntl_lora_v14h6_stage1.pt"), lora_probe_src=str(RUN / "probe.json")), "D_h6s", 0)
    hs = re.findall(r"배치 순서 해시: seed 42 (\w+) / 실행 seed (\d+) (\w+)", txt)
    check("D: seed 142, 배치 순서 해시가 seed 42와 다름 (fold 5개)", len(hs) == 5 and all(s == "142" and a != b for a, s, b in hs), hs)
    zs = np.load(H6S / "ntl_lora_v14h6s_oof.npz")
    check("D: H6s OOF 키·T6·H6과 다름·H6S DONE", sorted(zs.files) == sorted(z.files) and (zs["fold"] == v4["fold"]).all()
          and not np.array_equal(zs["oof"], z["oof"]) and "== H6S DONE ==" in txt and "stage2-full" not in txt,
          f"argmax 다른 지문 {int((zs['oof'].argmax(1) != z['oof'].argmax(1)).sum())}개")
    check("D: Stage 1은 run 폴더 것 (H6s 폴더에 Stage 1 없음)", not (H6S / "ntl_lora_v14h6s_stage1.pt").exists() and str(RUN / "ntl_lora_v14h6_stage1.pt") in txt)

    # E: 모두 OOM
    txt = run("p0", OOMD, dict(base, h6_fake_oom=["P1", "P2", "P3", "P4"]), "E_p0_oom", 1)
    pj = json.load(open(OOMD / "probe.json"))
    check("E: 탐침 멈춤·Stage 1 없음·FAIL", pj["chosen"] is None and "[probe] 멈춤" in txt and not (OOMD / "ntl_lora_v14h6_stage1.pt").exists()
          and "== H6 FAIL ==" in txt, pj["reason"])

    bad = [n for n, ok in RESULTS if not ok]
    log(f"\n== 요약: 점검 {len(RESULTS)}개, 실패 {len(bad)}개 {bad} | {(time.time() - T0) / 60:.1f}분")
    log("### H6 SMOKE 통과" if not bad else "### H6 SMOKE 실패")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print("### H6 SMOKE 실패", flush=True)
        sys.exit(1)
