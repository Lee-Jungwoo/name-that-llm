"""실험 14-H37 h37_gpu.py 경로 CPU 점검 (S3 스펙 1단계 2). 작은 DeBERTa(out/v11/H4/smoke/tiny_base: 층 2·hidden 32, 무작위 가중치), CPU fp32.
숫자(BA)는 의미 없고 코드 경로·샘플러·손실·시드·저장 형식만 봅니다.

T1  pk_batches를 실제 fold 0 학습 행(2,159)에 돌린 결과 = logs/s2_ref.log 2장 (배치 수·16행 배치 수·그 밖 크기·중복 0·같은 프롬프트 쌍 0·라벨 4개 배치 수),
    n_steps 273 / 272, warmup 27 / 27.
T2  h37_supcon = numpy 기준 구현 (무작위 u, 일부러 같은 프롬프트 쌍과 양성 없는 앵커를 넣은 배치): fp64 상대 차이 < 1e-12, fp32 < 1e-6.
    같은 프롬프트 쌍을 분자·분모에서 빼지 않은 판과는 다름 / 같은 프롬프트 짝의 u를 바꿔도(다른 행 u는 그대로) 그 짝만 있는 앵커 손실이 안 바뀜.
T3  h37_train_stage 2스텝: H37은 본체·투영 머리에 기울기가 흐르고(hook 호출, 0 아님) 투영 머리 가중치가 바뀜.
    C0은 투영 머리 기울기 hook 호출 0(기울기 None), 투영 머리 가중치 그대로, 본체 기울기는 흐름.
T4  같은 설정 C0:42를 두 번 (하위 프로세스, 다른 작업 폴더) -> 로짓·z 완전히 같음. C0_42 ≠ C0_1042.
T5  λ = 0인 H37 코드(H37_LAM=0) = C0: 로짓 최대 절대 차이 0 (투영 머리 순전파가 난수를 안 씀).
T6  p0 전체 (군 5개, smoke 4스텝): 종료 코드 0, "== H37 TRAIN DONE ==", Traceback 없음, h37_fold0.npz 키·모양·dtype(설계 4장),
    h37_train.json, deb_curve_v14h37.csv(군마다 stage), h37_steps_v14h37.csv, 로그 줄(배치 seed, 연산 정밀도, fold, R5 줄, diff),
    h37_predict 로짓 = deb_predict 로짓(차이 0), NTL_STOP_AT이 지났으면 군을 시작하지 않고 끝 표시.
사용: nice -n 10 out/v11/H4/smoke/venv/bin/python -I analysis_v14/H37_xp_supcon/smoke_cpu.py > analysis_v14/H37_xp_supcon/logs/smoke_cpu.log 2>&1
끝 표시 "== H37 SMOKE 끝 ==" (모두 맞음), 실패 "== H37 SMOKE 실패 ==".
"""
import json, math, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SM = ROOT / "out/v14/H37/smoke"
PY = sys.executable
T0 = time.time()
ok = []


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


def env(work, **kw):
    e = dict(os.environ, NTL_INPUT=str(ROOT / "data"), NTL_WORK=str(work), NTL_DEB_MODEL=str(ROOT / "out/v11/H4/smoke/tiny_base"),
             NTL_FOLD_REF=str(ROOT / "analysis_v4/oof_v4.npz"), H37_STAGE1=str(SM / "tiny_stage1.pt"),
             H37_SMOKE_STEPS="4", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
             CUDA_VISIBLE_DEVICES="")
    e.pop("NTL_STOP_AT", None)
    e.pop("H37_LAM", None)
    e.update({k: str(v) for k, v in kw.items()})
    return e


def run(args, work, log, **kw):
    work.mkdir(parents=True, exist_ok=True)
    t = time.time()
    p = subprocess.run([PY, "-I", str(HERE / "h37_gpu.py")] + args, env=env(work, **kw), cwd=str(work), capture_output=True, text=True)
    (SM / log).write_text(p.stdout + p.stderr)
    print(f"  하위 프로세스 {' '.join(args)}: 종료 코드 {p.returncode}, {time.time() - t:.0f}초, 로그 {SM / log}", flush=True)
    return p.returncode, p.stdout + p.stderr


def supcon_ref(u, y, p, tau, mask_prompt=True):
    """numpy 기준 구현 (설계 3.3절 식 그대로, 반복문)."""
    import numpy as np
    u = np.asarray(u, dtype=np.float64)
    n = len(y)
    s = u @ u.T / tau
    L = []
    for i in range(n):
        P = [j for j in range(n) if j != i and y[j] == y[i] and (p[j] != p[i] or not mask_prompt)]
        A = [a for a in range(n) if a != i and (p[a] != p[i] or not mask_prompt)]
        if not P:
            continue
        m = max(s[i, a] for a in A)
        lse = m + math.log(sum(math.exp(s[i, a] - m) for a in A))
        L.append(-np.mean([s[i, j] - lse for j in P]))
    return float(np.mean(L)) if L else 0.0, len(L)


def main():
    import numpy as np
    shutil.rmtree(SM, ignore_errors=True)
    SM.mkdir(parents=True)
    for k, v in env(SM / "w0").items():
        os.environ[k] = v
    sys.path.insert(0, str(HERE))
    import h37_gpu as G
    import torch
    torch.set_num_threads(2)
    (SM / "w0").mkdir()
    g = G.run_cells()
    model, dtok = g["build_deberta"](g["find_deberta"](), g["device"])
    g["WORK_DIR"] = SM
    g["save_deb"](model, "tiny_stage1.pt")
    print("작은 Stage 1 파일:", SM / "tiny_stage1.pt", flush=True)
    y, groups = g["y"], np.asarray(g["groups"])
    a0, b0 = g["cv_folds"][0]

    # ---- T1 샘플러
    ref = {42: (137, 133, [4, 4, 8, 15]), 43: (136, 133, [4, 12, 15]), 1042: (136, 133, [4, 12, 15]), 1043: (136, 133, [4, 12, 15])}
    for off in (0, 1000):
        eb, info = G.epoch_batches_for(g, a0, off, 0)
        for e, inf in enumerate(info):
            nb, n16, other = ref[inf["seed"]]
            check(inf["n_batches"] == nb and inf["n16"] == n16 and inf["other_sizes"] == other and inf["rows"] == 2159 and inf["dup"] == 0
                  and inf["same_prompt_pairs"] == 0 and inf["lab4"] == 134,
                  f"T1 seed {inf['seed']}: 배치 {inf['n_batches']}개 (기대 {nb}) | 16행 {inf['n16']} (기대 {n16}) | 그 밖 {inf['other_sizes']} (기대 {other}) | "
                  f"행 {inf['rows']} 중복 {inf['dup']} | 같은 프롬프트 쌍 {inf['same_prompt_pairs']} | 라벨 4개 배치 {inf['lab4']} (기대 134)")
        n_steps = sum(len(x) for x in eb)
        warm = max(1, int(n_steps * 0.1))
        exp_steps = 273 if off == 0 else 272
        # texts 위치 -> train 행으로 되돌리면 pk_batches 원래 출력과 같음
        same = all(np.array_equal(a0[x], r) for x, r in zip(eb[0], g["pk_batches"](a0, y, groups, 42 + off)))
        check(n_steps == exp_steps and warm == 27 and same,
              f"T1 seed_offset {off}: n_steps {n_steps} (기대 {exp_steps}), warmup {warm} (기대 27), texts 위치 -> train 행 = pk_batches 출력 {same}")

    # ---- T2 SupCon
    rng = np.random.default_rng(5)
    yb = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 5, 5, 6, 0, 1])
    pb = np.array([10, 11, 12, 10, 13, 14, 14, 15, 16, 17, 18, 19, 19, 20, 10, 21])
    # 같은 프롬프트 쌍: (0,3), (0,14), (3,14) 프롬프트 10, (5,6) 프롬프트 14 같은 라벨, (11,12) 프롬프트 19 같은 라벨 / 양성 없는 앵커: 4번째 라벨 4, 6
    sup = g["h37_supcon"]
    for dt, tol in ((torch.float64, 1e-12), (torch.float32, 1e-6)):
        u = rng.normal(size=(16, 8))
        u = u / np.linalg.norm(u, axis=1, keepdims=True)
        lt, st = sup(torch.tensor(u, dtype=dt), torch.tensor(yb), torch.tensor(pb), 0.1)
        lr_, nanc = supcon_ref(u, yb, pb, 0.1)
        ln_, _ = supcon_ref(u, yb, pb, 0.1, mask_prompt=False)
        rel = abs(float(lt) - lr_) / abs(lr_)
        check(rel < tol and st["anchors"] == nanc and st["same_prompt_pairs"] == 10 and abs(ln_ - lr_) > 1e-3,
              f"T2 {dt}: h37_supcon {float(lt):.10f} vs numpy {lr_:.10f} 상대 차이 {rel:.2e} (< {tol:g}) | 앵커 {st['anchors']} = {nanc} | "
              f"같은 프롬프트 순서쌍 {st['same_prompt_pairs']} (기대 10) | 마스크 없는 판 {ln_:.6f} (다름)")
    # 같은 프롬프트 짝만 같은 라벨인 행(5·6: 라벨 2, 프롬프트 14)은 앵커가 아님 -> 6번 u를 바꿔도 5번 행의 손실 몫이 없고,
    # 다른 앵커의 분모에서는 6번이 빠지지 않으므로 전체 손실은 바뀜. 대신 0번 앵커(프롬프트 10)의 분모에서 3·14번이 빠졌는지 직접 확인.
    u = rng.normal(size=(16, 8))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    ut = torch.tensor(u, requires_grad=True)
    lt, _ = sup(ut, torch.tensor(yb), torch.tensor(pb), 0.1)
    w = torch.zeros(16, dtype=torch.float64)
    # 행 0의 손실만: 0번 앵커의 L_0 기울기 중 3·14번(같은 프롬프트) 방향은 0이어야 함
    sim = ut @ ut.T / 0.1
    samep = torch.tensor(pb[:, None] == pb[None, :])
    pos = torch.tensor((yb[:, None] == yb[None, :])) & ~samep
    i = 0
    den = ~samep[i]
    l0 = -(sim[i][pos[i]] - torch.logsumexp(sim[i][den], 0)).mean()
    gr = torch.autograd.grad(l0, ut)[0]
    check(float(gr[3].abs().max()) == 0 and float(gr[14].abs().max()) == 0 and float(gr[1].abs().max()) > 0,
          f"T2 앵커 0(프롬프트 10)의 손실 기울기: 같은 프롬프트 3·14번 u 방향 0 ({float(gr[3].abs().max()):.1e}, {float(gr[14].abs().max()):.1e}), 양성 1번 > 0")
    # h37_supcon 전체 손실에서 0번 행 몫 = l0 (앵커 수로 나눈 평균 안)
    lt2, st2 = sup(ut.detach(), torch.tensor(yb), torch.tensor(pb), 0.1)
    per = []
    for i in range(16):
        P = pos[i]
        if P.any():
            per.append(-(sim[i][P] - torch.logsumexp(sim[i][~samep[i]], 0)).mean())
    check(abs(float(torch.stack(per).mean()) - float(lt2)) < 1e-12 and abs(float(per[0]) - float(l0)) < 1e-12,
          f"T2 행별 손실 평균 {float(torch.stack(per).mean()):.10f} = h37_supcon {float(lt2):.10f}, 앵커 {len(per)}개 (행 4·5·6·10·13: 양성 없음)")
    lt0, st0 = sup(torch.tensor(u[[4, 10, 13]]), torch.tensor(yb[[4, 10, 13]]), torch.tensor(pb[[4, 10, 13]]), 0.1)
    check(float(lt0) == 0 and st0["anchors"] == 0, f"T2 앵커가 없는 배치: 손실 {float(lt0)}, 앵커 {st0['anchors']}")

    # ---- T3 기울기 흐름 (h37_train_stage 2스텝, 직접 호출)
    s1 = g["deb_state"](model, half=False)
    texts = list(g["train"].text.values[a0])
    res = {}
    for name, lam in (("C0", None), ("H37", 0.3)):
        if hasattr(model, "proj"):
            del model.proj
        model.load_state_dict(s1)
        torch.manual_seed(37)
        model.proj = g["h37_make_proj"](model.head.in_features, 128)
        p_before = [p.detach().clone() for p in model.proj.parameters()]
        eb, _ = G.epoch_batches_for(g, a0, 0, 2)
        cnt = {"proj": 0, "body": 0, "proj_nz": 0, "body_nz": 0}
        hs = []
        for p in model.proj.parameters():
            hs.append(p.register_hook(lambda gr, c=cnt: c.__setitem__("proj", c["proj"] + 1) or c.__setitem__("proj_nz", c["proj_nz"] + int(gr.abs().sum() > 0))))
        bp = model.backbone.embeddings.word_embeddings.weight
        hs.append(bp.register_hook(lambda gr, c=cnt: c.__setitem__("body", c["body"] + 1) or c.__setitem__("body_nz", c["body_nz"] + int(gr.abs().sum() > 0))))
        torch.manual_seed(42)
        np.random.seed(42)
        g["DEB_CURVE_FILE"] = "deb_curve_t3.csv"
        fin = g["h37_train_stage"](model, dtok, g["device"], texts, y[a0], 2, 1e-5, 1.0, f"t3-{name}", val=None, val_points=10,
                                   seed_offset=0, epoch_batches=eb, prompts=groups[a0], sup_lam=lam)
        for h in hs:
            h.remove()
        changed = any(not torch.equal(p0, p1) for p0, p1 in zip(p_before, model.proj.parameters()))
        res[name] = (fin, cnt, changed)
        print(f"  T3 {name}: 끝 {fin}, hook {cnt}, 투영 머리 가중치 바뀜 {changed}", flush=True)
    check(res["H37"][0] and res["H37"][1]["proj"] == 2 * 4 and res["H37"][1]["proj_nz"] == 8 and res["H37"][1]["body"] == 2 and res["H37"][1]["body_nz"] == 2
          and res["H37"][2], "T3 H37: 투영 머리 파라미터 4개 × 2스텝 기울기(0 아님), 본체 기울기 2스텝, 투영 머리 가중치 바뀜")
    check(res["C0"][0] and res["C0"][1]["proj"] == 0 and res["C0"][1]["body"] == 2 and not res["C0"][2],
          "T3 C0: 투영 머리 기울기 hook 0회(None), 투영 머리 가중치 그대로, 본체 기울기 2스텝")
    st_rows = [s for s in g["H37_STEPS"] if s["stage"] == "t3-H37"]
    check(len(st_rows) == 2 and all(s["anchors"] >= 15 and s["same_prompt_pairs"] == 0 and s["n_labels"] == 4 and s["l_sup"] > 0 for s in st_rows),
          f"T3 H37 스텝 기록: " + "; ".join(f"CE {s['ce']:.3f} L_sup {s['l_sup']:.3f} 앵커 {s['anchors']} 같은 프롬프트 쌍 {s['same_prompt_pairs']} 라벨 {s['n_labels']}"
                                         for s in st_rows))

    # ---- T6 p0 전체 (군 5개)
    w1 = SM / "w1"
    rc, out = run(["p0"], w1, "run_p0.log")
    check(rc == 0 and "== H37 TRAIN DONE ==" in out and "Traceback" not in out and "== H37 FAIL ==" not in out,
          "T6 h37_gpu.py p0 (군 5개) 종료 코드 0, 끝 표시, Traceback 없음")
    check("fold별 검증 행 수: [540, 540, 540, 539, 540]" in out and "연산 정밀도 torch.float32" in out and "R5 Stage 1b z 진단" in out
          and "h37_predict 로짓 − deb_predict 로짓 최대 절대 차이 0" in out,
          "T6 로그: fold = oof_v4, 연산 정밀도(CPU fp32), R5 줄, h37_predict 로짓 = deb_predict 로짓 (차이 0)")
    for arm in G.P0_ARMS:
        name, seed = arm.split(":")
        tag = f"{name}_{seed}"
        lines = [s for s in out.splitlines() if f"[deb-stage2-fold0-{tag}] 행" in s]
        seed_line = f"배치 seed {42 + G.SEEDS[int(seed)]}(+epoch)"
        check(lines and seed_line in lines[0] and (("h37: PK 배치 epoch별 [2, 2]" in lines[0]) == (name != "R"))
              and ((f"SupCon λ {G.LAM}" in lines[0]) == (name == "H37")),
              f"T6 {tag}: {lines[0].split('] ', 1)[1] if lines else '줄 없음'}")
    z = np.load(w1 / "h37_fold0.npz")
    keys = {"ids", "y", "rows", "prompt", "z_stage1b", "logits_stage1b"} | {f"logits_{a.replace(':', '_')}" for a in G.P0_ARMS} \
        | {f"z_{a.replace(':', '_')}" for a in G.P0_ARMS} | {"u_H37_42", "u_H37_1042"}
    shp = all(z[f"logits_{a.replace(':', '_')}"].shape == (540, 18) and z[f"logits_{a.replace(':', '_')}"].dtype == np.float32
              and np.isfinite(z[f"logits_{a.replace(':', '_')}"]).all() and z[f"z_{a.replace(':', '_')}"].shape == (540, 32)
              and z[f"z_{a.replace(':', '_')}"].dtype == np.float16 for a in G.P0_ARMS)
    check(set(z.files) == keys and shp and z["u_H37_42"].shape == (540, 128) and z["u_H37_42"].dtype == np.float16 and (z["rows"] == b0).all()
          and (z["ids"] == g["train"].id.astype(str).values[b0]).all() and (z["y"] == y[b0]).all() and (z["prompt"] == groups[b0].astype(str)).all()
          and z["z_stage1b"].dtype == np.float16, f"T6 h37_fold0.npz 키 {sorted(z.files)} | 로짓 [540 × 18] fp32 유한, z [540 × 32(작은 모델)] fp16, u [540 × 128] fp16, "
          f"rows·ids·y·prompt = fold 0")
    tj = json.loads((w1 / "h37_train.json").read_text())
    a42 = tj["arms"].get("H37_42", {})
    check(set(tj["arms"]) == {a.replace(":", "_") for a in G.P0_ARMS} and a42.get("n_steps") == 4 and a42.get("batches_per_epoch") == [137, 136]
          and a42.get("same_prompt_pairs_total") == 0 and tj["arms"]["C0_1042"].get("batches_per_epoch") == [136, 136] and tj["arms"]["R_42"].get("n_steps") == 4
          and "stage1b" in tj["meta"] and all(k in a42 for k in ("gpu_peak_gib", "train_secs", "skipped", "overflow", "stage1_md5", "diag_z", "diag_u")),
          f"T6 h37_train.json 군 {sorted(tj['arms'])} | H37_42 n_steps {a42.get('n_steps')}, 배치(전체) {a42.get('batches_per_epoch')}, 같은 프롬프트 쌍 합 "
          f"{a42.get('same_prompt_pairs_total')} | C0_1042 배치 {tj['arms']['C0_1042'].get('batches_per_epoch')}")
    import csv
    cv = list(csv.DictReader(open(w1 / "deb_curve_v14h37.csv")))
    stages = sorted({r["stage"] for r in cv})
    check(stages == sorted(f"deb-stage2-fold0-{a.replace(':', '_')}" for a in G.P0_ARMS) and all(sum(r["stage"] == s and r["val_loss"] != "" for r in cv) >= 2 for s in stages),
          f"T6 deb_curve_v14h37.csv stage {stages}, 군마다 검증 점 ≥ 2")
    sc = list(csv.DictReader(open(w1 / "h37_steps_v14h37.csv")))
    hs = [r for r in sc if r["stage"].endswith("H37_42")]
    check(len(hs) == 4 and all(r["l_sup"] not in ("", "None") and r["same_prompt_pairs"] == "0" for r in hs)
          and all(r["l_sup"] in ("", "None") for r in sc if r["stage"].endswith("C0_42")),
          f"T6 h37_steps_v14h37.csv: H37_42 {len(hs)}줄 (L_sup 있음, 같은 프롬프트 쌍 0), C0 줄은 L_sup 없음 | 총 {len(sc)}줄")
    dl = out.split("줄 단위 diff")[1] if "줄 단위 diff" in out else ""
    check("+++ h37_train_stage" in dl and "-    head_params = list(model.head.parameters())" in dl, "T6 로그 끝에 원본과의 줄 단위 diff 출력")

    # ---- T4 재현 (C0:42 다시), T5 λ = 0
    w2 = SM / "w2"
    rc2, out2 = run(["p0", "C0:42"], w2, "run_c0_repeat.log")
    z2 = np.load(w2 / "h37_C0_42_f0.npz")
    za, zb = np.load(w1 / "h37_C0_42_f0.npz"), np.load(w1 / "h37_C0_1042_f0.npz")
    check(rc2 == 0 and np.array_equal(z2["logits"], za["logits"]) and np.array_equal(z2["z"], za["z"]),
          "T4 같은 설정 C0:42를 다시 돌리면 로짓·z 완전히 같음")
    check(not np.array_equal(za["logits"], zb["logits"]), f"T4 C0_42 ≠ C0_1042 (최대 차이 {np.abs(za['logits'] - zb['logits']).max():.2e})")
    w3 = SM / "w3"
    rc3, out3 = run(["p0", "H37:42"], w3, "run_h37_lam0.log", H37_LAM=0)
    z3 = np.load(w3 / "h37_H37_42_f0.npz")
    zh = np.load(w1 / "h37_H37_42_f0.npz")
    d0 = float(np.abs(z3["logits"] - za["logits"]).max())
    check(rc3 == 0 and "SupCon λ 0.0" in out3 and d0 == 0 and np.array_equal(z3["z"], za["z"]),
          f"T5 λ = 0인 H37 코드 = C0: 로짓 최대 절대 차이 {d0} (기준 0), z 같음")
    check(not np.array_equal(zh["logits"], za["logits"]), f"T5 참고: λ = 0.3 H37_42 ≠ C0_42 (최대 차이 {np.abs(zh['logits'] - za['logits']).max():.2e})")

    # ---- T6 멈춤
    w4 = SM / "w4"
    rc4, out4 = run(["p0", "C0:42"], w4, "run_stop.log", NTL_STOP_AT=time.time() - 1)
    check(rc4 == 0 and "멈춤: NTL_STOP_AT이 지나 C0_42 fold 0부터 하지 않습니다." in out4 and not (w4 / "h37_C0_42_f0.npz").exists()
          and "== H37 TRAIN DONE ==" in out4, "T6 NTL_STOP_AT이 지났으면 군을 시작하지 않음, 저장 없음, 끝 표시")
    print(f"점검 {sum(ok)}/{len(ok)} 맞음 | {(time.time() - T0) / 60:.1f}분", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        ok.append(False)
    print("== H37 SMOKE 끝 ==" if ok and all(ok) else "== H37 SMOKE 실패 ==", flush=True)
