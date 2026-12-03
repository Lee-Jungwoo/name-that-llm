"""실험 14-H32 h32_gpu.py 경로 CPU 점검 (S3 스펙 1단계 4). 작은 DeBERTa(out/v11/H4/smoke/tiny_base: 층 2·hidden 32, 무작위 가중치), CPU fp32.
숫자(BA)는 의미 없고 코드 경로·군·시드·fold·누수 assert·저장 형식만 봅니다.

S1  전체 크기 산수: fold 0 군별 학습 행·스텝·warmup (C0 2,159/270/27, H32 6,103/764/76, H32sh 4,281/536/53, C0r 2,159/810/81)
    + 붙인 변형의 src_row가 모두 fold 0 학습 행 + 라벨 = 원본 라벨. fold 1~4 H32 행 6,114 / 6,126 / 6,120 / 6,101.
S2  누수 assert: 검증 행의 변형을 끼워 넣은 증강 표로 arm_data를 부르면 AssertionError.
S3  h32_gpu.py p0 하위 프로세스 (H32_SMOKE_STEPS=4): C0:42 H32:42 C0r:42 H32sh:42 C0:1042 H32:1042 -> 군마다 npz·json, 로그 줄
    (행·스텝·배치 seed 42/1042·연산 정밀도·fold·증강 md5), 로짓 [540 × 18] 유한, 섞은 검증판 [540 × 18].
S4  같은 시드 재현: C0:42를 다른 작업 폴더에서 다시 -> 로짓 완전히 같음. C0_42 ≠ C0_1042 (시드가 실제로 쓰임).
S5  merge -> h32_fold0_logits.npz 키 (ids, y, rows, 군_시드, 군_시드_shufval, shufval_changed), rows = oof_v4 fold 0.
S6  NTL_STOP_AT이 지났으면 군을 시작하지 않고 끝 표시를 냄(저장 없음).
사용: nice -n 10 out/v11/H4/smoke/venv/bin/python -I analysis_v14/H32_sent_aug/smoke_cpu.py > analysis_v14/H32_sent_aug/logs/smoke_cpu.log 2>&1
끝 표시 "== H32 SMOKE 끝 ==" (모두 맞음), 실패 "== H32 SMOKE 실패 ==".
"""
import json, math, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SM = ROOT / "out/v14/H32/smoke"
PY = sys.executable
T0 = time.time()
ok = []


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


def env(work, **kw):
    e = dict(os.environ, NTL_INPUT=str(ROOT / "data"), NTL_WORK=str(work), NTL_DEB_MODEL=str(ROOT / "out/v11/H4/smoke/tiny_base"),
             NTL_FOLD_REF=str(ROOT / "analysis_v4/oof_v4.npz"), H32_STAGE1=str(SM / "tiny_stage1.pt"), H32_AUG_DIR=str(ROOT / "out/v14/H32/aug"),
             H32_SMOKE_STEPS="4", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="")
    e.pop("NTL_STOP_AT", None)
    e.update({k: str(v) for k, v in kw.items()})
    return e


def run(args, work, log, **kw):
    work.mkdir(parents=True, exist_ok=True)
    t = time.time()
    p = subprocess.run([PY, "-I", str(HERE / "h32_gpu.py")] + args, env=env(work, **kw), cwd=str(work), capture_output=True, text=True)
    (SM / log).write_text(p.stdout + p.stderr)
    print(f"  하위 프로세스 {' '.join(args)}: 종료 코드 {p.returncode}, {time.time() - t:.0f}초, 로그 {SM / log}", flush=True)
    return p.returncode, p.stdout + p.stderr


def main():
    import numpy as np
    shutil.rmtree(SM, ignore_errors=True)
    SM.mkdir(parents=True)
    # 작은 Stage 1 파일 (노트북 save_deb 형식)
    for k, v in env(SM / "w0").items():
        os.environ[k] = v
    sys.path.insert(0, str(HERE))
    import h32_gpu as G
    (SM / "w0").mkdir()
    g = G.run_cells()
    model, dtok = g["build_deberta"](g["find_deberta"](), g["device"])
    g["WORK_DIR"] = SM
    g["save_deb"](model, "tiny_stage1.pt")
    print("작은 Stage 1 파일:", SM / "tiny_stage1.pt", flush=True)

    # S1 전체 크기 산수
    aug = G.load_aug(g)
    y = g["y"]
    exp = {"C0": (2159, 270, 27), "H32": (6103, 764, 76), "H32sh": (4281, 536, 53), "C0r": (2159, 810, 81)}
    a0, b0 = g["cv_folds"][0]
    for name, (n_exp, s_exp, w_exp) in exp.items():
        texts, labels, src = G.arm_data(g, aug, name, 0)
        ep = G.ARMS[name][1]
        n_steps = ep * math.ceil(math.ceil(len(texts) / 8) / 2)
        warm = max(1, int(n_steps * 0.1))
        check(len(texts) == n_exp and n_steps == s_exp and warm == w_exp and np.isin(src, a0).all() and not np.isin(src, b0).any()
              and (labels == y[src]).all() and texts[:len(a0)] == list(g["train"].text.values[a0]),
              f"S1 {name} fold 0: 행 {len(texts):,} (기대 {n_exp:,}) | 스텝 {n_steps} (기대 {s_exp}) | warmup {warm} (기대 {w_exp}) | "
              f"src_row ⊂ 학습 행, 검증 행 0 | 라벨 = 원본 라벨 | 앞부분 = 원본 순서")
    n14 = [len(G.arm_data(g, aug, "H32", k)[0]) for k in range(1, 5)]
    check(n14 == [6114, 6126, 6120, 6101], f"S1 fold 1~4 H32 행 {n14} (기대 [6114, 6126, 6120, 6101])")

    # S2 누수 assert
    import h32_aug as HA
    vrow = int(b0[0])
    res = {}
    for v in ("shuf", "crop"):
        bad = aug.copy()
        j = bad.index[bad.src_row.isin(a0) & (bad.variant == v)][0]  # 학습 행의 변형 하나의 텍스트를 검증 지문의 변형으로 바꿈
        sents = HA.split_sentences(g["train"].text.values[vrow])
        bad.loc[j, "text"] = " ".join(sents[::-1]) if v == "shuf" else " ".join(sents[:-1])
        try:
            G.arm_data(g, bad, "H32", 0)
            res[v] = False
        except AssertionError as e:
            res[v] = "A4" in str(e)
    check(all(res.values()), f"S2 검증 지문(train 행 {vrow})의 shuf·crop 변형을 학습 행 이름으로 끼우면 arm_data가 AssertionError(A4 내용): {res}")
    sel0 = G.arm_data(g, aug, "H32", 0)[2]
    check(not np.isin(sel0, b0).any(), "S2 정상 표: 붙인 행의 src_row에 검증 행 없음")

    # S3 군 6개 (smoke 4스텝)
    w1 = SM / "w1"
    arms = ["C0:42", "H32:42", "C0r:42", "H32sh:42", "C0:1042", "H32:1042"]
    rc, out = run(["p0"] + arms, w1, "run_p0.log")
    check(rc == 0 and "== H32 GPU DONE ==" in out and "Traceback" not in out, "S3 h32_gpu.py p0 종료 코드 0, 끝 표시, Traceback 없음")
    check("fold별 검증 행 수: [540, 540, 540, 539, 540]" in out and "연산 정밀도 torch.float32" in out and "증강 파일" in out and "-> 같음 | 행 4,942" in out,
          "S3 로그: fold = oof_v4, 연산 정밀도(CPU fp32), 증강 md5 = manifest, 4,942행")
    for a in arms:
        name, seed = a.split(":")
        tag = f"{name}_{seed}"
        f = w1 / f"h32_{tag}_f0.npz"
        info = json.loads((w1 / f"h32_{tag}_f0.json").read_text()) if (w1 / f"h32_{tag}_f0.json").exists() else {}
        line = f"[deb-stage2-fold0-{tag}] 행"
        seed_line = f"배치 seed {42 + G.SEEDS[int(seed)]}(+epoch)"
        okf = f.exists()
        if okf:
            z = np.load(f)
            okf = (z["logits"].shape == (540, 18) and z["shufval"].shape == (540, 18) and np.isfinite(z["logits"]).all()
                   and (z["rows"] == b0).all() and z["logits"].dtype == np.float32)
        lines = [s for s in out.splitlines() if line in s]
        check(okf and lines and seed_line in lines[0] and info.get("seed_offset") == G.SEEDS[int(seed)] and info.get("epochs") == G.ARMS[name][1]
              and len(info.get("curve", [])) >= 2,
              f"S3 {tag}: npz 로짓·섞은 검증판 [540 × 18] fp32 유한, rows = fold 0 | {lines[0].split('] ', 1)[1] if lines else '줄 없음'} | json 곡선 {len(info.get('curve', []))}점")
    ch = np.load(w1 / "h32_shufval_changed_f0.npy")
    zc = np.load(w1 / "h32_C0_42_f0.npz")
    check(ch.dtype == bool and 500 <= ch.sum() < 540, f"S3 섞은 검증판: 섞인 행 {int(ch.sum())} / 540")
    check("A4 누수 0건" in out, "S3 로그에 A4 누수 0건 줄 (H32·H32sh)")

    # S4 재현
    w2 = SM / "w2"
    rc2, out2 = run(["p0", "C0:42"], w2, "run_p0_repeat.log")
    z2 = np.load(w2 / "h32_C0_42_f0.npz")
    z42, z1042 = np.load(w1 / "h32_C0_42_f0.npz"), np.load(w1 / "h32_C0_1042_f0.npz")
    check(rc2 == 0 and np.array_equal(z2["logits"], z42["logits"]) and np.array_equal(z2["shufval"], z42["shufval"]),
          "S4 같은 시드(C0:42)를 다시 돌리면 로짓·섞은 검증판 로짓이 완전히 같음")
    check(not np.array_equal(z42["logits"], z1042["logits"]), f"S4 C0_42 ≠ C0_1042 (최대 차이 {np.abs(z42['logits'] - z1042['logits']).max():.2e})")

    # S5 merge
    rc3, out3 = run(["merge", str(w1)], w1, "merge.log")
    zm = np.load(w1 / "h32_fold0_logits.npz")
    keys = {"ids", "y", "rows", "shufval_changed"} | {a.replace(":", "_") for a in arms} | {a.replace(":", "_") + "_shufval" for a in arms}
    check(rc3 == 0 and set(zm.files) == keys and (zm["rows"] == b0).all() and (zm["ids"] == g["train"].id.astype(str).values[b0]).all()
          and np.array_equal(zm["H32_42"], np.load(w1 / "h32_H32_42_f0.npz")["logits"]),
          f"S5 merge 키 {sorted(zm.files)}, rows·ids = oof_v4 fold 0")

    # S6 멈춤
    w3 = SM / "w3"
    rc4, out4 = run(["p0", "C0:42"], w3, "run_stop.log", NTL_STOP_AT=time.time() - 1)
    check(rc4 == 0 and "멈춤: NTL_STOP_AT이 지나 C0_42 fold 0부터 하지 않습니다." in out4 and not (w3 / "h32_C0_42_f0.npz").exists(),
          "S6 NTL_STOP_AT이 지났으면 군을 시작하지 않음, 저장 없음, 종료 코드 0")
    print(f"점검 {sum(ok)}/{len(ok)} 맞음 | {(time.time() - T0) / 60:.1f}분", flush=True)
    print("== H32 SMOKE 끝 ==" if all(ok) else "== H32 SMOKE 실패 ==", flush=True)
    if not all(ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
