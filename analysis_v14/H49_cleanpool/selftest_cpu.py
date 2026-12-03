"""실험 14-H49 CPU selftest (GPU 쓰기 전). 작은 DeBERTa(out/v11/H4/smoke/tiny_base, 가중치 없음 -> from_config)로 점검합니다.
  (a) 군 데이터 만들기가 결정적인가: build_arms() 두 번 -> 모든 배열 같음, 그리고 저장된 out/v14/H49/arms.npz와 같음.
  (b) 짝 초기화 R5: 두 군 시작 모델(같은 시드)의 가중치·0스텝 검증 손실·BA가 같음 (h49_gpu.Run.r5_precheck + 두 군 곡선 0스텝 줄).
  (c) Stage 1 -> 저장 -> 1b -> Stage 2 흐름이 작은 데이터(군마다 48행, Stage 2 64행, 검증 64행)로 끝까지 도는가, 이어 하기
      (1회: H49만 -> 2회: H49 건너뛰고 C -> 3회: 모두 건너뜀, 로짓 그대로).
  (d) 평가 R6: h49_p0_eval.py --selftest (H49 = C) -> 모든 Δ 0, 고침 = 망침 = 0.
작업 폴더: out/v14/H49/selftest_tiny/ (새 폴더; 이 스크립트가 만든 파일만 다시 쓸 때 지웁니다).
끝 표시 "### H49 selftest_cpu 끝 (모두 맞음)", 실패 "### H49 selftest_cpu 실패".
사용: CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PY -I -W ignore analysis_v14/H49_cleanpool/selftest_cpu.py
"""
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
WORK = ROOT / "out/v14/H49/selftest_tiny"
TINY = ROOT / "out/v11/H4/smoke/tiny_base"
OK = {}


def say(*a):
    print("[selftest]", *a, flush=True)


def check(name, cond, detail=""):
    OK[name] = bool(cond)
    say(f"{name}: {detail} -> {'맞음' if cond else '틀림'}")


def part_a():
    import numpy as np
    import h49_data as HD
    r1 = HD.build_arms(say=lambda *a: None)
    r2 = HD.build_arms(say=lambda *a: None)
    a1, a2 = r1["arrays"], r2["arrays"]
    same = all(np.array_equal(a1[k], a2[k]) for k in a1)
    check("(a) build_arms 두 번 같음", same, f"N {int(a1['N']):,} / {int(a2['N']):,}, 키 {len(a1)}개")
    p = ROOT / "out/v14/H49/arms.npz"
    if p.exists():
        z = np.load(p)
        same_saved = all(np.array_equal(z[k], a1[k]) for k in a1)
        check("(a) 저장된 arms.npz와 같음", same_saved, f"{p.name} md5 {HD.md5(p)}")
    frames, N = HD.arm_frames(p, say=say)
    check("(a) arm_frames 다시 읽기 (digest·라벨 같음)", len(frames["H49"]) == len(frames["C"]) == N, f"N {N:,}")
    return frames


def part_bc(frames):
    import numpy as np
    import h49_gpu as G
    import shutil
    if WORK.exists():
        shutil.rmtree(WORK)  # 이 스크립트가 만든 점검 폴더만
    WORK.mkdir(parents=True)
    small = {a: frames[a].iloc[np.r_[0:24, len(frames[a]) - 24:len(frames[a])]].reset_index(drop=True) for a in frames}
    ctx = dict(mode="selftest", build_dir=TINY, arms_frames=small, N=48, device="cpu", require_cuda=False, work=WORK, val_n=64, s2_n=64,
               check_base=False, tok_check=False, seeds=(42, 1042))
    t = time.time()
    R1 = G.run_p0(dict(ctx, arms=["H49"]))
    k1 = sorted(k for k in R1.arrs if k not in ("ids", "y", "rows"))
    check("(c) 1회(H49만) 로짓 키", k1 == ["H49_1042", "H49_42", "S1_H49", "S1b_H49"], f"{k1} | {time.time() - t:.0f}초")
    check("(b) R5 사전 점검", R1.info["r5_pre"]["ok"], str(R1.info["r5_pre"]))
    files = sorted(p.name for p in WORK.iterdir())
    check("(c) Stage 1·1b 가중치 저장, 체크포인트 없음", "ntl_deb_v14h49_H49_stage1.pt" in files and "ntl_deb_v14h49_H49_stage1b.pt" in files
          and not any(f.endswith("_ckpt.pt") for f in files), str(files))
    gck = [v.get("grad_ckpt") for v in R1.info["arms"]["H49"].values() if isinstance(v, dict)]
    check("(c) grad ckpt 확인 기록 (학습 모드에서 켬)", all(g and g["ok"] for g in gck) and len(gck) == 4, str([g and g["n_on"] for g in gck]))
    h49_before = {k: R1.arrs[k].copy() for k in k1}
    t = time.time()
    R2 = G.run_p0(dict(ctx, arms=["H49", "C"]))
    k2 = sorted(k for k in R2.arrs if k not in ("ids", "y", "rows"))
    check("(c) 2회(H49 건너뜀 + C) 로짓 키", k2 == sorted(k1 + ["C_42", "C_1042", "S1_C", "S1b_C"]), f"{k2} | {time.time() - t:.0f}초")
    check("(c) 2회에서 H49 로짓 그대로", all(np.array_equal(h49_before[k], R2.arrs[k]) for k in k1))
    r5 = R2.info.get("R5", {})
    check("(b) R5 두 군 Stage 1 0스텝 검증 같음", r5.get("ok"), f"d_loss {r5.get('d_loss')} d_ba {r5.get('d_ba')}")
    check("(c) 두 군 로짓이 다름 (데이터가 다르면 학습 결과가 다름)", not np.array_equal(R2.arrs["H49_42"], R2.arrs["C_42"]))
    md5_before = G.md5(R2.npz)
    R3 = G.run_p0(dict(ctx, arms=["H49", "C"]))
    check("(c) 3회 모두 건너뜀, npz 로짓 같음", all(np.array_equal(R2.arrs[k], R3.arrs[k]) for k in k2), f"npz md5 {md5_before} -> {G.md5(R3.npz)}")
    fin = [all(np.isfinite(R3.arrs[k]).all() for k in k2)]
    check("(c) 로짓 NaN/inf 없음", all(fin))


def part_d():
    py = sys.executable
    for d, nm in ((WORK, "tiny 로짓"), (None, "기본 폴더(로짓 없으면 V11)")):
        cmd = [py, "-I", "-W", "ignore", str(HERE / "h49_p0_eval.py"), "--selftest", "--R", "2"] + (["--dir", str(d)] if d else [])
        r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="4"))
        tail = [ln for ln in r.stdout.splitlines() if "R6 " in ln or "###" in ln or "P0 입력 줄" in ln]
        for ln in tail:
            say("  eval:", ln)
        check(f"(d) 평가 R6 ({nm})", r.returncode == 0 and any("R6 모든 H49 = C" in ln and ln.endswith("맞음") for ln in tail),
              f"종료 코드 {r.returncode}" + ("" if r.returncode == 0 else " | " + r.stdout[-800:] + r.stderr[-800:]))


if __name__ == "__main__":
    try:
        frames = part_a()
        part_bc(frames)
        part_d()
        bad = [k for k, v in OK.items() if not v]
        say(f"결과: {len(OK) - len(bad)}/{len(OK)} 맞음" + (f" | 틀림 {bad}" if bad else ""))
        print("### H49 selftest_cpu 끝 (모두 맞음)" if not bad else "### H49 selftest_cpu 실패", flush=True)
        sys.exit(0 if not bad else 1)
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print("### H49 selftest_cpu 실패", flush=True)
        sys.exit(1)
