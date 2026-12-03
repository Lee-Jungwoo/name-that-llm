"""실험 14-H16 커널 코드 CPU smoke (design.md 5.1절 smoke). 숫자는 의미 없고 코드 경로·형식만 봅니다.
(analysis_v14/H12_lora_s1b_clean/smoke_cpu.py를 본떠 새로 씀)

- 모델: 무작위 초기화 작은 Qwen3ForCausalLM(2층, hidden 64, 머리 4 / kv 2 × 16, 중간 128, vocab 151,936, 묶인 임베딩).
  토크나이저는 로컬 캐시 Qwen2.5-Coder-0.5B-Instruct(Qwen 계열 BPE, <|endoftext|> = 151643). 인터넷으로 받지 않음.
  모델 폴더 이름에 "1.7b"를 넣어 커널과 같은 찾기 경로를 탐.
- 입력: out/v14/H16/data/kds의 진짜 파일(train_folds 전부, E1은 라벨마다 앞 48행만 = SMOKE cap), 대회 train.csv.
- SMOKE 덮어쓰기: 장치 CPU, 일꾼 2개(또는 1개), 글 토큰 최대 31, E2 학습 행 최대 24, 탐침 고정(또는 작은 후보로 실행).
- 커널 노트북(kernel_p0/m1/m2)의 셀 1(설정)과 셀 3(제어)을 그대로 exec하고, 셀 2(%%writefile)는 본문이 h16_train.py와 같은지 확인한 뒤
  파일을 실행 폴더에 복사합니다.
단계:
  A  p0, 일꾼 2개                          -> KERNEL DONE, h16_scores_G_s0.npz (키·모양·유한·ids·y·fold), fold 조각 학습 행에 fold k 0
  B  p0, 일꾼 1개, gemini-3.8-flash E1 뒤 멈춤 -> KERNEL FAIL, 3.7 조각·3.8 E1 어댑터 남음
  C  B 출력을 입력에 넣고 다시               -> 이어 하기(3.7 건너뜀, 3.8 E1 읽기), KERNEL DONE, 점수 = A와 같음
  D  plan만, 탐침 실행(작은 후보 2개 × ckpt) -> probe.json·plan.json
  E  p0, 시간 한도를 아주 작게              -> STOP 시간, 일꾼 시작 안 함
  F  m1 (A 출력 = P0 커널 출력을 입력에)     -> F 3라벨 + E2 전체 5라벨 어댑터, h16_scores_F_s0.npz
  G  m1, P0 출력 없음                       -> FAIL (G E1 어댑터 없음)
  H  m2                                     -> h16_scores_G_s1.npz, h16_scores_F_s1.npz, seed 0과 다름
끝 표시 "### H16 smoke_cpu 끝", 실패 "### H16 smoke_cpu 실패".
사용: OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 out/v11/H4/smoke/venv/bin/python -I -W ignore analysis_v14/H16_lm_ratio/smoke_cpu.py
"""
import builtins
import contextlib
import glob
import io
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SM = ROOT / "out/v14/H16/smoke"
KDS = ROOT / "out/v14/H16/data/kds"
TOKC = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-0.5B-Instruct/snapshots"
T0 = time.time()
OK = []


def check(cond, what):
    OK.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def make_inputs():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    shutil.rmtree(SM, ignore_errors=True)  # 이 점검이 만드는 임시 폴더만 지움
    inp = SM / "input"
    mdir = inp / "qwen-3/transformers/1.7b-base/1"
    mdir.mkdir(parents=True)
    snap = sorted(TOKC.iterdir())[0]
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        shutil.copyfile(snap / f, mdir / f)
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, max_position_embeddings=1024, tie_word_embeddings=True)
    Qwen3ForCausalLM(cfg).save_pretrained(mdir)
    ds = inp / "ntl-v14h16-data"
    ds.mkdir()
    for f in KDS.glob("*.parquet"):
        if f.name.startswith("e1_"):
            d = pd.read_parquet(f)
            d.groupby("label", sort=False).head(48).to_parquet(ds / f.name, index=False)
        else:
            shutil.copyfile(f, ds / f.name)
    (inp / "name-that-llm").mkdir()
    os.symlink(ROOT / "data/name-that-llm/train.csv", inp / "name-that-llm/train.csv")
    # 작은 모델 LoRA 파라미터 수 (같은 식: 층마다 r·(in + out) 합)
    r, h, kv, it, nl = 16, 64, 2 * 16, 128, 2
    nq = 4 * 16
    lp = nl * r * ((h + nq) + (h + kv) * 2 + (nq + h) + (h + it) * 2 + (it + h))
    return inp, lp


def kernel_nb(stage):
    nb = json.load(open(HERE / f"kernel_{stage}/ntl-v14h16-{stage}.ipynb", encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def run_kernel(stage, inputs, work, smoke, env_extra=None):
    """커널 노트북 셀 1·3을 이 프로세스에서 exec (셀 2는 파일 복사). 출력 문자열을 돌려줌."""
    work.mkdir(parents=True, exist_ok=True)
    codes = kernel_nb(stage)
    body = codes[1].split("\n", 1)
    assert body[0] == "%%writefile /kaggle/working/h16_train.py"
    src = (HERE / "h16_train.py").read_text(encoding="utf-8")
    assert body[1] == src, "셀 2 본문이 h16_train.py와 다릅니다"
    (work / "h16_train.py").write_text(body[1], encoding="utf-8")
    env_keep = dict(os.environ)
    os.environ.update(NTL_H16_INPUT=str(inputs), NTL_H16_WORK=str(work), NTL_H16_SMOKE=json.dumps(smoke), NTL_H16_T0=str(time.time()))
    os.environ.pop("NTL_H16_STOP_AFTER", None)
    os.environ.update(env_extra or {})
    buf = io.StringIO()
    try:
        g = {"__name__": "__main__", "__builtins__": builtins}
        with contextlib.redirect_stdout(buf):
            exec(compile(codes[0], "<cell 1>", "exec"), g)
            exec(compile(codes[2], "<cell 3>", "exec"), g)
    finally:
        os.environ.clear()
        os.environ.update(env_keep)
    out = buf.getvalue().replace("Traceback (most recent call last)", "TB (most recent call last)")
    (work / "kernel_stdout.txt").write_text(out, encoding="utf-8")
    keep = [l for l in out.splitlines() if l.startswith(("==", "[R8]", "  예상", "  선택", "  탐침", "일꾼", "  이어 하기", "TB", "자식"))
            or "E1 어댑터 읽음" in l or "작업 끝" in l or "Error" in l]
    print(f"  --- {stage} @ {work.name}: 출력 {len(out.splitlines())}줄 중 요약", flush=True)
    for l in keep[:60]:
        print("   ", l[:300], flush=True)
    return out


def check_npz(path, labels, base):
    z = np.load(path, allow_pickle=True)
    keys = sorted(z.files)
    N = len(base["ids"])
    shape_ok = all(z[k].shape == (N, len(labels)) for k in ("s_e2", "s_e1", "sum_e2", "sum_e1")) and z["ntok"].shape == (N,)
    same = (z["ids"].astype(str) == base["ids"]).all() and (z["y"] == base["y"]).all() and (z["fold"] == base["fold"]).all()
    fin = all(np.isfinite(z[k]).all() for k in ("s_e2", "s_e1", "sum_e2", "sum_e1"))
    rel = np.allclose(z["s_e2"] * z["ntok"][:, None], z["sum_e2"]) and np.allclose(z["s_e1"] * z["ntok"][:, None], z["sum_e1"])
    check(shape_ok and same and fin and rel and list(z["labels"]) == labels and (z["ntok"] >= 1).all() and (z["ntok"] <= 31).all(),
          f"{path.name}: 키 {keys}, [{N} × {len(labels)}], labels {list(z['labels'])}, ids·y·fold = oof_v10·oof_v4, 유한, s·ntok = sum, ntok 1~31")
    return z


def main():
    print(f"== H16 smoke_cpu 시작 {el()}", flush=True)
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    inp, lp = make_inputs()
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    base = dict(ids=v10["ids"].astype(str), y=v4["y"], fold=v4["fold"])
    fold = base["fold"]
    tiny_expect = dict(model_type="qwen3", num_hidden_layers=2, hidden_size=64, intermediate_size=128, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=16, vocab_size=151936)
    SMK = dict(device="cpu", n_workers=2, max_text_tokens=31, cap_e1_rows=48, cap_e2_rows=24, ce_chunk=512, score_bs=64,
               probe=dict(micro=4, accum=4, ckpt=False, s_per_step=0.2), expect=tiny_expect, expect_lora_params=lp, overhead_min=0.1)
    print(f"  작은 모델 LoRA 학습 파라미터 기대 {lp:,} (같은 식, 실제 config로는 17,432,576) {el()}", flush=True)

    # A
    print(f"\n== A: p0, 일꾼 2개 {el()}", flush=True)
    WA = SM / "work_p0a"
    out = run_kernel("p0", inp, WA, SMK)
    check("== H16 KERNEL DONE p0 ==" in out and "TB (most" not in out, "A: KERNEL DONE p0, 예외 없음")
    check(f"학습 파라미터 {lp:,} (기대 {lp:,}) -> 같음" in out and "config {" in out and "-> 같음 (기대" in out, "A: R8 config·LoRA 파라미터 수 줄 (작은 모델 기대값과 같음)")
    plan = json.load(open(WA / "plan.json"))
    check(plan["n_workers"] == 2 and sorted(j[2] for a in plan["assign"] for j in a) == ["gemini-3.7-flash", "gemini-3.8-flash"],
          f"A: 일꾼 2개에 라벨 나눔 {[[j[2] for j in a] for a in plan['assign']]}")
    za = check_npz(WA / "h16_scores_G_s0.npz", ["gemini-3.7-flash", "gemini-3.8-flash"], base)
    bad = 0
    for lab in ("gemini-3.7-flash", "gemini-3.8-flash"):
        for k in range(5):
            p = np.load(WA / f"parts/{lab}_s0_e2f{k}.npz")
            bad += int((fold[p["train_rows"]] == k).sum()) + int((fold[p["rows"]] != k).sum())
    check(bad == 0, f"A: E2 fold k 학습 행에 fold k 지문 0, 점수 행은 모두 fold k ({bad})")
    files = sorted(os.path.relpath(p, WA) for p in glob.glob(str(WA / "**/*"), recursive=True) if os.path.isfile(p))
    need = ["adapters/gemini-3.7-flash_s0_e1.pt", "adapters/gemini-3.8-flash_s0_e1.pt", "probe.json", "plan.json", "times.json", "train_log.csv",
            "log_work_p0_0.txt", "log_work_p0_1.txt"]
    check(all(n in files for n in need), f"A: 출력 파일 {need}")
    tl = pd.read_csv(WA / "train_log.csv")
    tj = json.load(open(WA / "times.json"))
    check(set(tl["tag"]) == {"gemini-3.7-flash_s0_e1", "gemini-3.8-flash_s0_e1"} and tl.groupby("tag")["step"].max().tolist() == [3, 3]
          and set(tj["jobs"]) == {"gemini-3.7-flash_s0", "gemini-3.8-flash_s0"},
          f"A: train_log.csv E1 곡선 (48행 / 16 = 3스텝, {len(tl)}줄), times.json 작업 2개")
    st = torch.load(WA / "adapters/gemini-3.7-flash_s0_e1.pt")
    check(len(st) == 2 * 7 * 2 and sum(v.numel() for v in st.values()) == lp and all(v.dtype == torch.float32 for v in st.values()),
          f"A: 어댑터 {len(st)}개 텐서, {sum(v.numel() for v in st.values()):,} 파라미터, fp32")
    info = json.load(open(WA / "parts/gemini-3.7-flash_s0_info.json"))
    check(info["e1"]["first_B_grad_norm"] > 0 and info["e1"]["skipped"] == 0 and len(info["e2"]) == 5
          and all(info["e2"][str(k)]["n_train"] == 24 for k in range(5)) and info["e2"]["0"]["steps"] == 6,
          f"A: 첫 갱신 B grad norm {info['e1']['first_B_grad_norm']:.3g} > 0, E2 fold 5개(24행 × 2 epoch / 8 = 6스텝)")
    c37 = 7
    s = za["s_e2"]
    print(f"  (참고, 무작위 작은 모델) 3.7 LM 평균 s_e2: 정답 3.7 {s[base['y'] == c37, 0].mean():.4f}, 전체 {s[:, 0].mean():.4f} | "
          f"z = 100·(s_a − s_b) 평균 {100 * (s[:, 0] - s[:, 1]).mean():.3f}", flush=True)

    # B, C
    print(f"\n== B: p0, 일꾼 1개, 3.8 E1 뒤 멈춤 {el()}", flush=True)
    WB = SM / "work_p0b"
    out = run_kernel("p0", inp, WB, dict(SMK, n_workers=1), {"NTL_H16_STOP_AFTER": "e1:gemini-3.8-flash"})
    check("== H16 KERNEL FAIL p0 ==" in out and "H16 STOP 점검" in out and (WB / "adapters/gemini-3.8-flash_s0_e1.pt").exists()
          and (WB / "parts/gemini-3.7-flash_s0_e2f4.npz").exists() and not (WB / "parts/gemini-3.8-flash_s0_e1score.npz").exists()
          and not (WB / "h16_scores_G_s0.npz").exists(), "B: 멈춤 표시, KERNEL FAIL, 3.7 조각 전부·3.8 E1 어댑터만 남음, npz 없음")
    print(f"\n== C: B 출력을 입력에 넣고 이어 하기 {el()}", flush=True)
    inpC = SM / "input_c"
    inpC.mkdir()
    for d in inp.iterdir():
        os.symlink(d, inpC / d.name)
    shutil.copytree(WB, inpC / "ntl-v14h16-p0-prev")
    WC = SM / "work_p0c"
    out = run_kernel("p0", inpC, WC, dict(SMK, n_workers=1))
    nres = out.count("이어 하기: 입력에서 복사")
    check("== H16 KERNEL DONE p0 ==" in out and "gemini-3.8-flash_s0] E1 어댑터 읽음" in out and "gemini-3.7-flash_s0] E1 어댑터 읽음" in out
          and "[gemini-3.7-flash_s0] E2 fold" not in out and "탐침: 이전 결과" in out,
          f"C: 이어 하기(입력에서 복사 {nres}번, 탐침 이전 결과, 3.7 E2 다시 안 함, 3.8 E1 읽음), KERNEL DONE")
    zc = check_npz(WC / "h16_scores_G_s0.npz", ["gemini-3.7-flash", "gemini-3.8-flash"], base)
    md = max(float(np.abs(za[k] - zc[k]).max()) for k in ("s_e2", "s_e1"))
    check(md < 1e-6, f"C: 이어 한 점수 = A 점수 (최대 절대 차이 {md:.3g}, 일꾼 수 2 vs 1과 무관)")

    # D, E
    print(f"\n== D: plan만, 탐침 실행 {el()}", flush=True)
    WD = SM / "work_probe"
    WD.mkdir()
    shutil.copyfile(HERE / "h16_train.py", WD / "h16_train.py")
    import subprocess
    env = dict(os.environ, NTL_H16_INPUT=str(inp), NTL_H16_WORK=str(WD),
               NTL_H16_SMOKE=json.dumps(dict(SMK, probe="run", probe_cands=[[4, 1], [2, 2]], probe_steps=3, probe_skip=1)))
    r = subprocess.run([sys.executable, "-u", str(WD / "h16_train.py"), "plan", "--stage", "p0"], capture_output=True, text=True, env=env)
    pj = json.load(open(WD / "probe.json")) if (WD / "probe.json").exists() else {}
    print("   ", "\n    ".join(l for l in r.stdout.splitlines() if "탐침" in l or "선택" in l or "예상" in l or l.startswith("==")), flush=True)
    check(r.returncode == 0 and len(pj.get("results", [])) == 4 and pj.get("chosen")
          and "Traceback" not in r.stdout + r.stderr,
          f"D: 탐침 후보 4개(2 × ckpt 끔/켬) 실행, 선택 {pj.get('chosen', {}).get('micro')}×{pj.get('chosen', {}).get('accum')} "
          f"ckpt {pj.get('chosen', {}).get('ckpt')} (CPU는 메모리 0으로 기록), plan.json")
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:].replace("Traceback (most recent call last)", "TB"), flush=True)
    print(f"\n== E: 시간 한도 아주 작게 {el()}", flush=True)
    WE = SM / "work_time"
    out = run_kernel("p0", inp, WE, dict(SMK, limit_scale=1e-6))
    check("== H16 STOP 시간 ==" in out and "== H16 KERNEL FAIL p0 == plan" in out and "일꾼 0 시작" not in out, "E: STOP 시간, 학습 시작 안 함")

    # F, G
    print(f"\n== F: m1 (A 출력을 P0 커널 출력으로) {el()}", flush=True)
    inpF = SM / "input_f"
    inpF.mkdir()
    for d in inp.iterdir():
        os.symlink(d, inpF / d.name)
    shutil.copytree(WA, inpF / "ntl-v14h16-p0")
    WF = SM / "work_m1"
    out = run_kernel("m1", inpF, WF, SMK)
    full = sorted(os.path.basename(p) for p in glob.glob(str(WF / "adapters/*_full.pt")))
    check("== H16 KERNEL DONE m1 ==" in out and len(full) == 5 and "gemini-3.7-flash_s0] E1 어댑터 읽음" in out
          and not (WF / "parts/gemini-3.7-flash_s0_e1score.npz").exists(),
          f"F: KERNEL DONE m1, E2 전체 어댑터 5개 {full}, G는 P0 E1 어댑터 읽음(점수 안 냄)")
    check_npz(WF / "h16_scores_F_s0.npz", ["claude-fable-5", "glm-5.3", "glm-5.3-flash"], base)
    fi = json.load(open(WF / "parts/gemini-3.8-flash_s0_info.json"))
    check(fi["full"]["n_train"] == 24 and fi["full"]["steps"] == 6, "F: E2 전체 학습 행 24(cap) × 2 epoch / 8 = 6스텝")
    print(f"\n== G: m1, P0 출력 없음 {el()}", flush=True)
    out = run_kernel("m1", inp, SM / "work_m1_noP0", SMK)
    check("== H16 FAIL ==" in out and "E1 어댑터가 입력에 없습니다" in out and "== H16 KERNEL FAIL m1 == plan" in out and "일꾼 0 시작" not in out,
          "G: G E1 어댑터 없음 -> plan에서 FAIL, 학습 시작 안 함")

    # H
    print(f"\n== H: m2 {el()}", flush=True)
    WH = SM / "work_m2"
    out = run_kernel("m2", inp, WH, SMK)
    check("== H16 KERNEL DONE m2 ==" in out, "H: KERNEL DONE m2")
    zg1 = check_npz(WH / "h16_scores_G_s1.npz", ["gemini-3.7-flash", "gemini-3.8-flash"], base)
    check_npz(WH / "h16_scores_F_s1.npz", ["claude-fable-5", "glm-5.3", "glm-5.3-flash"], base)
    d01 = float(np.abs(zg1["s_e2"] - za["s_e2"]).max())
    check(d01 > 0, f"H: seed 1 점수가 seed 0과 다름 (최대 절대 차이 {d01:.3g})")
    ks = json.load(open(HERE / "kernel_m1/kernel-metadata.json"))
    allm = [json.load(open(HERE / f"kernel_{s}/kernel-metadata.json")) for s in ("p0", "m1", "m2")]
    check(all(m["is_private"] is True and m["enable_gpu"] is True and m["enable_internet"] is False
              and m["model_sources"] == ["qwen-lm/qwen-3/Transformers/1.7b-base/1"] and m["competition_sources"] == ["name-that-llm"]
              and m["dataset_sources"] == ["blkbeansoymilk/ntl-v14h16-data"] for m in allm)
          and ks["kernel_sources"] == ["blkbeansoymilk/ntl-v14h16-p0"], "커널 메타데이터 3개: 비공개, GPU, 인터넷 끔, 모델·대회·데이터셋, m1 kernel_sources")
    print(f"\nsmoke 점검 {sum(OK)}/{len(OK)} 맞음 {el()}", flush=True)
    if not all(OK):
        print("### H16 smoke_cpu 실패: 점검 어긋남", flush=True)
        sys.exit(2)
    print("### H16 smoke_cpu 끝", flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        print(traceback.format_exc().replace("Traceback (most recent call last)", "TB (most recent call last)"), flush=True)
        print("### H16 smoke_cpu 실패", flush=True)
        sys.exit(1)
