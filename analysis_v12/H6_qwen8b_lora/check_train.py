"""v12-H6 학습 점검 T1~T9 (설계 4.4절): Kaggle 커널 로그(K1·K1b·K2)와 산출물을 읽어 확인합니다. CPU만, 몇 초.

사용: .venv/bin/python -I analysis_v12/H6_qwen8b_lora/check_train.py k1 <K1 출력 폴더> [<K1b 출력 폴더>]
      .venv/bin/python -I analysis_v12/H6_qwen8b_lora/check_train.py k2 <K2 출력 폴더>
로그: 폴더 안의 *.log 중 Kaggle `kernels output`의 <커널>.log(JSON 줄 목록이면 풀어서 읽음). K2는 h6_stage2_gpu{0,1}.log도 읽습니다.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODE, DIRS = sys.argv[1], [Path(p) for p in sys.argv[2:]]
TAG = "v12h6_8b"
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} | {detail}")


def read_log(d):
    out = []
    for p in sorted(d.glob("*.log")):
        if p.name.startswith("h6_stage2_gpu"):
            continue
        raw = p.read_text(encoding="utf-8", errors="replace")
        try:
            out.append("".join(e.get("data", "") for e in json.loads(raw)))
        except ValueError:
            out.append(raw)
    return "\n".join(out)


if MODE == "k1":
    texts = [read_log(d) for d in DIRS]
    text = "\n".join(texts)
    print(f"K1 로그: {[str(d) for d in DIRS]} ({len(text):,}자)")
    m = re.findall(r"StratifiedGroupKFold가 Kaggle 커널 분할과 같은가: (\w+) \| scikit-learn (\S+)", text)
    check("T1 fold 분할", m and all(v == "True" for v, _ in m), m)
    t2 = re.findall(r"T2 백본 config: hidden_size (\d+) / num_hidden_layers (\d+) / 남긴 층 (\d+) / LoRA 층 (\d+)", text)
    check("T2 config 4096 / 36 / 18 / 72", t2 and all(t == ("4096", "36", "18", "72") for t in t2), t2)
    print("  " + "\n  ".join(re.findall(r"base=\S+.*", text)[:2] + re.findall(r"GPU: .*", text)[:2]))
    t3 = re.search(r"Stage 1 데이터 \(sample\): ([\d,]+)행 \| 라벨별 최소 ([\d,]+) / 최대 ([\d,]+)", texts[0])
    w = re.search(r"Stage 1 행 가중치\(라벨 균형\): 최소 ([\d.]+) / 최대 ([\d.]+) / 평균 ([\d.]+)", texts[0])
    dr = re.search(r"train prompt_id와 같은 풀 행 (\d+)개를 뺍니다", texts[0])
    check("T3 Stage 1 행 수 ≤ 45,000, 라벨별 2,500 안팎, 가중치 1 안팎",
          t3 and int(t3.group(1).replace(",", "")) <= 45000 and int(t3.group(2).replace(",", "")) >= 2450 and w and float(w.group(2)) <= 1.02,
          f"{t3.group(0) if t3 else None} | {w.group(0) if w else None} | 제외 {dr.group(1) if dr else None}행")
    # 탐침 (T9)
    for l in re.findall(r"\[probe\] .*", texts[0]):
        print("  " + l)
    for d in DIRS[:1]:
        pj = d / "probe.json"
        if pj.exists():
            p = json.load(open(pj))
            print("  probe.json:", json.dumps({k: v for k, v in p.items() if k != "candidates"}, ensure_ascii=False))
            print("  | 후보 | 마이크로 배치 x 누적 | checkpointing | OOM | 최대 메모리(가장 긴 배치) GiB | 갱신 20번 뒤 GiB | s/스텝 |")
            for r in p["candidates"]:
                f = lambda v, fmt: "-" if v is None else format(v, fmt)
                print(f"  | {r['name']} | {r['batch_size']} x {r['grad_accum']} | {r['grad_ckpt']} | {r['oom']} | {f(r['peak_gib'], '.2f')} | "
                      f"{f(r['peak_all_gib'], '.2f')} | {f(r['s_per_step'], '.3f')} |")
            ok_c = [r for r in p["candidates"] if not r["oom"] and r["peak_gib"] is not None and r["peak_gib"] <= 14.0]
            best = min((r["s_per_step"] for r in ok_c), default=None)
            want = next((r["name"] for r in ok_c if r["s_per_step"] <= best * 1.05), None) if ok_c else None
            check("T9 탐침 고른 설정 = 3.3절 규칙", p["chosen"] == want or (p["chosen"] is None and p.get("est_stage1_h") is None),
                  f"고름 {p['chosen']} / 규칙 {want} | 예상 Stage 1 {p.get('est_stage1_h')}시간")
    g = re.findall(r"\[stage1\] 첫 갱신 LoRA B grad norm ([\d.e+-]+|nan|inf) .*", text)
    check("LoRA B grad norm > 0 (첫 갱신)", g and all(v not in ("nan",) and float(v) > 0 for v in g), g)
    done = re.findall(r"\[stage1\] 완료: (\d+)스텝, 비정상 손실로 건너뜀 (\d+)회, ([\d.]+)분", text)
    n_steps = re.findall(r"\[stage1\] \d+/(\d+) loss", text)
    inc = "== H6 STAGE1 INCOMPLETE ==" in texts[-1]
    check("T4 Stage 1 스텝 수 / 건너뜀 < 1% / 마지막 실행에 STAGE1 미완료 없음",
          done and abs(int(done[-1][0]) - 5625) <= 10 and int(done[-1][1]) < 0.01 * int(done[-1][0]) and not inc,
          f"완료 {done} | 전체 스텝 {sorted(set(n_steps))} | 마지막 실행 미완료 {inc}")
    rs = re.findall(r"\[stage1\] 체크포인트에서 이어 하기: .*", text)
    if rs:
        print("  이어 하기:", rs)
    b1 = re.findall(r"stage1 fold 0 BA: ([\d.]+)", text)
    check("T5 Stage 1 fold 0 BA ≥ 0.45", b1 and float(b1[-1]) >= 0.45, b1)
    vals = re.findall(r"\[stage1-val\] (\d+)/(\d+) \((\d+)%\) \| fold 0 검증 손실 ([\d.]+) \| BA ([\d.]+) \| ([\d.]+)분 걸림", text)
    print(f"  Stage 1 검증 점 {len(vals)}개 (스텝 / 손실 / BA / 걸린 분):")
    for v in vals:
        print(f"    {v[0]}/{v[1]} ({v[2]}%) 손실 {v[3]} BA {v[4]} | {v[5]}분")
    loss = re.findall(r"\[stage1\] (\d+)/(\d+) loss ([\d.]+) \| ([\d.]+)분", text)
    if loss:
        pick = [loss[int(i)] for i in np.linspace(0, len(loss) - 1, 10).round().astype(int)]
        print("  Stage 1 학습 손실 곡선 10점 (스텝 / 이동 평균 손실 / 분): " + "; ".join(f"{s}: {l} ({t}분)" for s, _, l, t in pick))
    print("  " + "\n  ".join(re.findall(r"Stage 1 GPU 메모리 최대 사용량: .*", text)))
    for d in DIRS:
        files = sorted((p.name, p.stat().st_size) for p in d.iterdir() if p.is_file())
        print(f"  {d} 파일: {files}")
    st = [d / f"ntl_lora_{TAG}_stage1.pt" for d in DIRS if (d / f"ntl_lora_{TAG}_stage1.pt").exists()]
    check("Stage 1 가중치 파일", len(st) == 1, st)
    if st:
        import torch
        ck = torch.load(st[0], map_location="cpu", weights_only=True)
        print("  Stage 1 가중치:", st[0], "| 텐서", len(ck["state"]), "| cfg", {k: ck["cfg"][k] for k in
              ("lora_file_tag", "lora_pool_mode", "lora_pool_per_label", "batch_size", "grad_accum", "lora_grad_ckpt", "keep_layers")})
    rows = DIRS[0] / f"ntl_lora_{TAG}_stage1_rows.npz"
    if rows.exists():
        print(f"  T7: Stage 1 표본 md5 {len(np.load(rows)['md5']):,}행 (v4 표본과의 겹침은 cpu_check 로컬 재현: 44,984행 중 44,984행)")
    m = re.findall(r"== H6 STAGE1 (DONE|INCOMPLETE|FAIL) ==", text)
    print("  끝 표시 줄:", m)
elif MODE == "k2":
    d = DIRS[0]
    text = read_log(d)
    logs = {i: (d / f"h6_stage2_gpu{i}.log").read_text(errors="replace") if (d / f"h6_stage2_gpu{i}.log").exists() else "" for i in (0, 1)}
    allt = text + "\n" + logs[0] + "\n" + logs[1]
    print(f"K2 로그: {d} ({len(text):,}자) | 프로세스 로그 {[len(v) for v in logs.values()]}자")
    m = re.findall(r"StratifiedGroupKFold가 Kaggle 커널 분할과 같은가: (\w+)", allt)
    check("T1 fold 분할", m and all(v == "True" for v in m), m)
    t2 = re.findall(r"T2 백본 config: hidden_size (\d+) / num_hidden_layers (\d+) / 남긴 층 (\d+) / LoRA 층 (\d+)", allt)
    check("T2 config 4096 / 36 / 18 / 72 (두 프로세스)", len(t2) >= 2 and all(t == ("4096", "36", "18", "72") for t in t2), t2)
    print("  " + "\n  ".join(re.findall(r"GPU 수\(nvidia-smi\).*|프로세스 \d 시작: .*|탐침 결과를 씁니다.*", allt)))
    done = re.findall(r"\[(stage2-(?:fold\d|full))\] 완료: (\d+)스텝, 비정상 손실로 건너뜀 (\d+)회, ([\d.]+)분", allt)
    print("  Stage 2:", done)
    want = {f"stage2-fold{k}": 540 for k in range(5)} | {"stage2-full": 676}
    got = {s: int(n) for s, n, _, _ in done}
    check("T6 fold마다 540스텝, 전체 676스텝, 건너뜀 0 근처", got == want and all(int(sk) <= 5 for _, _, sk, _ in done), got)
    bud = re.findall(r"\[stage2-\w+\] 시간 예산 도달.*", allt)
    check("Stage 2 시간 예산에 닿지 않음", not bud, bud)
    print("  " + "\n  ".join(re.findall(r"fold \d: LoRA BA .*|합친 LoRA OOF BA.*|테스트 로짓: .*", allt)))
    z = np.load(d / f"ntl_lora_{TAG}_oof.npz")
    z4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    z10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    check("T8 OOF 키·모양, fold·y·ids = oof_v10·oof_v4", sorted(z.files) == sorted(["oof", "test", "y", "fold", "ids", "test_ids"])
          and z["oof"].shape == (2699, 18) and (z["fold"] == z4["fold"]).all() and (z["y"] == z4["y"]).all()
          and (z["ids"] == z10["ids"].astype(str)).all(), {k: z[k].shape for k in z.files})
    files = sorted(p.name for p in d.glob(f"ntl_lora_{TAG}_*.pt"))
    check("가중치 파일 fold 5개 + full", files == sorted([f"ntl_lora_{TAG}_fold{k}.pt" for k in range(5)] + [f"ntl_lora_{TAG}_full.pt"]), files)
    print("  끝 표시 줄:", re.findall(r"== H6 STAGE2 (DONE|FAIL) ==", text))
print(f"\n{'학습 점검 통과' if ok else '학습 점검 실패'}")
