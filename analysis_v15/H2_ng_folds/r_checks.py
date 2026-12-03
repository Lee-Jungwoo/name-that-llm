"""v15-H2 제출 전 점검 R1~R6 (design.md 5.1). 커널 로그와 출력(out/v15/H2/kernel_out/)으로만 봅니다.

R1 커널 로그 OOF가 v15 커널 로그와 같음: n-gram 0.5016, LoRA 0.6072, DeBERTa 0.5972, 블렌드 0.6342, 게이트 0.6427, Sinkhorn ρ 0.35 0.6446.
   저장 OOF ng_logits와 v15 커널 oof_v10.npz의 1순위가 모두 같음 (최대 절대 차이 기록)
R2 로그에 "n-gram 테스트 점수: fold SVC 5개 평균", 블렌드에 들어간 ng_test = ng_folds.mean(0) (최대 차이 ≤ 1e-9),
   로그에 "테스트 로짓: fold 모델 5개 평균" (LoRA, v15 그대로)
R3 커널 대리 ng_full과 v15 커널 대리 ng(h41_proxy_logits.npz)의 1순위 일치 ≥ 0.999 (최대 절대 차이 기록).
   3행 LoRA test 로짓이 v15 커널과 최대 절대 차이 ≤ 0.05.
   3행 DeBERTa test 로짓은 두 커널 모두 출력에 저장하지 않아 직접 비교할 수 없음 → 대신 저장 OOF deb_logits·lora_logits가 v15 커널과 같은지,
   로그의 DeBERTa 가중치 경로 줄이 같은지를 적음 (직접 비교 불가는 결과 줄에 그대로 적음).
R4 노트북 코드 차이가 머리말·ngram_test·셀 16뿐 (logs/make_v15_H2.log의 diff, 커널에 올린 노트북 md5 = 저장소 노트북 md5)
R5 submission.parquet 3행, 형식 맞음. v15 제출 파일과 다른 행 수 기록
R6 커널 환경 재확인: 커널 대리 점수로 p0b.py --src kernel을 돌린 out/v15/H2/p0_kernel/summary.json의 ΔBA_path > 0
   (summary.json이 커널 출력보다 나중에 만들어졌는지 확인)

사용: .venv/bin/python -I analysis_v15/H2_ng_folds/r_checks.py [kernel_out 폴더] > analysis_v15/H2_ng_folds/logs/r_checks.log
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
KO = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "out/v15/H2/kernel_out"
V15 = ROOT / "out/v14/H41/kernel_out"
P0K = ROOT / "out/v15/H2/p0_kernel"
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]


def log_lines(path):
    """Kaggle 커널 로그(JSON 배열의 stream 조각)를 줄 목록으로."""
    raw = path.read_text(encoding="utf-8")
    try:
        txt = "".join(e.get("data", "") for e in json.loads(raw))
    except json.JSONDecodeError:
        txt = "".join(e.get("data", "") for e in json.loads(raw.rstrip().rstrip(",") + "]"))
    return txt.splitlines()


logs = sorted(KO.glob("*.log"))
assert logs, f"{KO}에 로그가 없습니다."
L = log_lines(logs[0])
L15 = log_lines(V15 / "name-that-llm-v14-h41.log")
print(f"커널 로그 {logs[0].relative_to(ROOT)} ({len(L)}줄) | v15 커널 로그 ({len(L15)}줄)")
ok_all = True


def res(name, ok, detail):
    global ok_all
    ok_all &= bool(ok)
    print(f"{name}: {'맞음' if ok else '틀림'} | {detail}")


PAT = [("n-gram", r"선택한 train 가중치: .* n-gram OOF BA: ([0-9.]+)", "0.5016"),
       ("LoRA", r"^LoRA OOF BA: ([0-9.]+)", "0.6072"),
       ("DeBERTa", r"^DeBERTa OOF BA: ([0-9.]+)", "0.5972"),
       ("블렌드", r"최종 검증 BA \(OOF, n=2699\): ([0-9.]+)", "0.6342"),
       ("게이트", r"OOF BA: 블렌드 [0-9.]+ -> 게이트 ([0-9.]+)", "0.6427"),
       ("Sinkhorn ρ 0.35", r"rho=0\.35: BA ([0-9.]+) .*<- 사용", "0.6446")]


def grab(lines, pat):
    for l in lines:
        m = re.search(pat, l.strip())
        if m:
            return m.group(1)
    return None


# R1
r1 = []
for name, pat, want in PAT:
    got, got15 = grab(L, pat), grab(L15, pat)
    r1.append((name, got, got15, want, got == want == got15))
zo, zo15 = np.load(KO / "oof_v10.npz"), np.load(V15 / "oof_v10.npz")
assert (zo["ids"] == zo15["ids"]).all() and (zo["y"] == zo15["y"]).all()
top_diff = int((zo["ng_logits"].argmax(1) != zo15["ng_logits"].argmax(1)).sum())
max_ng = float(np.abs(zo["ng_logits"] - zo15["ng_logits"]).max())
res("R1", all(x[-1] for x in r1) and top_diff == 0,
    "; ".join(f"{n} {g} (v15 로그 {g15}, 기준 {w})" for n, g, g15, w, _ in r1)
    + f" | 저장 OOF ng_logits vs v15 커널: 1순위 다른 행 {top_diff} / {len(zo['y'])}, 최대 절대 차이 {max_ng:.3g}")
print("  관련 로그 줄:")
for l in L:
    if any(re.search(p, l.strip()) for _, p, _ in PAT) or l.startswith(("n-gram 온도", "LoRA 온도", "DeBERTa 온도")):
        print("   ", l)

# R2
zt = np.load(KO / "h2_test_logits.npz")
folds, full, nt = zt["ng_folds"], zt["ng_full"], zt["ng_test"]
d2 = float(np.abs(nt - folds.mean(0)).max())
msg_ng, msg_lora = "n-gram 테스트 점수: fold SVC 5개 평균", "테스트 로짓: fold 모델 5개 평균"
has_ng, has_lora = any(l.strip() == msg_ng for l in L), any(l.strip() == msg_lora for l in L)
res("R2", has_ng and has_lora and d2 <= 1e-9 and folds.shape[0] == 5 and folds.dtype == np.float64,
    f"로그 '{msg_ng}' {'있음' if has_ng else '없음'}, '{msg_lora}' {'있음' if has_lora else '없음'} | ng_folds {folds.shape} {folds.dtype}, "
    f"저장 ng_test − ng_folds.mean(0) 최대 차이 {d2:.3g} (기준 ≤ 1e-9), ng_test − ng_full 최대 차이 {float(np.abs(nt - full).max()):.4f}")
for l in L:
    if "H2 " in l or "H41" in l or l.startswith(("테스트 로짓", "n-gram 테스트 점수", "저장된")):
        print("   ", l[:300])

# R3
zp, zp15 = np.load(KO / "h2_proxy_logits.npz"), np.load(V15 / "h41_proxy_logits.npz")
assert list(zp["ids"]) == list(zp15["ids"])
ag = float((zp["ng_full"].argmax(1) == zp15["ng"].argmax(1)).mean())
dpx = float(np.abs(zp["ng_full"] - zp15["ng"].astype(np.float64)).max())
zl, zl15 = np.load(KO / "ntl_lora_v9_oof.npz"), np.load(V15 / "ntl_lora_v9_oof.npz")
ids, ids15 = list(zl["test_ids"]), list(zl15["test_ids"])
order = [ids15.index(i) for i in ids]
d_lora = float(np.abs(zl["test"] - zl15["test"][order]).max())
d_lora_oof = float(np.abs(zo["lora_logits"] - zo15["lora_logits"]).max())
d_deb_oof = float(np.abs(zo["deb_logits"] - zo15["deb_logits"]).max())
deb_line = lambda lines: next((l.split("/")[-1] for l in lines if l.startswith("저장된 DeBERTa 결과를 사용합니다")), None)
res("R3", ag >= 0.999 and sorted(ids) == sorted(ids15) and d_lora <= 0.05,
    f"커널 대리 ng_full vs v15 커널 대리 ng: 1순위 일치 {ag:.4f} (기준 ≥ 0.999, 다른 행 {int(round((1 - ag) * len(zp['ids'])))} / {len(zp['ids'])}), "
    f"최대 절대 차이 {dpx:.3g} | 3행 LoRA test 로짓(ntl_lora_v9_oof.npz test) v15 커널 대비 최대 절대 차이 {d_lora:.3g} (기준 ≤ 0.05)")
print(f"   3행 DeBERTa test 로짓: 두 커널 모두 출력에 저장하지 않아 직접 비교 불가. 대신: 저장 OOF deb_logits v15 대비 최대 절대 차이 {d_deb_oof:.3g}, "
      f"lora_logits {d_lora_oof:.3g} | DeBERTa 가중치 줄 끝 같음 {deb_line(L) == deb_line(L15)} ({deb_line(L)})")
d_ff = np.abs(folds.mean(0) - full)
print(f"   참고: 3행 n-gram fold 평균 − full 최대 차이 {d_ff.max():.4f}, 1순위 다름 {int((folds.mean(0).argmax(1) != full.argmax(1)).sum())}행 | "
      f"대리 fold 평균 vs full 1순위 다름 {int((zp['ng_folds'].mean(0).argmax(1) != zp['ng_full'].argmax(1)).sum())} / {len(zp['ids'])}")

# R4
mk = (HERE / "logs/make_v15_H2.log").read_text(encoding="utf-8")
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
same = md5(ROOT / "name_that_llm_v15_H2.ipynb") == md5(HERE / "kernel/name-that-llm-v15-h2.ipynb")
line = next(l for l in mk.splitlines() if l.startswith("== 바뀐 코드 셀"))
same_log = f"저장: name_that_llm_v15_H2.ipynb {md5(ROOT / 'name_that_llm_v15_H2.ipynb')}" in mk
res("R4", "바뀐 코드 셀 [8, 16]" in line and "바뀐 마크다운 셀 [0]" in line and same and same_log,
    f"{line} | 커널 노트북 = 저장소 노트북 md5 {same}, make 로그의 md5와 같음 {same_log} "
    f"(바뀐 줄 내용은 logs/make_v15_H2.log; 셀 8 ngram_test 한 줄, 셀 16 fold test 점수·저장·H41 대리 호출 건너뛰기)")

# R5
sub = pd.read_parquet(KO / "submission.parquet")
tst = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
ok5 = (sub.shape == (3, 2) and list(sub.columns) == ["id", "model"] and set(sub.id) == set(tst.id)
       and sub.id.is_unique and sub.model.isin(LABELS).all())
s15 = pd.read_parquet(V15 / "submission.parquet").set_index("id").model
chg = int((sub.set_index("id").model != s15.reindex(sub.id).values).sum())
res("R5", ok5, f"{sub.shape} {list(sub.columns)} {sub.to_dict('records')} | v15 제출 파일 대비 1순위가 바뀐 행 {chg} / 3")

# R6
sp = P0K / "summary.json"
if sp.exists():
    s = json.load(open(sp, encoding="utf-8"))
    fresh = sp.stat().st_mtime > (KO / "h2_proxy_logits.npz").stat().st_mtime
    res("R6", s["src"] == "kernel" and fresh and s["dBA"] > 0 and s["r0"].get("R0-4", False),
        f"커널 판 ΔBA_path {s['dBA']:+.4f} (기준 > 0), 95% [{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}], P(Δ > 0) {s['p_pos']:.3f} | D_path {s['D_path']:.4f} ({s['n_changed']}행) | "
        f"고침 {s['fix']} / 망침 {s['brk']} | BA V15 {s['BA_V15']:.4f} → H2 {s['BA_H2']:.4f} | R0-4(K 판 0.5707) {s['r0'].get('R0-4')} | "
        f"summary.json이 커널 출력보다 나중 {fresh}")
else:
    res("R6", False, f"{sp.relative_to(ROOT)} 없음 (p0b.py --src kernel을 먼저 돌려야 함)")

fails = [l for l in L if "FAILED" in l or "Traceback" in l]
print(f"로그의 FAILED·Traceback 줄 {len(fails)}개" + ("".join(f"\n    {l[:300]}" for l in fails)))
tot = next((l for l in L if "submission.parquet 저장 완료" in l), None)
print(f"커널 끝 줄: {tot}")
print(f"\nR1~R6: {'모두 맞음' if ok_all and not fails else '틀림 있음'}")
sys.exit(0 if ok_all and not fails else 1)
