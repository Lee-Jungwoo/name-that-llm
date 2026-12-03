"""실험 14-H49 공용 도구 대조 (12-04 개정 4번). h49_p0_eval.py 결과(p0_eval.json)를 tools/eval/ntl_eval.py와 한 번 맞춰 봅니다.
H49_42·H49_1042·C_42·C_1042 각각을 fold 0 행만 담은 npz(ids 부분집합, 키 logits)로 out/v14/H49/ntl_eval_in/<키>.npz에 쓰고
  $PY -I -W ignore tools/eval/ntl_eval.py --cand <키>=<경로>:logits --mode replace --slot deb --allow-mismatch
를 돌려, 군마다 SK Δ(vs V11)·고침·망침·작은 묶음 경로 Δ를 적고, (H49_s − C_s) SK를 h49_p0_eval B2 값과 나란히 적습니다.
로그: 각 실행 출력은 analysis_v14/H49_cleanpool/logs/h49_ntl_eval_<키>.log. 끝 표시 "### H49 NTL 대조 끝".
사용: $PY -I -W ignore analysis_v14/H49_cleanpool/h49_ntl_cross.py
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = Path(os.environ.get("H49_DIR", ROOT / "out/v14/H49")).resolve()  # 점검용 덮어쓰기
IN = P / "ntl_eval_in"
LOGS = Path(os.environ.get("H49_LOGS", HERE / "logs"))
KEYS = ["H49_42", "H49_1042", "C_42", "C_1042"]


def main():
    IN.mkdir(parents=True, exist_ok=True)
    z = np.load(P / "h49_fold0_logits.npz")
    out = {}
    for k in KEYS:
        f = IN / f"{k}.npz"
        np.savez(f, ids=z["ids"], y=z["y"], logits=z[k].astype(np.float32))
        cmd = [sys.executable, "-I", "-W", "ignore", str(ROOT / "tools/eval/ntl_eval.py"), "--cand", f"{k}={f}:logits", "--mode", "replace",
               "--slot", "deb", "--allow-mismatch"]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS="4"))
        (LOGS / f"h49_ntl_eval_{k}.log").write_text(r.stdout + r.stderr)
        s = r.stdout
        m = re.search(r"게이트 \+ Sinkhorn\(SK\) ([\d.]+) \(기준 ([\d.]+)\) Δ ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\] P\(Δ>0\) ([\d.]+)", s)
        fb = re.search(r"SK 예측이 다른 지문 (\d+)개 \| 고침 (\d+) / 망침 (\d+)", s)
        pa = re.search(r"작은 묶음 경로 Δ \(세 시나리오 평균\) ([+-][\d.]+)", s)
        sb = re.search(r"단독 BA ([\d.]+) \(온도", s)
        ok = r.returncode == 0 and "### NTL_EVAL 끝" in s and m and fb
        out[k] = dict(rc=r.returncode, ok=bool(ok), sk=float(m.group(1)) if m else None, sk_base=float(m.group(2)) if m else None,
                      d_sk=float(m.group(3)) if m else None, ci=[float(m.group(4)), float(m.group(5))] if m else None,
                      p=float(m.group(6)) if m else None, changed=int(fb.group(1)) if fb else None, fix=int(fb.group(2)) if fb else None,
                      brk=int(fb.group(3)) if fb else None, path=float(pa.group(1)) if pa else None, single_ba=float(sb.group(1)) if sb else None)
        o = out[k]
        print(f"{k:9s}: ntl_eval 종료 {o['rc']} | 단독 BA {o['single_ba']} | SK {o['sk']} (기준 V11 {o['sk_base']}) Δ vs V11 {o['d_sk']:+.4f} "
              f"[{o['ci'][0]:+.4f}, {o['ci'][1]:+.4f}] P {o['p']} | 바뀜 {o['changed']}, 고침 {o['fix']} / 망침 {o['brk']} | 작은 묶음 경로 Δ {o['path']:+.4f}"
              if ok else f"{k}: 실패 (종료 {r.returncode}) {s[-500:]} {r.stderr[-500:]}", flush=True)
    m2 = re.search(r"게이트 뒤: ([\d.]+) \(기대 ([\d.]+)\) (\S+)", (LOGS / f"h49_ntl_eval_{KEYS[0]}.log").read_text())
    if m2:
        print(f"ntl_eval 기준 재현: 게이트 뒤 {m2.group(1)} (기대 {m2.group(2)}) {m2.group(3)} (--allow-mismatch, 이 기계 기준 paired)", flush=True)
    ev = json.loads((P / "p0_eval.json").read_text()) if (P / "p0_eval.json").exists() else {}
    b2 = ev.get("B2", {}).get("per_seed", {})
    rows = {}
    for s in ("42", "1042"):
        a, c = out[f"H49_{s}"], out[f"C_{s}"]
        if a["ok"] and c["ok"]:
            rows[s] = dict(ntl_d=a["sk"] - c["sk"], ntl_path_d=a["path"] - c["path"], eval_d=b2.get(s, {}).get("d"))
            print(f"시드 {s}: (H49 − C) SK fold 0 — ntl_eval {rows[s]['ntl_d']:+.4f} | h49_p0_eval B2 "
                  f"{'없음' if rows[s]['eval_d'] is None else format(rows[s]['eval_d'], '+.4f')} | ntl_eval 작은 묶음 경로 (H49 − C) {rows[s]['ntl_path_d']:+.4f} "
                  f"| ntl_eval 고침·망침(vs V11) H49 {a['fix']}/{a['brk']}, C {c['fix']}/{c['brk']}", flush=True)
    if rows:
        print(f"두 시드 평균 (H49 − C) SK: ntl_eval {np.mean([r['ntl_d'] for r in rows.values()]):+.4f} | h49_p0_eval B2 Δ̄ "
              f"{ev.get('B2', {}).get('dbar', float('nan')):+.4f}", flush=True)
    (P / "ntl_cross.json").write_text(json.dumps(dict(per_key=out, paired=rows), ensure_ascii=False, indent=1))
    print("### H49 NTL 대조 끝" if all(o["ok"] for o in out.values()) else "### H49 NTL 대조 실패", flush=True)


if __name__ == "__main__":
    main()
