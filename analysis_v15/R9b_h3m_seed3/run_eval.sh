#!/usr/bin/env bash
# 재는 일 v15-R9b 평가 (design.md 6장, 8장 개정). 저장소 루트에서 실행합니다. 1코어, 0.5GB, ntl_eval 한 번 약 1.5분.
# 평가 식은 tools/eval/ntl_eval.py만 씁니다. 세 시드 이상 평균은 mean_seeds.py(끝난 시드 전부: 42·1042 + R9b 2042·3042·4042 중 있는 것).
#   E1 시드마다 교체 / E2 시드마다 더하기 / E3 N시드 평균 교체(판정 ①) / E4 N시드 평균 더하기(nested, 보고) / E5 N시드 평균 교체 + clean3 X(판정 ②)
# 로그: analysis_v15/R9b_h3m_seed3/logs/{mean_seeds,ntl_eval_*}.log, 요약 logs/run_eval.log(> 로 넘김). 산출: out/v15/R9b/eval/
set -uo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R9b_h3m_seed3; L=$D/logs; O=out/v15/R9b; PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
X3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet
mkdir -p $L $O/eval
rc=0
echo "### $(date '+%F %T') R9b 평가 시작 ($(git rev-parse --short HEAD))"
md5sum tools/eval/ntl_eval.py $D/mean_seeds.py out/v15/H3/oof.npz out/v15/H3/s1042/oof.npz $O/ntl_lora_v15r9b_s*_oof.npz $X3
$PY $D/mean_seeds.py > $L/mean_seeds.log 2>&1 || { cat $L/mean_seeds.log; echo "### R9b EVAL 실패"; exit 1; }
cat $L/mean_seeds.log
MF=$(sed -n 's/^MEAN_FILE //p' $L/mean_seeds.log); MN=$(basename $MF | sed 's/ntl_lora_v15r9b_\(mean[0-9]\)_oof.npz/\1/')
ev() { local n=$1; shift; /usr/bin/time -v $PY tools/eval/ntl_eval.py "$@" --save $O/eval/sk_$n.npz > $L/ntl_eval_$n.log 2>&1 || rc=1
       grep -q "^### NTL_EVAL 끝" $L/ntl_eval_$n.log || rc=1
       echo "--- $n ($*)"; grep -E "게이트 \+ Sinkhorn\(SK\): 0|nested|단독 OOF BA" $L/ntl_eval_$n.log | head -6
       sed -n '/^== 판정 입력/,/^### NTL_EVAL 끝/p' $L/ntl_eval_$n.log; }
for f in $O/ntl_lora_v15r9b_s*_oof.npz; do s=$(basename $f | sed 's/ntl_lora_v15r9b_s\([0-9]*\)_oof.npz/\1/')
  ev E1_s$s --cand s$s=$f:oof --mode replace --slot lora
  ev E2_s$s --cand s$s=$f:oof --mode add --take lora --w 0.1,0.2,0.3
done
ev E3_$MN --cand $MN=$MF:oof --mode replace --slot lora
ev E4_$MN --cand $MN=$MF:oof --mode add --take lora --w 0.1,0.2,0.3
ev E5_${MN}_clean3 --cand $MN=$MF:oof --mode replace --slot lora --xslot clean3=$X3
echo "--- spec_v15.md 판정 규칙을 그대로 적용한 문장 (design.md 6.1절, 8장)"
$PY - "$L" "$MN" <<'PYEOF'
import re, sys
L, MN = sys.argv[1], sys.argv[2]
def get(name):
    t = open(f"{L}/ntl_eval_{name}.log", encoding="utf-8").read().split("== 판정 입력")[1]
    m = re.search(r"SK Δ ([+-]\d\.\d{4}) \[([+-]\d\.\d{4}), ([+-]\d\.\d{4})\] P\(Δ>0\) ([\d.]+) \| 고침 (\d+) / 망침 (\d+) \| f ([\d.]+)", t)
    p = re.search(r"작은 묶음 경로 Δ: ([+-]\d\.\d{4}) \[([+-]\d\.\d{4}), ([+-]\d\.\d{4})\] P ([\d.]+)", t)
    r = re.search(r"규칙 적용: (.*)", t).group(1).strip()
    return dict(d=float(m.group(1)), lo=float(m.group(2)), hi=float(m.group(3)), p=float(m.group(4)), fix=int(m.group(5)), broke=int(m.group(6)),
                f=float(m.group(7)), path=float(p.group(1)), plo=float(p.group(2)), phi=float(p.group(3)), rule=r)
def cat(v):
    if v["d"] >= 0.007 and v["lo"] > 0:
        return "채택 후보"
    return "묶음 후보(잡음 안)" if v["d"] > 0 else "기각"
for no, name, label in (("①", f"E3_{MN}", f"H3m {MN} 교체"), ("②", f"E5_{MN}_clean3", f"H3m {MN} 교체 + clean3 X")):
    v = get(name)
    c = cat(v)
    extra = ""
    if no == "②" and c == "채택 후보":
        extra = " → S1이 H3k 커널(시드 평균 판)로 제출 결정 요청" if v["path"] > 0 else " (작은 묶음 경로 Δ ≤ 0이라 LB 확인 조건 미충족)"
    print(f"판정 입력 {no}: {label}: SK Δ {v['d']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] P {v['p']:.3f} | 고침 {v['fix']} / 망침 {v['broke']} | f {v['f']:.4f} | "
          f"작은 묶음 경로 {v['path']:+.4f} [{v['plo']:+.4f}, {v['phi']:+.4f}] → \"{label} = {c}\"{extra} | 도구 규칙 적용: {v['rule']}")
PYEOF
[ $? = 0 ] || rc=1
[ $rc = 0 ] && echo "### R9b EVAL 끝" || echo "### R9b EVAL 실패"
