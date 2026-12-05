#!/usr/bin/env bash
# v15-R12 평가 (design.md 5장). 저장소 루트에서 실행합니다. 1코어, 0.5GB. 평가 식은 tools/eval/ntl_eval.py와 proxy_boot.py, 커널 셀 원문(r8lib)만 씁니다.
# (analysis_v15/R11_xenc_clean_s142/run_eval.sh를 복사해 세 시드 평균(clean avg3)과 H3m 두 시드 평균 교체로 고쳤습니다.)
# 사용: run_eval.sh oof    # ① 평균 표(avg3·avg2) + ntl_eval --xslot 9회 + 짝 단위 정확도(p0_eval) + 미리 적은 읽기. 약 3분
#       run_eval.sh h3m    # ② H3m2 교체 + X 슬롯(clean avg3 / 원 avg4 / 원 avg3), spec_v15 판정 규칙 문장. 약 5분
#       run_eval.sh proxy  # ③ 대리 표본 B에서 점수가 더한 몫(clean avg3, clean s242 단독), 보고만. 약 2분
# R11 clean s142 표가 없으면 주 값은 clean avg2(42 + 242)입니다(design.md 5.4).
# 로그: analysis_v15/R12_xenc_clean_s242/logs/{avg3,avg2,ntl_eval_*,p0_eval_clean_s242,proxy_eval_*}.log, 요약 logs/run_eval_<단계>.log. 산출: out/v15/R12/eval/, s_avg3/, s_avg2/
# R12_LOGS·R12_OUT·R12_S242_DIR·R12_S142_DIR은 도구 점검(dry)용 덮어쓰기입니다.
set -uo pipefail
cd "$(dirname "$0")/../.."
STAGE=${1:?단계: oof | h3m | proxy}
D=analysis_v15/R12_xenc_clean_s242; L=${R12_LOGS:-$D/logs}; O=${R12_OUT:-out/v15/R12}; PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p $L $O/eval $O/s_avg3 $O/s_avg2
N=${R12_S242_DIR:-out/v15/R12/clean}                    # R12 clean seed 242 (이 실행)
M=${R12_S142_DIR:-out/v15/R11/clean}                    # R11 clean seed 142 (읽기만)
C242=$N/xenc_scores_clean_s242.parquet
C142=$M/xenc_scores_clean_s142.parquet
C42=out/v15/R8/clean/xenc_scores_clean.parquet          # R8 clean seed 42 (읽기만)
S42=out/v14/H22/s42/xenc_scores_s42.parquet             # 원 seed 42
S142=out/v14/H22/s142/xenc_scores_s142.parquet          # 원 seed 142
S242=out/v15/R4/s242/xenc_scores_s242.parquet           # 원 seed 242 (R4)
OAVG3=out/v15/R4/s_avg3/xenc_scores_avg3.parquet        # 원 세 시드 평균 (42·142·242)
OAVG4=out/v15/R4/s_avg4/xenc_scores_avg4.parquet        # 원 네 시드 평균
AVG3=$O/s_avg3/xenc_scores_clean_avg3.parquet
AVG2=$O/s_avg2/xenc_scores_clean_avg2.parquet
H3M2=out/v15/H3/s1042/oof_mean2.npz
if [ -s $C142 ]; then MAIN=clean3; MAINT=$AVG3; else MAIN=clean_avg2; MAINT=$AVG2; fi
rc=0
{
echo "### $(date '+%F %T') R12 평가 $STAGE 시작 ($(git rev-parse --short HEAD)) | 주 값 $MAIN ($MAINT)"
[ $MAIN = clean_avg2 ] && echo "※ R11 clean s142 표가 없습니다($C142). 주 값은 clean avg2(42 + 242)이고, clean 세 시드 평균은 R11 뒤입니다(design.md 5.4)."
for f in $C242 $C42 $S42 $S142 $S242 $OAVG3 $OAVG4 $H3M2; do [ -s $f ] || { echo "없음: $f"; echo "### R12 EVAL $STAGE 실패"; exit 1; }; done
md5sum tools/eval/ntl_eval.py tools/eval/proxy_boot.py analysis_v14/H22_pair_xenc/h22lib.py analysis_v15/R4_xenc_seed3/avg3.py $D/r8lib.py $C242 $C42 $S242 $OAVG3 $OAVG4 $H3M2 $([ -s $C142 ] && echo $C142)
ev() { local n=$1; shift; /usr/bin/time -v $PY tools/eval/ntl_eval.py "$@" --save $O/eval/sk_$n.npz > $L/ntl_eval_$n.log 2>&1 || rc=1
       grep -q "^### NTL_EVAL 끝" $L/ntl_eval_$n.log || rc=1
       echo "--- $n"; grep -E "재분배한 슬롯 [0-9]+ / X [0-9]+ \(|T_\(p,k\)|게이트 \+ Sinkhorn\(SK\) 0|SK 예측이|표에 있는|※" $L/ntl_eval_$n.log | head -8
       sed -n '/^== 판정 입력/,/^### NTL_EVAL 끝/p' $L/ntl_eval_$n.log; }
case $STAGE in
oof)
  # 평균 표: R4의 도구를 그대로 부름(키·id·needed·true_pair 같음 확인, 점수 열만 평균)
  $PY analysis_v15/R4_xenc_seed3/avg3.py --tables $C42 $C242 --out $AVG2 \
    --val_tables out/v15/R8/clean/val_scores_clean.parquet $N/val_scores_clean_s242.parquet --val_out $O/s_avg2/val_scores_clean_avg2.parquet > $L/avg2.log 2>&1 || rc=1
  grep -E "s  .*표 1 − 표 2|s_s1h|점검:|저장:|검증 짝 대칭화|^###" $L/avg2.log; md5sum $AVG2
  if [ -s $C142 ]; then
    $PY analysis_v15/R4_xenc_seed3/avg3.py --tables $C42 $C142 $C242 --out $AVG3 \
      --val_tables out/v15/R8/clean/val_scores_clean.parquet $M/val_scores_clean_s142.parquet $N/val_scores_clean_s242.parquet --val_out $O/s_avg3/val_scores_clean_avg3.parquet > $L/avg3.log 2>&1 || rc=1
    grep -E "s  .*표 . − 표 .|s_s1h|점검:|저장:|검증 짝 대칭화|^###" $L/avg3.log; md5sum $AVG3
    ev clean3 --xslot clean3=$AVG3            # ① 주 값
    ev clean_s142 --xslot clean_s142=$C142    # R11 단독 (같은 도구 판으로 다시)
  fi
  ev clean_avg2 --xslot clean_avg2=$AVG2      # 42 + 242 (보고만, R11이 없으면 주 값)
  ev clean_s242 --xslot clean_s242=$C242      # ① 이 실행 단독
  ev clean_s42 --xslot clean=$C42             # R8 단독 (R8 로그 +0.0082와 같은지)
  ev h22s42 --xslot h22s42=$S42               # 원 seed 42
  ev h22s142 --xslot h22s142=$S142            # 원 seed 142
  ev h22s242 --xslot h22s242=$S242            # 원 seed 242
  ev h22avg3 --xslot h22avg3=$OAVG3           # 원 세 시드 평균 (R4 +0.0052)
  /usr/bin/time -v timeout 280 $PY analysis_v14/H22_pair_xenc/p0_eval.py --scores $C242 --val $N/val_scores_clean_s242.parquet --times $N/times_clean_s242.json \
    --json_out $O/eval/p0_clean_s242.json > $L/p0_eval_clean_s242.log 2>&1 || echo "(p0_eval 종료 코드 $? : 보고용 진단, 평가 성공 여부에 넣지 않음)"
  grep -E "^  4쌍 합|^  진짜 짝 합|검증 짝\(풀" $L/p0_eval_clean_s242.log
  echo "--- ① 시드 사이 값과 미리 적은 읽기 (판정 입력 줄의 출력값끼리, design.md 5.1)"
  $PY - "$L" "$MAIN" <<'PYEOF'
import os, re, sys
import numpy as np
L, MAIN = sys.argv[1], sys.argv[2]
def sk(name):
    p = f"{L}/ntl_eval_{name}.log"
    if not os.path.exists(p):
        return None
    t = open(p, encoding="utf-8").read().split("== 판정 입력")[1]
    return float(re.search(r"SK Δ ([+-]\d\.\d{4})", t).group(1))
clean = {s: sk(n) for s, n in ((42, "clean_s42"), (142, "clean_s142"), (242, "clean_s242"))}
orig = {s: sk(n) for s, n in ((42, "h22s42"), (142, "h22s142"), (242, "h22s242"))}
seeds = [s for s in (42, 142, 242) if clean[s] is not None]
diff = {s: round(clean[s] - orig[s], 4) for s in seeds}
for s in seeds:
    print(f"  seed {s}: clean {clean[s]:+.4f} | 원 {orig[s]:+.4f} | 차이 {diff[s]:+.4f}")
cv, ov = np.array([clean[s] for s in seeds]), np.array([orig[s] for s in seeds])
sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")
print(f"  clean 단독 {len(seeds)}개 평균 {cv.mean():+.4f} 표본 SD {sd(cv):.4f} | 원 같은 시드 단독 평균 {ov.mean():+.4f} 표본 SD {sd(ov):.4f}")
print(f"  점수 평균 표: {MAIN} {sk(MAIN):+.4f} | clean avg2(42+242) {sk('clean_avg2'):+.4f} | 원 avg3 {sk('h22avg3'):+.4f}")
d242 = diff[242]
r242 = "seed 242에서도 짝 빼기가 OOF X 이득을 올림" if d242 >= 0.0020 else "seed 242에서는 학습 잡음 몫"
print(f"판정 입력 ①-a: 차이₂₄₂ = {clean[242]:+.4f} − ({orig[242]:+.4f}) = {d242:+.4f} (문턱 ≥ +0.0020) → \"{r242}\"")
dbar = round(float(np.mean([diff[s] for s in seeds])), 4)
nbig = sum(diff[s] >= 0.0020 for s in seeds)
if dbar < 0.0020:
    rd = f"R8의 +0.0030은 학습 잡음 몫({len(seeds)}시드)"
elif nbig >= 2:
    rd = f"짝 빼기가 OOF X 이득을 올림({len(seeds)}시드)"
else:
    rd = f"한 시드 몫({len(seeds)}시드로 못 가림)"
print(f"판정 입력 ①-b: 차이 평균 d̄ = mean({', '.join(f'{diff[s]:+.4f}' for s in seeds)}) = {dbar:+.4f}, ≥ +0.0020인 차이 {nbig}개 / {len(seeds)} → \"{rd}\"")
PYEOF
  [ $? = 0 ] || rc=1
  ;;
h3m)
  [ -s $MAINT ] || { echo "없음: $MAINT (oof 단계를 먼저)"; echo "### R12 EVAL $STAGE 실패"; exit 1; }
  md5sum $H3M2 $MAINT
  ev h3m2_$MAIN --cand H3m2=$H3M2:oof --mode replace --slot lora --xslot $MAIN=$MAINT   # ② 주 값
  ev h3m2_h22avg4 --cand H3m2=$H3M2:oof --mode replace --slot lora --xslot h22avg4=$OAVG4   # 견줄 값 (12-05 서버 기록 +0.0071)
  ev h3m2_h22avg3 --cand H3m2=$H3M2:oof --mode replace --slot lora --xslot h22avg3=$OAVG3   # 견줄 값: 원 세 시드
  echo "--- ② spec_v15.md 판정 규칙을 그대로 적용한 문장 (design.md 5.2)"
  $PY - "$L" "$MAIN" <<'PYEOF'
import re, sys
L, MAIN = sys.argv[1], sys.argv[2]
def get(name):
    t = open(f"{L}/ntl_eval_{name}.log", encoding="utf-8").read().split("== 판정 입력")[1]
    m = re.search(r"SK Δ ([+-]\d\.\d{4}) \[([+-]\d\.\d{4}), ([+-]\d\.\d{4})\] P\(Δ>0\) ([\d.]+) \| 고침 (\d+) / 망침 (\d+) \| f ([\d.]+)", t)
    p = re.search(r"작은 묶음 경로 Δ: ([+-]\d\.\d{4}) \[([+-]\d\.\d{4}), ([+-]\d\.\d{4})\] P ([\d.]+)", t)
    r = re.search(r"규칙 적용: (.*)", t).group(1).strip()
    return dict(d=float(m.group(1)), lo=float(m.group(2)), hi=float(m.group(3)), p=float(m.group(4)), fix=int(m.group(5)), broke=int(m.group(6)), f=float(m.group(7)),
                path=float(p.group(1)), plo=float(p.group(2)), phi=float(p.group(3)), rule=r)
a, b4, b3 = get(f"h3m2_{MAIN}"), get("h3m2_h22avg4"), get("h3m2_h22avg3")
for n, v in ((f"H3m2 교체 + {MAIN} X", a), ("H3m2 교체 + 원 avg4 X", b4), ("H3m2 교체 + 원 avg3 X", b3)):
    print(f"  {n}: SK Δ {v['d']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] P {v['p']:.3f} | 고침 {v['fix']} / 망침 {v['broke']} | f {v['f']:.4f} | 경로 {v['path']:+.4f} [{v['plo']:+.4f}, {v['phi']:+.4f}] | 도구: {v['rule']}")
print(f"  차이(출력값끼리): {MAIN} X − 원 avg4 X {a['d'] - b4['d']:+.4f}, {MAIN} X − 원 avg3 X {a['d'] - b3['d']:+.4f}. (X 없는 H3m2 교체만 +0.0041, analysis_v15/H3m_server/replace_mean2.log)")
if a["d"] >= 0.007 and a["lo"] > 0:
    s = f"H3m2 교체 + {MAIN} X = 채택 후보. " + ("LB 확인 조건(경로 Δ > 0) 충족" if a["path"] > 0 else "경로 Δ ≤ 0이라 LB 확인 조건 미충족")
elif a["d"] > 0:
    s = f"H3m2 교체 + {MAIN} X = 묶음 후보(잡음 안)"
else:
    s = "기각"
print(f"판정 입력 ②: SK Δ {a['d']:+.4f} [{a['lo']:+.4f}, {a['hi']:+.4f}], 경로 {a['path']:+.4f} → \"{s}\" | 도구 규칙 적용: {a['rule']}")
PYEOF
  [ $? = 0 ] || rc=1
  ;;
proxy)
  [ -s $MAINT ] || { echo "없음: $MAINT (oof 단계를 먼저)"; echo "### R12 EVAL $STAGE 실패"; exit 1; }
  P42=out/v15/R8/clean/r8_pxs_h41.parquet,out/v15/R8/px/r8_pxs_r7.parquet,out/v15/R8/clean/r8_pxs_r7.parquet   # R8 clean seed 42 (r7 표는 R8 추론만 실행이 냄)
  P142=$M/r8_pxs_h41.parquet,$M/r8_pxs_r7.parquet,out/v15/R11/px/r8_pxs_r7.parquet
  P242=$N/r8_pxs_h41.parquet,$N/r8_pxs_r7.parquet,out/v15/R12/px/r8_pxs_r7.parquet
  md5sum out/v15/R8/clean/r8_pxs_*.parquet out/v15/R8/px/r8_pxs_*.parquet $M/r8_pxs_*.parquet $N/r8_pxs_*.parquet 2>/dev/null
  # ③ 주 값 (보고만)
  if [ $MAIN = clean3 ]; then SC="--scores s42=$P42 --scores s142=$P142 --scores s242=$P242"; LB="clean avg3"; TG=avg3
  else SC="--scores s42=$P42 --scores s242=$P242"; LB="clean avg2"; TG=avg2; fi
  /usr/bin/time -v $PY $D/r12_proxy_eval.py --label "$LB" $SC --oof $MAINT --orig mean --tag $TG --out $O/eval > $L/proxy_eval_$TG.log 2>&1 || rc=1
  grep -E "^(PASS|FAIL)|대리 순서쌍 점수|보고 입력\[|통과하지 못한|### R12" $L/proxy_eval_$TG.log
  # 함께 보고: clean seed 242 단독
  /usr/bin/time -v $PY $D/r12_proxy_eval.py --label "clean s242" --scores s242=$P242 --oof $C242 --orig mean --tag s242 --out $O/eval > $L/proxy_eval_s242.log 2>&1 || rc=1
  grep -E "^FAIL|보고 입력\[|통과하지 못한|### R12" $L/proxy_eval_s242.log
  ;;
*) echo "모르는 단계 $STAGE"; rc=1;;
esac
[ $rc = 0 ] && echo "### R12 EVAL $STAGE 끝 $(date '+%F %T')" || echo "### R12 EVAL $STAGE 실패"
} 2>&1 | tee $L/run_eval_$STAGE.log
grep -q "^### R12 EVAL $STAGE 끝" $L/run_eval_$STAGE.log
