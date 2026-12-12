#!/usr/bin/env bash
# v21-H21 PC 실행 (S1이 ssh로 띄움):
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H21_q14pc/run_pc21.sh > /dev/null 2>&1 &'
# 무엇(design.md): S0 나눔 자기 점검(8B + q8v5_f0, 48행) → q14v5 특징(14B fp16 12+12층 나눔; f0 · f1 전체 행, f2..f4 자기 fold 행, full 전체 행)
#   → oof_prm14.py(CPU): prm_q14v5_oof.npz + S1 PC 대 T4 · S2 K0 → (시간 가드) q8v5_f0..f4 자기 fold 행(H20 대리 Zoof8).
# 입력: /home/linux/jw/models/Qwen3-14B-Base(HF 0b0bd37), out/v20/H15/adapters_v5/q14v5*(서버 rsync, sha), out/v21/H11/ds/{prm_q14v5.npz,trpre_manifest.json}(서버 rsync),
#   out/v20/H7/kaushik_ref/judge_q14v5/q14v5_oof_B0.npz. 상한 2.5h, df < 75 %. 끝 표시 out/v21/H21/run.log '== H21 DONE <PASS|FAIL> …' / '== H21 FAIL: <까닭>'.
# GPU < 1.5GB가 될 때까지 기다린 뒤 시작(최대 3h). 특징 out/v21/H21/feat은 판정 뒤에도 남김(S1: H23 PASS면 q14v5 plain 머리 다시 맞춤).
# 산출물 out/v21/H21/{prm_q14v5_oof.npz,oof_prm14.json,gauss_scores_q14v5.npz,selftest.json,feats_info.json}, 특징 out/v21/H21/feat(남김).
set -u
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H21; F=$OUT/feat; mkdir -p $OUT $F $OUT/st; L=$OUT/run.log
PY=/home/linux/jw/venv-ntl/bin/python; M=/home/linux/jw/models/Qwen3-14B-Base; M8=/home/linux/jw/models/Qwen3-8B-Base
AD=out/v20/H15/adapters_v5; AD8=out/v20/H14/adapters_v5; B0=out/v20/H7/kaushik_ref/judge_q14v5/q14v5_oof_B0.npz; B08=out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz
T0=$(date +%s); HARD=$((T0 + 9000))
fail() { echo "== H21 FAIL: $* ($(date))" >> $L; rm -rf $OUT/st; exit 1; }
echo "== H21 START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9); echo "df ${U}%" >> $L; [ "$U" -lt 75 ] || fail "disk ${U}%"
[ "$(ls $M/model-0000?-of-00008.safetensors 2>/dev/null | wc -l)" = 8 ] || fail "14B 조각 8개 아님"
$PY - "$M" >> $L 2>&1 <<'EOF' || fail "14B 조각 크기(받기 덜 됨?)"
import json, os, sys, struct
m = sys.argv[1]; wm = json.load(open(f'{m}/model.safetensors.index.json'))['weight_map']; tot = 0
for f in sorted(set(wm.values())):
    p = f'{m}/{f}'; b = open(p, 'rb'); n = struct.unpack('<Q', b.read(8))[0]; h = json.loads(b.read(n)); h.pop('__metadata__', None)
    end = max(v['data_offsets'][1] for v in h.values()); assert os.path.getsize(p) == 8 + n + end, f; tot += end
print('14B shards ok, tensor bytes', tot)
EOF
( cd $AD && sha256sum -c --quiet /home/linux/jw/name-that-llm/analysis_v21/H21_q14pc/adapters_q14v5.sha256 ) >> $L 2>&1 || fail "q14v5 adapter sha256"
( cd $AD8 && sha256sum -c --quiet /home/linux/jw/name-that-llm/analysis_v21/H16_pcprep/adapters_q8v5.sha256 ) >> $L 2>&1 || fail "q8v5 adapter sha256"
[ "$(sha256sum out/v21/H11/ds/prm_q14v5.npz | cut -d' ' -f1)" = "2dc295ca5a981edffbbfb554eca794c72de01c06f785e50b6c7a62c420006762" ] || fail "T4 prm_q14v5 sha (서버에서 rsync)"
[ -f $B0 ] && [ -f $B08 ] || fail "B0 npz 없음"
SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x $SMI ] || SMI=nvidia-smi
# GPU < 1.5GB 기다림(S1 03:3x: H23이 쓰는 중) — 60 s마다, 최대 3h. GPU 상한 2.5h는 기다림 뒤부터 잼.
W0=$(date +%s)
while :; do
  USED=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
  [ "${USED:-99999}" -lt 1500 ] && break
  [ $(( $(date +%s) - W0 )) -lt 10800 ] || fail "GPU busy ${USED} MiB (3h 기다림)"
  [ $(( ($(date +%s) - W0) % 600 )) -lt 60 ] && echo "wait gpu ${USED} MiB $(date +%H:%M)" >> $L
  sleep 60
done
echo "gpu used ${USED} MiB, waited $(( ($(date +%s) - W0) / 60 )) min" >> $L
T0=$(date +%s); HARD=$((T0 + 9000))
# S0 나눔 자기 점검(design 2장): 한 번 forward 대 12+12 나눔, max abs ≤ 1e-4
timeout 900 $PY -u analysis_v21/H21_q14pc/feats_q14.py --base $M8 --adapters $AD8 --train data/name-that-llm/train.csv --out $OUT/st \
  --names q8v5_f0:all --limit 48 --bs 4 --selftest >> $OUT/selftest.log 2>&1 || fail "S0 selftest 실행 (selftest.log)"
cp $OUT/st/selftest.json $OUT/; rm -rf $OUT/st
S0=$($PY -c "import json;print('PASS' if json.load(open('$OUT/selftest.json'))['selftest']['pass_'] else 'FAIL')"); grep "== SELFTEST" $OUT/selftest.log >> $L
[ "$S0" = PASS ] || fail "S0 나눔 점검 FAIL — 14B 안 띄움"
# q14v5 특징(주)
timeout $((HARD - $(date +%s) - 1200)) $PY -u analysis_v21/H21_q14pc/feats_q14.py --base $M --adapters $AD --train data/name-that-llm/train.csv --out $F \
  --names q14v5_f0:all,q14v5_f1:all,q14v5_f2:own,q14v5_f3:own,q14v5_f4:own,q14v5:all --fold_npz $B0 --bs 8 >> $OUT/feats.log 2>&1 || fail "feats (feats.log)"
grep -E "^\[.*\] q14v5|DONE" $OUT/feats.log | tail -7 >> $L; cp $F/feats_info.json $OUT/
timeout $((HARD - $(date +%s) - 600)) nice -n 5 $PY -u analysis_v21/H21_q14pc/oof_prm14.py $F out/v21/H11/ds $OUT >> $OUT/prm.log 2>&1 || fail "prm (prm.log)"
grep "== H21 PRM" $OUT/prm.log | cut -c1-1200 >> $L
V=$($PY -c "import json;print(json.load(open('$OUT/oof_prm14.json'))['pc_t4_check'])")
# (시간 가드) H20 대리용 q8v5 자기 fold 행 특징 — 남은 시간 ≥ 20분일 때만
X=skip
if [ $((HARD - $(date +%s))) -gt 1200 ]; then
  timeout $((HARD - $(date +%s) - 120)) $PY -u analysis_v21/H16_pcprep/feats_q8.py --base $M8 --adapters $AD8 --train data/name-that-llm/train.csv --out $F/q8 \
    --names q8v5_f0,q8v5_f1,q8v5_f2,q8v5_f3,q8v5_f4 --fold_npz $B08 >> $OUT/feats8.log 2>&1 && X=done || X=fail
fi
S=$(du -sh $F | cut -f1); df -h /home/linux | tail -1 >> $L
echo "== H21 DONE $V q8=$X $(date) $(( ($(date +%s) - T0) / 60 )) min, 특징 $F ($S) 남김(S1 지시: H20 대리 · H23 q14v5 plain 머리용)" >> $L
