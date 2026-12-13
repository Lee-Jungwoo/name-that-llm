#!/bin/bash
# v21-H89 R80-style CPU dry-run of the whole relay path (server, 1 core): fake colab CLI (dry/fake_colab.sh: exec runs locally, upload/download copy),
# tiny random Llama (3 layers, real unsloth Llama-3.2-3B tokenizer rev d4446454), 1-min chunks. Run A: chunks until the 3rd launch, then the
# session is made 'lost' (flag file) -> relay must exit LOST(3). Run B: a fresh VM dir -> relay must push the server state and resume to ALL DONE.
# Then judge_h89.py --dry on the assembled OOF.  Log: analysis_v21/H89_colabrelay/logs/dryrun_h89.log
set -u; cd "$(dirname "$0")/../.."; D=out/v21/H89/dry; rm -rf $D/state $D/relay $D/vmA $D/vmB $D/lost.flag
export COLAB=$PWD/$D/fake_colab.sh FAKE_LOST_FLAG=$PWD/$D/lost.flag H89_DRY=1 H89_BASE=$PWD/$D/tiny H89_PY=$PWD/out/venv_torch/venv/bin/python OMP_NUM_THREADS=1
export H89_EXTRA="--s1_steps 100 --limit_rows 64 --score_bs 32 --ckpt_min 0.25 --margin 8 --dry_sleep 0.4"
PY=.venv/bin/python
H89_VM_ROOT=$PWD/$D/vmA $PY -u analysis_v21/H89_colabrelay/relay_h89.py fakeA --state $D/state --chunk_min 1 --poll_s 8 > $D/relayA.log 2>&1 &
RP=$!
until grep -q "chunk 3 launched" $D/relayA.log || ! kill -0 $RP 2>/dev/null; do sleep 3; done
sleep 20; touch $D/lost.flag; wait $RP; echo "run A exit $?"; rm -f $D/lost.flag
H89_VM_ROOT=$PWD/$D/vmB $PY -u analysis_v21/H89_colabrelay/relay_h89.py fakeB --state $D/state --chunk_min 1 --poll_s 8 > $D/relayB.log 2>&1
echo "run B exit $?"
echo "--- relay A"; cat $D/relayA.log; echo "--- relay B"; cat $D/relayB.log; echo "--- sessions.tsv"; cat $D/relay/sessions.tsv
echo "--- vmA train.log (filtered)"; grep -E "time-fit|CHECK|CKPT|resume|S1SCORED|deadline|H89 " $D/vmA/out/train.log | cut -c1-200
echo "--- vmB train.log (filtered)"; grep -E "time-fit|CHECK|CKPT|resume|S1SCORED|deadline|H89 " $D/vmB/out/train.log | cut -c1-200
echo "--- judge dry"; OMP_NUM_THREADS=1 nice -n 10 $PY -I -W ignore analysis_v21/H89_colabrelay/judge_h89.py $D/state --dry 2>&1 | tail -4 | cut -c1-900
