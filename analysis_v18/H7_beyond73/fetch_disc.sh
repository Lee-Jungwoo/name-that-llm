#!/usr/bin/env bash
# v18-H7 (가): 대회 토론 받기(읽기만) + 점수 언급 찾기. 다시 돌리면 새 주제·바뀐 글만 더 받음(주제마다 글 json 다시 받음).
# 사용: analysis_v18/H7_beyond73/fetch_disc.sh   → out/v18/H7/disc/{topics_all.csv, msgs/*.json, all_msgs.txt}, 끝에 0.74+ 언급 줄
set -euo pipefail
cd "$(dirname "$0")/../.."
K=.venv/bin/kaggle; D=out/v18/H7/disc; mkdir -p $D/msgs
tok=""; i=0; : > $D/topics_all.csv.new
while :; do
  i=$((i+1))
  if [ -z "$tok" ]; then $K competitions topics list name-that-llm -v -s new > $D/_t.csv 2>&1
  else $K competitions topics list name-that-llm -v -s new --page-token "$tok" > $D/_t.csv 2>&1; fi
  grep -v "^Warning\|^Next Page\|^id,title" $D/_t.csv >> $D/topics_all.csv.new || true
  tok=$(grep "^Next Page Token" $D/_t.csv | sed 's/Next Page Token = //' || true)
  [ -z "$tok" ] && break; [ $i -gt 60 ] && break
done
mv $D/topics_all.csv.new $D/topics_all.csv; rm -f $D/_t.csv
for id in $(cut -d, -f1 $D/topics_all.csv | grep -E '^[0-9]+$' | sort -u); do
  timeout 60 $K competitions topic-messages name-that-llm $id -n -1 --format json > $D/msgs/$id.json.tmp 2>/dev/null && mv $D/msgs/$id.json.tmp $D/msgs/$id.json || rm -f $D/msgs/$id.json.tmp
done
.venv/bin/python -I - <<'EOF'
import csv, glob, html, json, re
D = 'out/v18/H7/disc'
titles = {r[0]: r[1] for r in csv.reader(open(f'{D}/topics_all.csv')) if r}
out = open(f'{D}/all_msgs.txt', 'w'); n = 0
for f in sorted(glob.glob(f'{D}/msgs/*.json')):
    tid = f.split('/')[-1][:-5]
    try:
        ms = json.load(open(f))
    except Exception:
        continue
    out.write(f'\n######## TOPIC {tid} | {titles.get(tid, "")}\n')
    for m in ms:
        t = re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', m.get('content', ''))))
        out.write(f'--- msg {m["id"]} {m["postDate"][:16]} v{m["votes"]}: {t}\n'); n += 1
print('topics', len(titles), 'messages', n)
EOF
echo "--- 0.74+ 언급 (주제·날짜)"
awk '/^######## TOPIC/{t=$0} /0\.7[4-9][0-9]?|0\.8[0-3][0-9]?/{print substr(t,1,120) " || " substr($0,1,160)}' $D/all_msgs.txt | sort -u | tail -40
echo "### fetch_disc 끝"
