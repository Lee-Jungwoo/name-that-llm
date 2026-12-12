# v21-H13 result (빌드 단계; PC 실행 전)

- design · run_pc.sh · judge `3a8968a`(결과 전). T1 task_9207ca0a2702, dispatch ctx_d3d368f83ed6.
- 행: `out/v21/H13/ds/rows_pair.parquet`(10,300행 = train 10,000 + dev 300, sha256 `c9b3a176…`, 로그 `logs/rows_h13.json`).
- PC 입력: 23:3x `wsl_sync.sh push` 두 파일(rows_pair.parquet, sanpier 어댑터) → PC sha256 두 개 일치 확인, PC df 56 %, `data/name-that-llm/train.csv` 있음. S1에 status 보냄(msg_f266735d120d).
- 판정 자기 대조(`judge_h13.py --selftest`): w 0 → Δ 0 · 고침 0 · 망침 0, 무작위 특징 → Δ 0(FAIL), 누설 특징 → Δ +0.0019(고침 5 / 망침 0, PASS).
- 띄우기(S1): `ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H13_kimipair/run_pc.sh > /dev/null 2>&1 &'`. 끝 표시 `out/v21/H13/run.log` '== H13 DONE' / '== H13 FAIL'. PC에서 run_pc.sh는 아직 돌려 보지 않았습니다(5분 smoke는 스크립트 안에 들어 있음).
- 판정: `wsl_sync.sh pull out/v21/H13/sib/` → `.venv/bin/python analysis_v21/H13_kimipair/judge_h13.py out/v21/H13/sib/train_feats.npz out/v21/H13/judge`.
- 삭제함: 없음(selftest 40 KB만).
