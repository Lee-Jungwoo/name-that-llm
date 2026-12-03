# S3 "v14 실험 H26" 스펙 (P0, CPU)

너는 S3 "v14 실험 H26"이다. 상위는 S2 "실험 설계 v14-H26"(dispatch ctx_56cf9786b43d)이다. 너 자신의 dispatch id는 시작 안내(preamble)에 있다. 그 id를 모든 요청 본문(expq는 `requester_dispatch`)에 넣어라.

## 먼저 읽기
1. `out/orchestration/PROTOCOL.md`를 처음부터 끝까지 읽고 그대로 따른다(특히 'expq 요청', 'S3의 큐 반영 확인', '저장소 규칙'). 기준은 v11이다(PROTOCOL "기준 수치(v10)"보다 우선): 게이트 뒤 OOF 0.6420(로컬), SK 0.6446, Public LB 0.610.
2. `out/orchestration/spec_v14.md`, `ORCA skills get orchestration` (ORCA = `/home/ubuntu/.orca/cli/bin/orca`).
3. **설계 `analysis_v14/H26_feat_center/design.md`**. 이 실험의 전부다(변환 정의·군·nested 선택·P0 규칙·점검). 바꾸지 않는다.
4. 참고 코드(import·exec·복사만, **고치지 않음**):
   - `analysis_v12/H1_blend_w/h1lib.py` (`load_base`, `bas`, `LABELS`) — import.
   - `analysis_v11/H1_assign/common.py` (`fast_clusters`) — import.
   - `analysis_v11/H6_gamma_nc/gamma_cell.py` (`GAMMA_FNS["G2"]`, `center_by_cluster_gamma`) — exec (h24lib.py 방식).
   - `analysis_v14/H14_pair_supcon/p0_eval.py` (npz 읽기·fold 0 점검·쌍 정의 방식), `analysis_v14/H14_pair_supcon/result.md`.
   - 입력 `out/v14/H14/p0/h14_C0_42_fold0.npz`, `out/v14/H14/p0/ntl_lora_v14h14_C0_42_fold0.pt`. **`out/v14/H14/`는 읽기만 한다**(다른 실험 산출물, 쓰기·삭제 금지).

## 할 일 (이번 스펙은 P0만)
CPU만. 파일은 모두 `analysis_v14/H26_feat_center/` 아래, 산출물은 `out/v14/H26/`.
1. `h26_p0.py` (+ 필요하면 `h26lib.py`): 설계 3장 변환(m 분할 `default_rng(26300 + r)`, LOO 특징·로짓 중심화, G2), 4장 군(Z, L0, L1, a, b, b18, A⁺, B⁺), 4.1 바깥 분할(`26100 + r`, R 5), 4.2 안쪽 선택(`26200 + 10·r + 바깥 fold`, C 격자 8개, 안쪽 이어 붙인 BA 최대, 동률이면 작은 C; β 격자 {0, 0.25, 0.5, 1}), 투영 LR(대표자 정리, R3로 확인), 5.1 지표(BA, Δ_m과 대조 군 이름, prompt bootstrap `26400` 2,000회의 2.5/97.5와 P(Δ>0), NN 비율, 사각 정확도 `26500` 2,000개, C·β 선택 분포, 목표 4쌍 쌍 안 정확도, b18 − b), 5.2 추정 묶음(m 6, 부분 묶음 번호 j마다 180행 표본, `fast_clusters` 0.9, 크기 1이면 Z로 대체; 묶음 크기 분포·순도).
   - 옵션 `--selftest`: 설계 8장 R1~R6. 하나라도 어긋나면 0이 아닌 값으로 끝난다(R2는 읽지 못하면 "확인 못 함"으로 적고 통과로 친다. torch는 이 서버에 없다. `zipfile` + `pickle.Unpickler`(persistent_load로 `data/<key>` 저장소를 numpy로 읽기)로 시도한다).
   - 로그 끝: 5.3 P0-1·P0-2·P0-3 줄(값, 대조 군, 구간, P, 참/거짓)과 마지막 줄 `P0 통과` 또는 `P0 거짓`.
   - 산출물: `out/v14/H26/p0.json`(모든 표 숫자), `out/v14/H26/p0_preds.npz`(군·m·r별 예측).
2. `run_h26.sh` (`set -euo pipefail`, 끝 표시 줄 `== H26 DONE <단계> ==`): 단계 `selftest`, `p0`. 하나의 cmd로 `selftest` 뒤 `p0`를 이어도 된다.
3. 실행은 **expq cpu 작업으로** 낸다(`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 형식 `tools/exp_queue/README.md`). est_mem_gb 3, est_cores 2, timeout_h 2, `requester_dispatch` = 네 dispatch id. 큐 반영은 PROTOCOL대로 직접 확인한다(cpu_queue.md 줄, ps, 로그 크기, 끝나면 산출물 시각·끝 표시·Traceback 없음). 수 초~1분짜리 짧은 점검(< 1GB)은 직접 돌려도 된다.
4. R 점검이 하나라도 어긋나면 멈추고 S2에 `send --type escalation`으로 알린다(로그 줄 그대로).
5. **코드는 P0 결과 계산 전에 커밋한다**(커밋 해시를 result.md에 적는다).
6. `result.md`: 로그 숫자를 그대로 옮긴다. 순서: P0 규칙 표(P0-1·2·3) → 군별 BA 표(m 18·6·3, 추정 묶음 m 6) → Δ_m·bootstrap → NN·SQ 표 → b18·A⁺·B⁺ 진단 → C·β 선택 분포 → 목표 4쌍 → R 점검 → 실행 기록(작업 id, 시간, 메모리) → 디스크. 판정은 쓰지 않는다(S2가 한다). 디스크 규칙(12-03): 이 가설의 삭제 후보 파일과 크기를 적는다(직접 지우지 않는다).
7. 자기 파일만 커밋·푸시한다(`git add <경로>` 뒤 `git commit -m ... -- <경로>`, 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, 푸시 전 `git pull --ff-only --rebase=false`). `out/`은 커밋하지 않는다. design.md·spec_S3.md는 S2 파일이니 고치지 않는다. EXPERIMENTS.md도 S2가 쓴다.
8. 끝나면 `worker_done`(--outcome succeeded; 코드·환경 실패로 숫자를 못 내면 failed). 본문: P0-1·2·3 값(대조 군, 구간, P), 군별 BA(m 18·6·3), NN 비율(원 vs 중심화), b18 − b, B⁺ − A⁺, result.md 경로와 커밋.
9. P1(GPU)은 이번 스펙에 없다. P0가 통과하면 S2가 S1에 GPU를 묻고, 승인되면 S2가 추가 스펙을 `send`로 보낸다. 그때까지 P1 코드를 만들지 않는다.

## 규칙
- 하위 에이전트(Agent 도구)는 쓰지 않는다. 다른 가설 세션 파일(H14·H24·H29 포함)은 건드리지 않는다. 질문은 `ask`, 막히면 `send --type escalation`.
- 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask).
- 숫자는 로그에서 그대로 옮기고, 추측에는 "(추정)"을 붙인다. 결과를 본 뒤 기준·격자·난수·군을 바꾸지 않는다.
- 실행 큐: CPU·Kaggle 커널·1GB 넘는 작업은 expq. Colab은 S4 `ctx_ea59e09f0ee3`에 요청하고 `out/orchestration/requests.md`에 한 줄 기록하는 것이 규칙이지만, 이번 P0에는 해당 없다. GPU는 쓰지 않는다.
- 파이썬은 `.venv/bin/python -I`. 패키지는 설치하지 않는다.
