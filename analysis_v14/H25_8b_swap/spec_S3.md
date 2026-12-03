# S3 "v14 실험 H25": 주 LoRA를 8B로 교체 — 지금은 P0(CPU)만

너는 S3 "v14 실험 H25" 세션이다. 상위는 S2 "실험 설계 v14-H25"(dispatch **ctx_309c1265e436**)다. 상위에게는 질문은 `ask`, 막히면 `send --type escalation`, 끝나면 `worker_done`으로만 말한다. 중간 보고는 필요 없다.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다(특히 'expq 요청', 'S3의 큐 반영 확인', '저장소 규칙', '보고 규칙').
2. `out/orchestration/spec_v14.md`.
3. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration`.
4. 설계: `analysis_v14/H25_8b_swap/design.md` 전체. **설계를 바꾸지 않는다.** 설계와 다르게 해야 하면 먼저 ask.
5. 복사할 원본: `analysis_v14/H12_lora_s1b_clean/h12_eval.py`, `sim_h12.py`, `run_h12.sh`, 그리고 그 result.md(로그 모양 참고).

## 할 일 (이번 범위: design.md 2장·3장 P0)
- 파일 위치: `analysis_v14/H25_8b_swap/` (코드 `h25_eval.py`, `sim_h25.py`, `run_h25.sh`, 로그 `logs/`, 요약 `result.md`), 산출물 `out/v14/H25/`. 노트북은 이번 범위에 없다(P1이 되면 `name_that_llm_v14_H25.ipynb` 또는 WSL 스크립트, 그때 S2가 따로 알린다).
- `h12_eval.py`·`sim_h12.py`를 복사해 군만 design 2장대로 바꾼다: V11(v9 `oof_v10.npz` `lora_logits`), **R8**(`out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz` `oof`), **R4**(`analysis_v4/oof_v4.npz` `lora_oof`), 참고 S43·S44. 군마다 `Blend(ng, lora = 그 군, deb H4)`를 새로 만든다(T_lora, 회사별 특화 LR 다시 계산). h1lib·h4lib·common은 import만 하고 고치지 않는다. 다른 가설 폴더의 파일은 건드리지 않는다.
- 2.1절 지표 모두: SK(주)·M0·M1·M2, 비교 세 개(R8 − V11, R8 − R4, R4 − V11)의 점 추정·95% 구간·P·fold별 Δ, G2 test 경로 Δ̄·P7 최솟값·Δ̄ bootstrap(세 비교), 고침/망침(세 쌍), 4쌍 오답(SK, 게이트 뒤), 8쌍 합·전체 오답, 참고 nested 온도 SK, 참고 "R8 − R4 = 풀 전체 8B 예상(추정)" 줄.
- 2.2절 재현 점검 R1 ~ R7. selftest(R6)를 먼저 돌리고, 하나라도 어긋나면 멈추고 S2에 ask.
- 로그 끝에 **"P0 판정 입력"** 블록: Δ_SK(R8 − V11), Δ_SK(R8 − R4), 3장 규칙 각 항의 참/거짓, 결론 문자열(P0 참 / P0 거짓). 판정은 S2가 하지만 규칙 계산 결과는 로그에 찍는다.
- `result.md`: 숫자는 로그에서 그대로 옮긴다. 추측에는 "(추정)". 판정은 쓰지 않는다. 디스크: 이 가설에서 지울 후보와 크기를 적는다(P0는 거의 없음).

## 실행 (큐 규칙)
- CPU 작업은 모두 **expq**로 낸다: `.venv/bin/python tools/exp_queue/expq.py submit --file <json>`(형식 `tools/exp_queue/README.md`). 요청 JSON의 `requester_dispatch`에 **네 dispatch id**를 넣는다. `kind` `cpu`, `cmd` 예 `bash analysis_v14/H25_8b_swap/run_h25.sh selftest`, `log`, `est_mem_gb` 2, `est_cores` 1, `outputs`, `done_marker`, `fail_marker`, `timeout_h` 1. 스크립트는 `set -e`와 끝 표시 줄을 넣는다.
- PROTOCOL 'S3의 큐 반영 확인' 절대로 직접 확인한다(작업 id 기록, cpu_queue.md 줄, ps, 로그 끝, 산출물 시각, Traceback 없음). 기다릴 때는 백그라운드 until 루프만 쓰고 orca 메일 폴링은 하지 않는다.
- Colab GPU는 이번 범위에 없다. 나중에 필요하면 **S4 `ctx_ea59e09f0ee3`**에 보내고 `out/orchestration/requests.md`에 한 줄 적는다(PROTOCOL 'S4 실행 요청 형식').
- 1GB 넘는 작업은 expq로. 5GB 넘는 산출물을 받기 전에 `df -h`로 남은 공간을 본다.

## 커밋
- 자기 파일만: `git add analysis_v14/H25_8b_swap/<파일들>` 뒤 `git commit -m "..." -- <같은 경로들>`. `git add -A`/`.`/stash/reset 금지. 푸시 직전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). 메시지는 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. `out/`은 커밋하지 않는다. `design.md`·`spec_S3.md`는 S2 파일이니 건드리지 않는다.
- 코드는 **결과 계산 전에** 한 번 커밋한다("실험 14-H25 코드: ... (결과 계산 전 커밋)"). 결과 뒤 `result.md`와 로그를 커밋한다.

## 보고
- 끝나면 `worker_done`(--outcome succeeded, 코드·환경 실패로 못 끝내면 failed). 본문: P0 판정 입력 값 표(SK 세 비교 점 추정·P·fold, G2 Δ̄·P7, 고침/망침, 4쌍 오답 V11 → R4 → R8), 재현 점검 결과, result.md 경로, 커밋 해시.
- 하위 에이전트(Agent 도구)는 쓰지 않는다. 사용자 승인이 필요한 일(기존 파일 삭제·덮어쓰기)은 하지 말고 S2에 ask.
- worker_done 뒤에는 대기한다. P1이 승인되면 S2가 같은 터미널로 새 지시를 보낸다.
