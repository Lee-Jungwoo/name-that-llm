# S3 "v14 실험 H39" 스펙: 상위권과의 거리 진단 — 공개 고득점 노트북 그대로 재실행 + 요소별 비교

너는 S3 "v14 실험 H39"다. 상위는 S2 "실험 설계 v14-H39"(dispatch **ctx_a65844882d7c**)다. 그 위는 S1 "가설 제안"(ctx_e33261833b1a).

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지, 그대로 따른다. 특히 'expq 요청', 'S3의 큐 반영 확인', '저장소 규칙', '보고 규칙'.
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration` (ORCA = `/home/ubuntu/.orca/cli/bin/orca`).
4. **설계: `analysis_v14/H39_top_rerun/design.md`** — 이것이 할 일의 전부다. 3장(고르는 규칙), 4장(허용 변경·대체·제출 조건), 5장(P1 표의 행), 7장(판정)은 고치지 않는다. 설계와 다르게 해야 하면 먼저 S2에 `ask`.
5. `tools/exp_queue/README.md` (expq 요청 형식).

## 기준 (v11)
Public LB 0.610(ref 59129199), 게이트 뒤 OOF BA 0.6427(커널)/0.6420(로컬), SK 0.6446. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`. 지표 코드 `analysis_v11/H4_deb_stage1_ep2/h4_eval.py`(import만).

## 할 일 (순서대로)
1. **P0-0 조사** (design 3.2): 목록·pull(노트북+메타데이터만, `-m`)·라이선스·입력 공개 여부·구성·공개 분해 노트북 Δ. 산출물 `out/v14/H39/p00_list.txt`, `out/v14/H39/pull/`, `out/v14/H39/p00_table.md`, 커밋용 요약 `analysis_v14/H39_top_rerun/p00.md`. design 3.3 규칙으로 **R1 후보, R2 후보**를 정하고 이유를 p00.md에 적는다.
   - Kaggle API 호출은 가벼운 것이라 expq 없이 직접 해도 된다(목록, pull -m, datasets metadata/files, kernels status). **데이터셋 파일·모델은 내려받지 않는다.**
2. **복사본 만들기** (design 4.1): `analysis_v14/H39_top_rerun/make_copy.py`가 `out/v14/H39/pull/<R1>/`의 원본으로 `out/v14/H39/kernel/`에 ipynb + kernel-metadata.json을 만든다(id `blkbeansoymilk/ntl-v14-h39-rerun`, **`"is_private": true`**, 입력·가속기·인터넷·docker_image 원본 그대로, 끝 셀 하나 추가). `check_copy.py`로 "앞 코드 셀 바뀐 것 0"과 메타데이터 차이 목록을 출력하고 로그를 `analysis_v14/H39_top_rerun/logs/check_copy.log`에 남긴다. 메타데이터 사본을 `analysis_v14/H39_top_rerun/kernel-metadata.json`에 둔다(커밋). **남의 ipynb는 커밋하지 않는다.**
   - 각 kernel_sources의 지금 버전 번호를 기록한다(design 4.1).
3. **커밋**(자기 파일만: design 외 네가 만든 `analysis_v14/H39_top_rerun/` 파일) 뒤 **expq `kaggle_kernel`** 요청(design 4.2): 요청 JSON은 `analysis_v14/H39_top_rerun/req/`에, `requester_dispatch`는 **너 자신의 dispatch id**, `timeout_h` 9, `kernel_dir` `out/v14/H39/kernel`, `download_dir` `out/v14/H39/rerun_out`. 큐 반영을 PROTOCOL대로 직접 확인(표 줄, 커널 이름·버전). 기다릴 때는 백그라운드 명령(`until grep ...; do sleep 60; done`), orca 메일 폴링 금지.
   - 받기 전 `df -h /home`. 끝나면 로그 끝, 제출 파일, Traceback 없음, 실행 시간을 직접 확인.
   - 실패 시 design 4.2 대체 규칙(쓴 GPU 시간 합 < 3h일 때만 R2 한 번). 코드는 고치지 않는다.
4. **제출 1회** (design 4.3, S1이 H39 스펙으로 미리 승인): 조건을 모두 확인한 뒤 expq `kaggle_submit`(`"s1_decision": true`). 작업 id·제출 ref 기록. Public LB를 `kaggle competitions submissions name-that-llm`으로 확인(백그라운드 대기, 채점 몇 시간 걸릴 수 있음). **다시 제출하지 않는다.** 조건이 하나라도 틀리면 제출하지 말고 S2에 escalation.
5. **P1 비교** (design 5장): 5.1(train OOF가 있고 out-of-fold일 때만 우리 fold·지표로), 5.2 요소 표 `analysis_v14/H39_top_rerun/p1_elements.md`(행 A~H 고정, G항 `ntl-glm53-iq3xxs-segs`가 무엇인지 꼭), 5.3 후보 목록과 H40 상위 3개. 근거는 코드 셀 번호·데이터셋 ref로, 확인 안 된 것은 "(추정)".
   - P1은 제출 채점을 기다리는 동안 해도 된다.
6. **result.md** `analysis_v14/H39_top_rerun/result.md`: 7장 판정표(L, C, 7.1·7.2 결론), 출처(원본 ref·작성자·버전·라이선스, 입력 라이선스 요약), 커널 버전·실행 시간·GPU 시간, 제출 ref, P1 요약·후보, 7.4 넘길 것, **디스크 삭제 후보와 크기**(`du -sh out/v14/H39/*`; 직접 지우지 않음, 네가 만든 임시 파일은 예외). 숫자는 로그 그대로, 추측은 "(추정)".
7. 커밋·푸시(자기 파일만, `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 푸시 전 `git pull --ff-only --rebase=false`, 커밋 메시지 한국어 + 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`).
8. `worker_done` (--outcome succeeded; 커널·채점이 대체까지 실패해 L이 없으면 failed): 본문은 한국어로 결론(7.1·7.2) → 핵심 숫자 표(L, C, v11 0.610, 실행 시간, 제출 ref) → H40 후보 3개 → 남은 일.

## 규칙
- 파일 위치: 코드·메모 `analysis_v14/H39_top_rerun/`, 산출물 `out/v14/H39/`. 노트북을 새로 쓸 일은 없다(복사본은 `out/v14/H39/kernel/`).
- 실행 큐: CPU 작업·Kaggle 커널·Kaggle 제출·1GB 넘는 작업은 **expq**(`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`). 이 가설은 Colab을 쓰지 않는다(Colab이 필요해지면 S4 `ctx_ea59e09f0ee3` + `out/orchestration/requests.md` 기록, 그 전에 S2에 ask).
- expq 요청의 `requester_dispatch`에는 **너 자신의 dispatch id**를 넣는다.
- 승인: 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask). GPU는 이 커널 하나(≤ 9h, 대체 포함 합), 제출은 1회만.
- 라이선스·저작권: 커널은 비공개로만. 우리 이름으로 공개하지 않는다. 남의 노트북 원문은 저장소에 커밋하지 않는다. 출처를 result.md에 적는다.
- 디스크: 서버 여유 약 25GB. 데이터셋·모델 파일을 받지 않는다. 5GB 넘는 것을 받기 전에 df를 확인하고, 넘으면 받지 말고 S2에 ask.
- `out/`은 커밋하지 않는다. design.md·spec_S3.md는 고치지 않는다. 다른 가설 세션의 파일은 건드리지 않는다. `git add -A`, `git stash`, `git reset`, `git checkout -- .` 금지.
- 하위 에이전트(Agent 도구)는 쓰지 않는다. 중간 보고는 필요 없다. 막히면 `send --type escalation`, 질문은 `ask`(S2에게).
