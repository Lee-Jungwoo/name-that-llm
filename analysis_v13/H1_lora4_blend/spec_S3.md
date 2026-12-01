# S3 "v13 실험 H1": v4 4B LoRA를 네 번째 분기 0.2로 섞은 추론 커널 + R1 + 제출

너는 S3 "v13 실험 H1"이다. 상위는 S2 "실험 설계 v13-H1"(dispatch ctx_a7c4b84d5de0)이다. **오늘 아침 9시(KST)까지 Public LB가 나와야 한다.** 서두르되 점검은 빼지 마라.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다. 특히 'expq 요청', 'S3의 큐 반영 확인', '저장소 규칙'.
2. `out/orchestration/spec_v13.md` (v13 규칙). 기준은 **v11**이다(PROTOCOL의 v10 기준 수치보다 우선).
3. **설계 `analysis_v13/H1_lora4_blend/design.md`** (이 일의 전부). 3장(노트북·커널), 4장(순서 P1~P7과 통과 조건), 5장(R1과 판정 기준).
4. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 할 일 (설계 4장 순서)
- **P1** `analysis_v13/H1_lora4_blend/make_v13_H1.py`: `name_that_llm_v11.ipynb`를 복사해 `name_that_llm_v13_H1.ipynb`(저장소 루트)와 `analysis_v13/H1_lora4_blend/kernel/name-that-llm-v13-h1.ipynb`(바이트까지 같음), `kernel/kernel-metadata.json`을 만든다. 바꾸는 것은 설계 3.1절 1~4번뿐이다. 셀을 찾을 때는 `analysis_v11/v11_final/make_v11.py`처럼 셀 머리 assert와 `sub()`(정확히 한 번 나오는 문자열 바꾸기)를 쓴다. 끝에 v11과의 코드 셀 diff를 출력한다(`logs/make_v13_H1.log`). **v11 노트북은 고치지 않는다.**
  - v4 로더는 새 함수로 둔다(v11 `load_lora`는 `lora_pool_mode` assert 때문에 v4 가중치를 못 읽는다). v4 cfg: `echo_input` True, `keep_layers` 18, `depths` [2,4,6,9,12,15,18], `max_len` 384, `lora_r` 16, `lora_alpha` 32, `lora_pool_mode` 없음. 로컬 사본 `data/weights_v4/*.pt`(Kaggle 데이터셋과 같은 파일)로 확인할 수 있다. torch는 `out/v11/H4/smoke/venv/bin/python -I`에 있다(`.venv`에는 없음).
  - 메타데이터: `analysis_v11/v11_final/kernel/kernel-metadata.json`을 바탕으로 id/title/code_file을 `name-that-llm-v13-h1`로, `dataset_sources`에 `blkbeansoymilk/ntl-lora-weights-v4-echo-cv`를 더한다. `"is_private": true`.
- **P2** `analysis_v13/H1_lora4_blend/check_cell.py`: 설계 4장 P2. 노트북 셀 코드를 그대로 exec해(`analysis_v11/H6_gamma_nc/check_cell.py`, `analysis_v11/v11_final/run_check.sh` 방식 참고) h1lib D4B와 argmax가 2,699행 모두 같은지, `lora4` 몫 0이면 V11과 같은지 본다. v4 로더·npz 저장 부분은 CPU 가짜 상태로 단위 점검한다. 로그 `logs/check_cell.log`. 가벼우면(1GB 미만, 몇 분) 직접 돌려도 되고, 넘으면 expq `cpu`로 낸다.
- **P3** expq `kaggle_kernel`: `kernel_dir` `analysis_v13/H1_lora4_blend/kernel`, `download_dir` `out/v13/H1/kernel_out`(없거나 빈 폴더), `outputs` = `out/v13/H1/kernel_out/` 아래 `submission.parquet`, `oof_v10.npz`, `ntl_lora_v4_oof.npz`, `done_marker` "submission.parquet 저장 완료", `timeout_h` 8, `job_id` `v13_h1_kernel`. 큐 반영을 PROTOCOL대로 직접 확인한다(표 줄, 커널 이름·버전). 기다릴 때는 백그라운드 until 루프를 쓴다(orca 메일 폴링 금지).
  - **05:15 KST까지 커널 상태가 running/complete가 아니면**(QUEUED 등) S2에 한 줄 알린다(`send --type status`).
- **P4** R1 `analysis_v13/H1_lora4_blend/h1_r1.py`(`analysis_v12/H1_blend_w/h1lib.py` import): 설계 5장 R1. 커널 OOF로 D4B SK 0.6479 ± 0.001, V11 SK 0.6446 ± 0.001. 함께 보고할 줄(로짓 최대 차이, argmax 차이 수, M1·M2, 커널 로그의 v4 OOF BA·온도·게이트 뒤·SK 줄)도 찍는다. 로그 `logs/h1_r1.log`, 끝 줄에 `R1 통과` 또는 `R1 실패`.
  - **R1 실패면 제출하지 말고** 바로 S2에 `send --type escalation`으로 숫자를 붙여 알린다.
- **P5** R1 통과면 바로 expq `kaggle_submit`을 낸다. S1이 미리 승인한 1회다(S2를 기다리지 않는다).
  - `"s1_decision": true`, `competition` `name-that-llm`, `kernel` `blkbeansoymilk/name-that-llm-v13-h1`, `kernel_version`(커널 로그의 실제 버전), `file` `submission.parquet`, `message` "v13-H1 v9 0.4 + v4 0.2 (S1 승인 v13-H1 (spec_S2_v13_H1.md, R1 통과 조건))", `job_id` `v13_h1_submit`.
  - 제출은 이 한 번뿐이다. 실패하면 다시 내지 말고 S2에 알린다.
- **P6** 부 지표(채점을 기다리는 동안): `analysis_v12/H6_qwen8b_lora/h6_eval.py --h6 out/v13/H1/kernel_out/ntl_lora_v4_oof.npz`와 `sim_h6.py --h6 <같은 파일>`(`--csv`는 주지 않거나 `out/v13/H1/` 아래)를 돌리고 출력을 `analysis_v13/H1_lora4_blend/logs/h6_eval_v4k.log`, `sim_h6_v4k.log`로 받는다. 그 스크립트들은 고치지 않는다. 로그의 "H6" 군이 커널 v4 분기다. 1GB가 넘거나 오래 걸리면 expq `cpu`로 낸다(v12-H6 평가는 2분 27초, RSS 0.44GB였다).
- **P7** 채점 확인: `.venv/bin/kaggle competitions submissions -c name-that-llm`을 백그라운드 until 루프(예: 5분 간격)로 보고 COMPLETE가 되면 Public LB를 옮긴다. 채점은 약 85~95분 걸린다(추정). **08:50 KST까지 안 나오면** 그때까지의 숫자로 보고한다.

## 보고 (S2에게)
- `result.md`(`analysis_v13/H1_lora4_blend/result.md`): R1 표, 커널 버전·실행 시간, 제출 ref, Public LB, 부 지표 표(M1·M2·SK, Δ vs V11과 P·fold, G2 Δ̄와 P 7개 최솟값, 8쌍 상호 오답 V11 → 새 블렌드). 숫자는 로그에서 그대로 옮기고 추측에는 "(추정)"을 붙인다. **판정은 쓰지 않는다**(S2가 한다).
- 커밋: 자기 파일만(`make_v13_H1.py`, `check_cell.py`, `h1_r1.py`, `name_that_llm_v13_H1.ipynb`, `kernel/`, `logs/`, `result.md`). `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 푸시 전 `git pull --ff-only --rebase=false`. `out/`은 커밋하지 않는다. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. design.md·spec_S3.md는 S2 파일이니 건드리지 않는다.
- 끝나면 `worker_done`(Public LB가 나왔거나 08:50이 지났으면). 본문: 결론(숫자만) → 핵심 숫자 표 → 남은 것. 막히면 `send --type escalation`, 질문은 `ask`.

## 규칙 요약
- expq 요청 본문의 `requester_dispatch`에는 **네 dispatch id**(네 preamble에 있는 것), `requester_name`은 "v13 실험 H1".
- CPU·Kaggle 커널·1GB 넘는 작업은 expq. Colab은 이번에 쓰지 않는다(필요하면 S4 `ctx_ea59e09f0ee3` + `out/orchestration/requests.md` 기록이지만, 이 실험에는 필요 없다).
- 승인된 것: Kaggle GPU 커널 1회(코드 버그로 실패해 고친 재실행 1회까지), 제출 1회(R1 통과 조건). 그 밖의 GPU·제출, 기존 파일 삭제·덮어쓰기는 S2에 `ask`.
- 하위 에이전트(Agent 도구)와 helper 워커는 쓰지 않는다. 다른 가설 세션의 파일은 건드리지 않는다.
