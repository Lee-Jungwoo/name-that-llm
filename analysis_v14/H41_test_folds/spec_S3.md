# S3 "v14 실험 H41": LoRA test 로짓을 fold 5개 평균으로 바꾼 판 커널 + 대리 test 점검 + 제출 1회

너는 S3 "v14 실험 H41"이다. 상위는 S2 "실험 설계 v14-H41"(dispatch **ctx_e4fd081fabde**)이다.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다. 특히 'expq 요청 (CPU·Kaggle)', 'S3의 큐 반영 확인', '저장소 규칙'.
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration` (ORCA = `/home/ubuntu/.orca/cli/bin/orca`).
4. **설계: `analysis_v14/H41_test_folds/design.md`** (이것이 일의 정의다. 판정 기준 6장은 고치지 않는다).
5. 본보기: `analysis_v14/H29_small_push/`(`make_v14_H29.py`, `check_cell.py`, `spec_S3_lb.md`, `kernel/`), `analysis_v13/H1_lora4_blend/make_v13_H1.py`, `analysis_v11/H6_gamma_nc/check_cell.py`, `analysis_v11/H4_deb_stage1_ep2/h4_eval.py`(블렌드·게이트·bootstrap). 다른 가설 파일은 import·복사만 한다.

## 기준
v11: 게이트 뒤 OOF BA 0.6427, Public LB 0.610, 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`, 커널 로그 `out/v11/final_kernel_out/name-that-llm-v11.log`.

## 파일 위치
- 코드·문서: `analysis_v14/H41_test_folds/` (로그는 `analysis_v14/H41_test_folds/logs/`)
- 노트북: 저장소 루트 `name_that_llm_v14_H41.ipynb`, 커널 폴더 `analysis_v14/H41_test_folds/kernel/name-that-llm-v14-h41.ipynb` + `kernel-metadata.json`
- 산출물: `out/v14/H41/` (`proxy/`, `kernel_out/`, `p0b/`)

## 할 일

1. **대리 test 집합** (design 4.1): `make_proxy.py` → `out/v14/H41/proxy/h41_proxy.parquet`(열 `id`, `text`, `model`, `prompt_key`, `source`) + 통계 로그. 메모리가 1GB를 넘으면(두 parquet 읽기라 넘을 것으로 봄) expq `cpu`로 낸다. 기준·제외 규칙·난수는 design 그대로.
2. **대리 데이터셋**: `out/v14/H41/proxy/`에서 비공개 Kaggle 데이터셋 `blkbeansoymilk/ntl-h41-proxy`를 만든다(`kaggle datasets create`, `dataset-metadata.json`에 비공개. 데이터셋 만들기는 expq 종류가 아니므로 직접 한다). 버전과 파일 크기를 기록.
3. **노트북 생성** `make_v14_H41.py` (design 4.2·5장):
   - 바탕 `name_that_llm_v11.ipynb`(고치지 않음). 바꾸는 것: 셀 0 머리말 한 줄, CFG `lora_test="folds"`(주석 갱신), 4.2 저장(공개 test의 `lora_full`·`lora_folds` 모두 저장, 커밋 실행에서만 대리 행 로짓 저장). 대리 부분은 `try/except`, 실패 시 `H41 PROXY FAILED` 출력. 대리 계산 조건은 `KAGGLE_IS_COMPETITION_RERUN` 없음 **그리고** `len(test) < CFG["sinkhorn_min_rows"]`.
   - `lora_test="folds"`일 때도 `full_test_logits`를 불러 `lora_full`을 저장하되, 제출에 쓰는 `lora_test`는 fold 평균이어야 한다.
   - 대리 행 데이터셋이 입력에 없으면 대리 부분은 건너뛰고 제출 경로는 v11과 같게 돈다.
   - 끝에 v11 노트북과 코드 셀 줄 단위 비교(바뀐 줄만)를 출력하고 로그로 남긴다(R4).
   - `kernel-metadata.json`: `analysis_v11/v11_final/kernel/kernel-metadata.json` 바탕, id `blkbeansoymilk/name-that-llm-v14-h41`, title·code_file 바꿈, `"is_private": true`, `dataset_sources`에 `blkbeansoymilk/ntl-h41-proxy` 추가. 나머지 같게.
4. **로컬 점검** (`check_cell.py`, CPU): 대리·저장 셀을 가짜 로짓으로 exec해 죽지 않음, 대리 데이터셋이 없을 때 건너뜀, `lora_test` 분기 논리(제출에 fold 평균이 쓰임). 노트북 JSON이 유효함.
5. 커밋(자기 파일만) 후 **expq `kaggle_kernel`**: `kernel_dir` `analysis_v14/H41_test_folds/kernel`, `download_dir` `out/v14/H41/kernel_out`(없거나 빈 폴더), `outputs`에 `submission.parquet`·`h41_test_logits.npz`·`h41_proxy_logits.npz`, `timeout_h` 8. 큐 반영을 PROTOCOL대로 직접 확인한다(표 줄, 상태, 커널 이름·버전).
6. **제출 전 점검 R1~R5** (design 6.1) — 커널 로그와 출력으로. 하나라도 틀리면 제출하지 말고 S2에 escalation(숫자·로그 줄을 붙여).
7. **P0-b 분석** `p0b.py` (design 4.3, CPU): 노트북 셀 코드를 exec해 V11 판(LoRA = `lora_full`)과 H41 판(LoRA = `lora_folds.mean(0)`)의 대리 test 경로를 계산. D_path, D_lora, ΔBA_path(프롬프트 단위 paired bootstrap 2,000회, 구간 95%, P(Δ>0)), 보정 표(엔트로피·최대 확률·NLL: fold 모델 하나·fold 평균·full·OOF), 라벨 비율, 3행 변화. 로그 `logs/p0b.log`, 표 `out/v14/H41/p0b/`.
8. **제출 문턱** (design 6.2)을 기계적으로 적용:
   - 대리 실패 또는 대리 행 < 1,000, 또는 D_path < 1.0% → **제출하지 말고** S2에 `ask`(숫자 붙임)하고 턴을 끝낸다. S2 답을 따른다.
   - ΔBA_path ≤ −0.010 이고 P(Δ>0) ≤ 0.05 → 제출하지 않고 결과 보고(worker_done).
   - 그 밖 → 9번.
9. **expq `kaggle_submit`** 1회: `"s1_decision": true`(S1이 S2 스펙으로 승인), competition `name-that-llm`, 커널 `blkbeansoymilk/name-that-llm-v14-h41`, 5번 버전, 파일 `submission.parquet`, 메시지 `v14-H41 v11 + LoRA test = fold mean`. 작업 id와 제출 ref 기록. Public LB는 `kaggle competitions submissions`로 확인(채점 약 70~80분; 기다릴 때는 백그라운드 명령. orca 메일 폴링 금지).
10. `result.md`: 대리 집합 통계, R1~R5, P0-b 표, 커널 버전·시간, 제출 ref, **Public LB**, design 6.3에 따른 판정 문구(제안), 삭제 후보와 크기(재개용 캐시·대리 로짓 등; 직접 지우지 않음). 커밋·푸시.
11. `worker_done` (succeeded; 커널·제출이 실패하면 failed): 결론 → 핵심 숫자 표(R1, D_path, ΔBA_path, Public LB) → 남은 일, 한국어로 짧게.

## 실행 큐 규칙
- CPU(1GB 넘음)·Kaggle 커널·Kaggle 제출은 **expq**(`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 형식 `tools/exp_queue/README.md`). 요청 JSON의 `requester_dispatch`에 **네 자신의 dispatch id**(네 preamble의 Dispatch id)를 넣는다. `submit`이 출력한 작업 id를 기록한다.
- Colab은 이 가설에 쓰지 않는다. 필요해지면 S2에 먼저 묻는다(Colab은 S4 `ctx_ea59e09f0ee3` + `out/orchestration/requests.md` 기록).
- 큐 반영은 PROTOCOL 'S3의 큐 반영 확인' 절대로 파일·프로세스로 직접 확인한다. 기다릴 때는 백그라운드 명령(`until grep -q ...; do sleep 60; done`).
- Kaggle GPU는 H39가 쓰고 있을 수 있다. expq가 순서를 맞춘다. 직접 커널을 push하지 않는다.

## 규칙
- PROTOCOL.md를 따른다. 자기 파일만 커밋(`git add <경로>` 뒤 `git commit -m ... -- <경로>`), `out/` 커밋 안 함, 푸시 전 `git pull --ff-only --rebase=false`. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- `design.md`와 이 스펙은 고치지 않는다. 판정 기준을 바꾸지 않는다. 숫자는 로그에서 그대로, 추측에는 "(추정)".
- 하위 에이전트(Agent 도구)를 쓰지 않는다. 다른 가설 세션의 파일은 건드리지 않는다.
- 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask).
- 제출은 최대 1회. 커널이 실패하거나 점검이 어긋나면 제출하지 말고 S2에 escalation.
- 질문은 `ORCA orchestration ask`, 막히면 `send --type escalation`, 끝나면 `worker_done`. 중간 보고는 필요 없다.
- 5GB 넘는 산출물을 받기 전에 `df`로 남은 공간을 확인한다(이 가설은 수십 MB 예상).
