# S3 "v15 실험 H2": n-gram test 점수를 fold SVC 5개 평균으로 바꾼 판 — 대리 test 점검(CPU) → (승인되면) 커널 + 제출 1회

너는 S3 "v15 실험 H2"다. 상위는 S2 "실험 설계 v15-H2"(dispatch **ctx_48eb3ca28708**)다.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다. 특히 'expq 요청 (CPU·Kaggle)', 'S3의 큐 반영 확인', '저장소 규칙'.
2. `out/orchestration/spec_v15.md` (v15 규칙).
3. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration` (ORCA = `/home/ubuntu/.orca/cli/bin/orca`).
4. **설계: `analysis_v15/H2_ng_folds/design.md`** (이것이 일의 정의다. 6장 판정 기준은 고치지 않는다).
5. 본보기 (import·복사만, 고치지 않는다):
   - `analysis_v14/H41_test_folds/` 전부: `design.md`, `result.md`, `h41lib.py`(노트북 셀 exec, `run_path`), `p0b.py`(대리 경로 비교·bootstrap), `make_v14_H41.py`(노트북 생성·줄 단위 비교), `check_cell.py`, `r_checks.py`, `req/*.json`, `kernel/`.
   - `analysis_v8/verify_v8.py`(n-gram 셀을 로컬 CPU로 그대로 실행: `NTL_INPUT`, 커널 fold로 바꾸기, 셀 14 먼저 실행, 메모리 감시), `analysis_v8/logs/verify_ngram_local.log`.
   - `analysis_v11/H4_deb_stage1_ep2/h4_eval.py`(블렌드·게이트·Sinkhorn·bootstrap, P0-c에 씀).

## 기준
v15 = 커널 `blkbeansoymilk/name-that-llm-v14-h41` v1 (ref 59304215, Public LB 0.615). 노트북 `name_that_llm_v14_H41.ipynb`(고치지 않음), 커널 출력 `out/v14/H41/kernel_out/`(로그, `oof_v10.npz`, `h41_proxy_logits.npz`, `h41_test_logits.npz`, `submission.parquet`), 대리 집합 `out/v14/H41/proxy/h41_proxy.parquet`.

## 파일 위치
- 코드·문서: `analysis_v15/H2_ng_folds/` (로그 `logs/`, 요청 JSON `req/`, 커널 폴더 `kernel/`)
- 노트북: 저장소 루트 `name_that_llm_v15_H2.ipynb`, 커널 사본 `analysis_v15/H2_ng_folds/kernel/name-that-llm-v15-h2.ipynb` + `kernel-metadata.json`
- 산출물: `out/v15/H2/` (`p0/`, `p0c/`, `kernel_out/`)

## 1단계 (승인 없이 한다: CPU만)

1. **노트북 생성** `make_v15_H2.py` (design 5장):
   - 바탕 `name_that_llm_v14_H41.ipynb`. 바꾸는 것: 셀 0 머리말 한 줄, CFG에 `ngram_test="folds"`(주석), 셀 16.
   - 셀 16: fold 루프(`ngram_oof`)에서 그 fold SVC의 test 점수(와 커밋 실행에서는 대리 점수)를 함께 계산해 모은다. `CFG["ngram_test"] == "folds"`이면 `ng_test = fold 점수 평균`, `"full"`이면 지금과 같다. 로그에 `n-gram 테스트 점수: fold SVC 5개 평균`(또는 full 문구)을 찍는다.
   - **OOF 계산은 순서와 값이 그대로여야 한다.** LinearSVC에 `random_state`가 없어 fit 순서가 시드를 정한다. fit을 더하거나 순서를 바꾸지 않는다(full SVC fit은 지금처럼 fold 뒤에 한 번).
   - full SVC도 지금처럼 항상 맞춘다(채점 재실행에서만 도는 분기를 만들지 않는다). `h2_test_logits.npz`(키 `ng_full`, `ng_folds`[5, N, 18], `ng_test`, `ids`) 저장.
   - 대리 행(H41 조건 그대로: `KAGGLE_IS_COMPETITION_RERUN` 없음 그리고 `len(test) < CFG["sinkhorn_min_rows"]`, `try/except`, 실패해도 제출 경로 진행): `ng_full`·`ng_folds`만 `h2_proxy_logits.npz`(키 `ng_full`, `ng_folds`, `ids`)에 저장. **LoRA·DeBERTa 대리 로짓은 다시 계산하지 않는다**(H41 대리 호출을 건너뛰게 한다). LoRA `h41_test_logits.npz` 저장(3행)은 그대로 둬도 된다.
   - 끝에 기준 노트북과 코드 셀 줄 단위 비교(바뀐 줄만)를 출력하고 로그로 남긴다(R4). 셀 14·24·26·30·32·34는 글자 그대로여야 한다.
   - `kernel-metadata.json`: `analysis_v14/H41_test_folds/kernel/kernel-metadata.json` 바탕, id `blkbeansoymilk/name-that-llm-v15-h2`, title·code_file만 바꿈, `"is_private": true`, 나머지 같게.
2. **P0-a** `p0a_ng.py` (design 4.1·4.2, expq `cpu`, `est_mem_gb` 9.5, `timeout_h` 3):
   - **새 노트북**의 셀 8·10·14·16을 로컬에서 그대로 exec한다(`verify_v8.py` 방식, 커널 fold는 `out/v11/final_kernel_out/ntl_lora_v9_oof.npz` 키 `fold`, 셀 14는 그대로 먼저 실행). test = 공개 3행, 대리 = `h41_proxy.parquet`. 이것이 노트북 셀 16의 로컬 점검도 겸한다.
   - C0: 셀 16이 풀 행렬을 지우기 전에 `fit_svc(np.arange(len(train)), ngram_w)`를 **한 번 더** 불러 `ng_full_c0`(대리·test)를 만든다. 이 fit은 노트북에 넣지 않고 실행 스크립트에서만 한다(셀 소스를 `del` 줄 앞에서 나눠 exec하는 식).
   - 저장: `out/v15/H2/p0/h2_ng_local.npz` (대리·test의 `ng_full`, `ng_folds`, `ng_full_c0`, 로컬 `oof_ng`, ids), 풀 표본 id 목록.
   - R0-1(풀 표본 88,107행, 라벨별 수), R0-2(대리 id·정규화 sha1이 풀 표본·train과 겹치는 수; sha1 정규화는 `make_proxy.py`의 `norm_sha1`), R0-3(로컬 OOF BA 0.5012 ± 0.002, 커널 OOF와 1순위 일치 ≥ 0.99, 대리 `ng_full` vs 커널 `ng` 1순위 일치 ≥ 0.98, 값·상관·최대 차이)을 로그에 찍는다. fit마다 걸린 시간과 최대 메모리도 찍는다.
   - 시작 전 MemAvailable 확인, 실행 중 2GB 아래면 스스로 끝나게 한다(`verify_v8.py`의 MemoryWatch).
3. **P0-b** `p0b.py` (design 4.3, CPU 가벼움; 1GB 넘으면 expq):
   - 판 V15 / H2 / C0 / K / F0~F4, 지표 표 전부(D_path, D_path(C0), ΔBA_path + bootstrap 2,000회 프롬프트 단위, 고침/망침, 단계별, n-gram 단독 상관·D_ng·일치율, 보정 T = 0.2, 환경 K − V15, 3행, 라벨·출처).
   - R0-4: K 판 경로 끝 BA = 0.5707.
   - 끝에 **design 6.1 표를 위에서 아래로 기계 적용**한 줄을 찍는다(몇 번 줄에 걸렸는지와 숫자).
   - 로그 `logs/p0b.log`, 표 `out/v15/H2/p0/`.
4. 코드·로그를 커밋·푸시한다(자기 파일만).
5. **P0-c** `p0c_nested.py` (design 4.4, expq `cpu`, `est_mem_gb` 9.5, `timeout_h` 5): 5 × 4 = 20번 fit. 결과는 참고다. 큐에 넣고 반영을 확인한 뒤 6번으로 간다(끝나기를 기다리지 않는다).
6. **S2에 `ask`** 하고 턴을 끝낸다. 질문 본문: R0-1~4 결과, D_path, D_path(C0), ΔBA_path(구간, P), 고침/망침, D_ng·상관, 3행 변화, 6.1에서 걸린 줄. "커널·제출로 가도 되는가?"
   - R0가 하나라도 틀리면 ask가 아니라 **escalation**(숫자·로그 줄 붙임).

## 2단계 (S2 답에 따라)

- **S2가 "가지 않는다"고 답하면**: P0-c가 끝나기를 기다려(백그라운드 `until grep -q ...` 방식, orca 메일 폴링 금지) `result.md`를 쓰고 커밋·푸시, `worker_done`.
- **S2가 "간다(S1 승인)"고 답하면**:
  7. expq `kaggle_kernel`: `kernel_dir` `analysis_v15/H2_ng_folds/kernel`, `download_dir` `out/v15/H2/kernel_out`(없거나 빈 폴더), `outputs`에 `submission.parquet`·`h2_test_logits.npz`·`h2_proxy_logits.npz`, `timeout_h` 8. 큐 반영을 PROTOCOL대로 직접 확인(표 줄, 상태, 커널 이름·버전). 직접 push하지 않는다.
  8. **제출 전 점검 R1~R6** (design 5.1) `r_checks.py`. R6은 커널 대리 점수로 P0-b를 다시 돌린 값이다(같은 `p0b.py`에 입력만 바꿔서). 하나라도 틀리면 **제출하지 말고** S2에 escalation(숫자·로그 줄).
  9. 모두 맞으면 expq `kaggle_submit` 1회: `"s1_decision": true`(S2 답에 S1 승인이 적혀 있을 때만), competition `name-that-llm`, 커널 `blkbeansoymilk/name-that-llm-v15-h2`, 7번 버전, 파일 `submission.parquet`, 메시지 `v15-H2 v15 + n-gram test = fold SVC mean`. 작업 id와 제출 ref 기록. Public LB는 `kaggle competitions submissions -c name-that-llm`으로 확인(채점 약 80분; 기다릴 때는 백그라운드 명령).
  10. `result.md`, 커밋·푸시, `worker_done`.

## result.md에 넣을 것
- R0-1~4, P0-b 표 전부, P0-c 표(참고), 6.1 기계 적용 결과.
- 커널을 돌렸으면: 버전·시간, R1~R6, 제출 ref, **Public LB**, design 6.2에 따른 판정 문구(제안). 판정은 S2가 한다.
- 삭제 후보와 크기(`out/v15/H2/` 아래, Kaggle 커널; 직접 지우지 않는다).
- 숫자는 로그에서 그대로, 추측에는 "(추정)".

## 실행 큐 규칙
- CPU(1GB 넘음)·Kaggle 커널·Kaggle 제출은 **expq**(`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 형식 `tools/exp_queue/README.md`). 요청 JSON의 `requester_dispatch`에 **네 자신의 dispatch id**(네 preamble의 Dispatch id)를 넣는다. `submit`이 출력한 작업 id를 기록한다. 스크립트는 `set -e`와 끝 표시 줄을 넣는다.
- P0-a·P0-c는 8.5GB쯤 쓰는 무거운 작업이다. expq가 혼자 돌린다. 직접 돌리지 않는다.
- Colab은 이 가설에 쓰지 않는다. 필요해지면 S2에 먼저 묻는다(Colab은 S4 `ctx_ea59e09f0ee3` + `out/orchestration/requests.md` 기록).
- 큐 반영은 PROTOCOL 'S3의 큐 반영 확인' 절대로 파일·프로세스로 직접 확인한다. 기다릴 때는 백그라운드 명령(`until grep -q ...; do sleep 60; done`).

## 규칙
- PROTOCOL.md를 따른다. 자기 파일만 커밋(`git add <경로>` 뒤 `git commit -m ... -- <경로>`), `out/` 커밋 안 함, 푸시 전 `git pull --ff-only --rebase=false`. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- `design.md`와 이 스펙, 다른 가설의 파일(`analysis_v14/H41_test_folds/` 포함), `name_that_llm_v14_H41.ipynb`는 고치지 않는다. 판정 기준을 바꾸지 않는다.
- 하위 에이전트(Agent 도구)를 쓰지 않는다.
- 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask).
- **Kaggle GPU 커널과 제출은 S2의 답(= S1 결정)이 있을 때만 낸다.** 제출은 최대 1회.
- 질문은 `ORCA orchestration ask`, 막히면 `send --type escalation`, 끝나면 `worker_done`(커널·제출이 실패하면 `--outcome failed`). 중간 보고는 필요 없다. 본문은 결론 → 핵심 숫자 표 → 남은 일, 한국어로 짧게.
- 5GB 넘는 산출물을 받기 전에 `df`로 남은 공간을 확인한다(이 가설은 수십 MB 예상).
