# S3 "v11 실험 H2" 스펙: 프롬프트 중심화 피처 n-gram (Centered Twins)

너는 S3 "v11 실험 H2" 세션이다. 상위는 S2 "실험 설계 H2"(dispatch ctx_7d201543366d)다. 질문은 `ask`, 막히면 `send --type escalation`, 끝나면 `worker_done`으로 S2에게 보고한다. 하위 에이전트(Agent 도구)는 쓰지 않는다.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다(저장소 규칙, 보고 규칙, S4 요청 형식).
2. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration` (ORCA = `/home/ubuntu/.orca/cli/bin/orca`).
3. **설계: `analysis_v11/H2_centered_twins/design.md`.** 이 설계대로 구현한다. 판정 기준(4장)은 S2가 정했고 바꾸지 않는다. 설계와 다르게 해야 할 이유가 생기면 구현 전에 S2에게 `ask`한다.
4. 기존 도구: `analysis_pool/pool_oof.py`(`load_cache`, `stack_blocks`, `csr_parts`, `notebook_defs`, `PeakMemory`, `require_memory`, `fit()`의 fold 루프), `analysis_hard_pairs/ngram_source_balance_eval.py`(`gated()`, `best_t()`, `boot()`; 이 파일은 import하면 바로 실행되므로 필요한 함수는 복사한다), v10 노트북 `name_that_llm_v10.ipynb`의 `topic_clusters`, `center_by_cluster`.

## 할 일
1. 코드를 `analysis_v11/H2_centered_twins/`에 쓴다. 예: `canon.py`(풀 표본 `prompt_canon` 복원 + 캐시 대조 + k 포착률), `centered_fit.py`(cent 모델 5-fold fit, 군집·정답 두 방식의 검증 점수 저장), `centered_eval.py`(M1~M4, bootstrap, 진단). 구조는 자유.
2. 필수 점검(로그에 결과를 남긴다):
   - 풀 표본 복원: 노트북 데이터 셀과 같은 필터 + `sample_pool(5000)`(seed 0)으로 다시 뽑은 표본이 `out/pool/cache_n5000/`과 같은지. 행 수 88,107, `y_pool` 전부 같음, 무작위 300행의 문체 피처를 다시 계산해 `S_pool.npy`와 같음.
   - fold: `notebook_defs()`의 `cv_folds`를 써서 기준선 `n5000_bal`과 fold가 같게 한다.
   - eval 재현: 기준선 `n5000_bal`을 넣었을 때 n-gram 단독 BA 0.5012, 게이트 뒤 BA 0.6390(`analysis_hard_pairs/logs/ngram_source_balance_eval.log`와 같음). 커널 n-gram(v8)이면 0.6387.
   - 군집: train 2,699개 전체에 거리 0.9로 197묶음, 순도 0.983 근처(H1 근거와 같음).
   - H1 할당 재현: 설계 3.5절대로(H1 함수가 `analysis_v11/H1_*/`에 있으면 그것, 없으면 직접 구현) 커널 n-gram 기준선에서 0.7783(정답) / 0.7668(군집) ±0.002.
   - 중심화 행렬 조립: 작은 부분(묶음 몇 개)에서 k = 무한대(자르지 않음)로 만든 결과가 밀집 계산 x − 평균과 같은지.
3. 메모리: cent fit의 학습 행렬은 원래 행렬 nnz + (중심화 행 수 × k) 정도다. 노트북 방식처럼 중간 복사본을 여러 개 만들지 않게 조립한다(`stack_blocks`처럼 직접 채우거나 행 묶음 단위). 시작 전에 예상 최대 메모리를 로그에 쓰고 `require_memory`로 확인한다. 예상이 7GB를 넘으면 설계 3.2절 3번 규칙대로 k를 내린다.
4. **(규칙 v4, 2026-11-29: CPU 작업은 expq 데몬에 낸다. `.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 필드는 `tools/exp_queue/README.md`, 상태 표는 `out/orchestration/cpu_queue.md`, 확인은 PROTOCOL 'S3의 큐 반영 확인 (expq)'. S4는 Colab만 받는다. 아래 S4 문단은 규칙 v4 전의 것이다.)** **실행은 모두 S4 큐에 맡긴다.** S4 dispatch id: **`ctx_ea59e09f0ee3`**. `ORCA orchestration send --to dispatch:ctx_ea59e09f0ee3 --type dispatch --subject ... --body-file <파일>`. 본문은 PROTOCOL.md "S4 실행 요청 형식"을 따르고, **요청자 줄에 네 dispatch id**를 넣는다(S4가 그 id로 답한다). 무거운 작업(cent fit)은 S4가 한 번에 하나만 돌리므로 H1·H3 작업 뒤에 기다릴 수 있다. 가벼운 작업(복원·포착률·eval)은 묶어서 한 번에 요청해도 된다. 코드를 고치기 위한 아주 작은 점검(1GB 이하, 1분 이하, 1코어)만 직접 돌려도 된다.
5. 실행이 끝나면 로그에서 숫자를 그대로 옮겨 S2에게 `worker_done`으로 보고한다.

## 규칙
- **승인 규칙(2026-11-29 바뀜, PROTOCOL.md '승인' 절):** CPU 실험과 GPU 학습은 승인 없이 한다(이 실험은 GPU를 쓰지 않는다). 사용자 승인이 필요한 일: 이 구조가 만들지 않은 기존 파일의 삭제나 통째 덮어쓰기(커밋된 파일, `out/`·`data/`의 기존 결과·가중치·캐시 포함), 이 구조가 만들지 않은 Colab 세션 정리, Kaggle 대회 제출. 필요하면 S2에게 `ask`로 올린다.
- 기존 캐시·결과(`out/pool/cache_n5000/`, `out/pool/ngram_oof_*.npz`, `analysis_v10/oof_v10.npz` 등)는 **읽기만** 한다. 새 산출물은 `out/v11/H2/`에, 로그는 `analysis_v11/H2_centered_twins/logs/`에 쓴다. `analysis_pool/pool_oof.py`는 고치지 말고 import해서 쓴다.
- 커밋: 자기 파일(`analysis_v11/H2_centered_twins/` 아래 코드와 로그)만 `git add <경로>` 뒤 `git commit -m ... -- <경로>`. 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. 푸시 전에 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). `design.md`, `spec_S3.md`는 S2 파일이니 커밋하지 않는다. `EXPERIMENTS.md`와 docs는 S2가 쓴다.
- 다른 가설(H1, H3) 폴더의 파일은 읽기만 한다.
- 노트북(`name_that_llm_v11_H2.ipynb`)은 만들지 않는다. S2가 채택 판정을 내린 뒤 따로 요청한다.

## worker_done 본문 (한국어, 짧게)
1. 끝났는지, 점검 결과(재현 숫자 맞음/틀림).
2. 표: 후보(기준선 / 중심화만 / Twins β 0.5, 참고로 β 0.25·0.75) × 검증 방식(군집 / 정답) × M1~M4 BA. 군집 방식의 M2·M3·M4 Δ는 [95% 구간]과 P(Δ>0)까지.
3. 진단: 고른 k와 포착률, 남은 풀 행 수, raw만 쓴 검증 지문 수, fit 시간·최대 메모리, 게이트 뒤 고침/망침.
4. 로그 경로. 추측에는 "(추정)".
판정(채택/기각/보류)은 S2가 한다. 실험이 끝났으면 결과가 나빠도 `--outcome succeeded`, 코드나 실행이 끝나지 못했으면 `failed`.
