# S3 "v11 실험 H11" 스펙: 공개 데이터를 DeBERTa Stage 2에 더하기

너는 S3 "v11 실험 H11" 세션이다. 상위는 S2 "실험 설계 H11"(dispatch **ctx_417b99c08b4d**)다. 질문은 `ask`, 막히면 `send --type escalation`, 끝나면 `worker_done`으로 S2에게 보고한다. 하위 에이전트(Agent 도구)는 쓰지 않는다. 저장소: `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm` (main, 모든 세션이 같은 체크아웃).

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다(승인, 저장소 규칙, 보고 규칙, 'expq 요청', 'S4 실행 요청 형식', 'S4 메시지 유실 대비', **'S3의 큐 반영 확인'**).
2. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration` (ORCA = `/home/ubuntu/.orca/cli/bin/orca`).
3. **설계: `analysis_v11/H11_aug_stage2/design.md`.** 이 설계대로 구현한다. 판정 기준(6장)은 S2가 정했고 바꾸지 않는다. 설계와 다르게 해야 할 이유가 생기면 구현 전에 S2에게 `ask`한다.
4. 참고(읽기만): H4 자료 `analysis_v11/H4_deb_stage1_ep2/`(`design.md`, `spec_S3.md`, `make_v11_H4.py`, `colab/`, `h4_eval.py`), `name_that_llm_v11_H4.ipynb`, H4 실행 기록 `out/v11/H4/`(`chain.log`, `v11c0.log`, `fetch.log`, `req/`의 S4 요청 본문). H9 필터 코드 `analysis_v11/H9_aug_gemini/h9_pool.py`의 `cmd_filter`(누수 공간은 `analysis_v11/H3_pool1125/h3_pool.py`의 `leak_space`), H9 결과 `analysis_v11/H9_aug_gemini/result.md` 2장. S5 문서 `docs/09_aug_pairs.md`. `tools/exp_queue/README.md`.

## 할 일 (1단계: 데이터, 학습, 평가)

1. **공개 행 필터 (CPU = expq).** `analysis_v11/H11_aug_stage2/h11_filter.py`. 설계 3장 그대로. H9의 누수 공간과 필터 함수는 import하거나 네 폴더에 복사해 쓴다(다른 가설 파일은 고치지 않는다. import하면 그 파일의 md5를 로그에 남긴다). 데이터 `data/aug_pairs/c0nn1e_gemini_37_38/generations.csv`, `data/aug_pairs/markbarney_five_models_1k/passages.csv`는 읽기만 한다.
   - 로그 `analysis_v11/H11_aug_stage2/logs/h11_filter.log`: 단계별 남은 행 수, 다시 잰 τ1(0.184 ± 0.0005), 통과 짝 수, sim·cos 분포, 뽑은 행의 라벨별 수(각 600이어야 함), 단어 수 평균, em dash DF. **c0nn1e 행의 sim·cos가 H9 `out/v11_H9/aug_rows.parquet`의 같은 id 값과 같은지** 확인해 적는다(최대 절대 차이).
   - 통과 짝이 600개보다 적으면 멈추고 S2에게 `ask`.
   - 산출물 `out/v11/H11/ntl_h11_aug_stage2.csv` (열 `id, model, text, source, prompt_id`, 2,400행)와 진단용 `out/v11/H11/aug_rows_all.parquet`(통과한 모든 행과 필터 값).
2. **노트북.** `analysis_v11/H11_aug_stage2/make_v11_H11.py`로 `name_that_llm_v11_H4.ipynb`(md5 `aeb225d1d56138d4ad50e2893922c05a`를 먼저 확인, 다르면 S2에게 `ask`) → `name_that_llm_v11_H11.ipynb`. `make_v11_H4.py`처럼 `sub()`로 정확히 바꾸고 assert한다. 바꾸는 것은 설계 5.1절과 4장(가중치 식)이다.
   - 가중치 계산은 노트북 안의 작은 함수 하나로 두고, 그 함수를 CPU에서 단위 점검한다: 공개 행 0개면 `weights=None` 경로, 라벨별 무게 합 = 그 라벨의 train 행 수(정규화 전), 평균 1(정규화 뒤), 세 종류 값의 비 1 : 2/3 : (1/3)·n_t/600. 점검 로그 `logs/weights_check.log`(가벼우면 직접 실행해도 된다: 1GB 이하, 1분 이하, 1코어).
   - 공개 행 파일은 `find_optional(CFG["deb_stage2_aug_file"])` 또는 WORK_DIR에서 찾고, `deb_stage2_aug=True`인데 없으면 assert로 멈춘다(조용히 건너뛰지 않음).
3. **Colab 도구.** H4의 `analysis_v11/H4_deb_stage1_ep2/colab/`을 `analysis_v11/H11_aug_stage2/colab/`에 복사해 고친다: 서버 저장 위치 `out/v11/H11/`(C0b는 `out/v11/H11/c0/`), 세션 이름 `ntl-v11h11`, 받을 파일 이름(`ntl_deb_v11h11_*`, `deb_curve_v11h11*.csv`, 실행 로그), 이어 하기 대상, **입력 업로드**: `out/v10/ntl_deb_v10_stage1.pt`(md5 `5bd3cb4c0fcaeeb13d4a0e556e40e2a9`, 읽기만)와 `out/v11/H11/ntl_h11_aug_stage2.csv`. `out/v10/`, `out/v11/H4/`에는 **쓰지 않는다**(H4 `fetcher.sh`를 그대로 돌리면 `out/v11/H4`에 쓰므로 반드시 고친 사본을 쓴다).
   - 실행 사본 두 개: H11 = `{"deb_file_tag": "v11h11", "deb_stage1b": false, "deb_stage2_aug": true}`(노트북 기본값과 같게), C0b = `{"deb_file_tag": "v11h11c0", "deb_stage1b": false, "deb_stage2_aug": false, "deb_skip_full": true}`.
   - 순서: H11(fold 5개 → 전체) → 남은 VM 수명 ≥ 1시간이면 C0b. `NTL_STOP_AT` = VM 시작 + 7.3시간.
4. **실행 요청 (Colab = S4).** S4 dispatch id **`ctx_ea59e09f0ee3`**. `ORCA orchestration send --to dispatch:ctx_ea59e09f0ee3 --type dispatch --subject ... --body-file <파일>`. 본문은 PROTOCOL "S4 실행 요청 형식"을 따르고 `종류: colab`, **요청자 줄에 네 dispatch id**를 넣는다. 정확한 실행 절차(스크립트, 환경 변수, 세션 이름, 받을 파일과 위치, 완료 판정 `== DEB RUN DONE ==`·실패 판정 문자열)를 적는다. **`out/orchestration/requests.md`에도 한 줄 적는다.** 반영 확인은 PROTOCOL 'S3의 큐 반영 확인 (S4)'대로(15분 안에 `queue.md`에 요청 줄, 30분 안에 알림 없으면 한 번 재전송 + requests.md에 "재전송").
   - 모르는 Colab 세션(`pgv4-*`)이 자리를 쓰면 기다린다(절대 건드리지 않는다). 3시간 넘게 자리가 안 나면 S2에게 알리고 Kaggle 커널(비공개)로 넘길지 묻는다.
   - **필수 점검(실행 중, 로그에서):** 시작 가중치 md5, "Stage 1b 안 함" 줄, fold 분할이 커널과 같음("True", KFold BA 0.3145), fold 0 첫 줄의 행 수(train 2,159 + 공개 2,400)와 스텝(설계 예상 570, warmup 57), **fold 0 `val 0` 손실 1.2071 · BA 0.5296 (± 0.003, H4 C0 로그 값)**, 가중치 요약 줄, fp16 overflow 수. 어긋나면 S4에 멈추라고 하고 S2에 알린다. fold 부분 OOF가 `out/v11/H11/`로 받아지는지(fetch.log, md5) 본다.
5. **평가 (CPU = expq).** `analysis_v11/H4_deb_stage1_ep2/h4_eval.py`를 `analysis_v11/H11_aug_stage2/h11_eval.py`로 복사해 고친다(설계 6.1절과 7장). 입력: BASE = `analysis_v10/oof_v10.npz`의 `deb_logits`, H11 = `out/v11/H11/ntl_deb_v11h11_oof.npz`, C0a = `out/v11/H4/c0/ntl_deb_v11c0_oof.npz`(읽기만), C0b = `out/v11/H11/c0/ntl_deb_v11h11c0_oof.npz`(없으면 "C0b 없음"). n-gram·LoRA = `oof_v10.npz`의 `ng_logits`·`lora_logits`, fold = `analysis_v4/oof_v4.npz`.
   - 재현 점검: BASE로 M0 0.5765, M1 0.6320, M2 0.6383, 게이트 + Sinkhorn 0.6390 (± 0.0005). C0a 값은 H4 평가 로그(`analysis_v11/H4_deb_stage1_ep2/logs/h4_eval.log`)가 있으면 같아야 한다.
   - 로그에 쓸 것: 네 군의 M0·M1·M2·Sinkhorn·nested·M3, Δ(H11 − BASE, H11 − C0a, H11 − C0b, C0a − BASE, C0b − BASE) [95% 구간] P(Δ>0), fold별 M2 Δ, 잡음 N, 설계 6.2절 조건 (1)~(6)과 기각 조건 각각의 참/거짓, 7장 진단 전부(특히 블렌드 1순위 불일치, "BASE 게이트 뒤 오답·H11 DeBERTa 단독 정답" 수, 대상 4개 라벨 예측 수와 과대 예측 경고).
   - 실행은 expq `kind: cpu`(`requester_dispatch`에 **네 dispatch id**), 로그 `analysis_v11/H11_aug_stage2/logs/h11_eval.log`. 공개 행 없이 BASE를 H11 자리에 넣는 `--selftest`를 먼저 돌려 코드 경로를 확인해도 된다.
6. `analysis_v11/H11_aug_stage2/result.md`에 결과를 정리하고(존댓말, 짧은 문장, 표, 숫자는 로그에서 그대로), 자기 파일을 커밋·푸시한다. 그다음 S2에게 `worker_done`으로 보고한다(아래 형식). 판정은 S2가 한다.

## 2단계 (S2가 "채택"을 알릴 때만)
설계 8장: 비공개 Kaggle 데이터셋(`ntl_deb_v11h11_oof.npz`, `ntl_deb_v11h11_full.pt`, `ntl_deb_base/`)과 커널 폴더 `analysis_v11/H11_aug_stage2/kernel/`(`"is_private": true`)를 **준비만** 한다. **커널 실행·push와 대회 제출(`kaggle_submit`)은 하지 않는다.** S1이 정하면 따로 지시가 간다.

## 규칙
- **승인(PROTOCOL '승인'):** GPU 학습(Colab/Kaggle 커널)과 CPU 실험은 승인 없이 한다. 사용자 승인이 필요한 것은 이 구조가 만들지 않은 기존 파일 삭제·통째 덮어쓰기뿐이다(`out/v10/`, `out/v11/H4/`, `out/v11_H9/`, `data/`, 커밋된 파일 등). 필요하면 S2에게 `ask`.
- 새 산출물은 `out/v11/H11/`, 코드·로그는 `analysis_v11/H11_aug_stage2/`, 노트북은 `name_that_llm_v11_H11.ipynb`. 다른 가설 폴더와 `analysis_v10/`은 읽기만 한다.
- 실행 큐: CPU 작업은 expq(`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 필드는 PROTOCOL 'expq 요청'과 README, `requester_dispatch`에 네 dispatch id, `submit`이 출력한 작업 id를 기록). Colab만 S4. 큐 반영은 파일과 프로세스로 직접 확인하고, 기다릴 때는 백그라운드 명령을 쓴다(orca 메일 폴링 금지).
- 커밋: 자기 파일(`analysis_v11/H11_aug_stage2/` 아래 코드·로그·result.md, `name_that_llm_v11_H11.ipynb`)만 `git add <경로>` 뒤 `git commit -m ... -- <경로>`. 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. 푸시 전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). `design.md`, `spec_S3.md`는 S2 파일이니 커밋하지 않는다. `EXPERIMENTS.md`와 docs는 S2가 쓴다. `.pt`·`.npz`·`.csv` 큰 파일과 `out/`은 커밋하지 않는다.

## worker_done 본문 (한국어, 짧게)
1. 끝났는지, 필수 점검 결과(필터 행 수·τ1·H9 값 일치, 가중치 점검, md5, fold 분할, fold 0 `val 0`, 스텝, eval 재현 숫자).
2. 표: BASE / H11 / C0a / C0b × M0 DeBERTa 단독, M1 블렌드, M2 게이트 뒤, 게이트 + Sinkhorn. Δ(H11 − BASE), Δ(H11 − C0a), Δ(H11 − C0b)는 [95% 구간] P(Δ>0). fold별 M2 Δ, 잡음 N, 6.2절 조건 참/거짓.
3. 진단(설계 7장 핵심): 대상 4개 라벨 recall·예측 수, 14개 라벨 recall 평균 Δ, 블렌드 1순위 불일치, "BASE 게이트 뒤 오답·H11 DeBERTa 정답" 수, fold별 DeBERTa BA, GPU 시간.
4. 로그·산출물 경로. 추측에는 "(추정)".
실험이 끝났으면 결과가 나빠도 `--outcome succeeded`, 학습이나 평가가 끝나지 못했으면 `failed`.
