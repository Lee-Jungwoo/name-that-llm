# S3 "v14 실험 H9" 스펙: 어려운 쌍 신경망 이진 전문가 (쌍 질량 보존 재분배) — P0 Colab → (S1 승인 뒤) 본 학습 → CPU 평가

너는 S3 "v14 실험 H9"이다. 상위는 S2 "실험 설계 v14-H9"(dispatch **ctx_72d5331174e1**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`, S4는 본문 '요청자' 줄)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 "expq 요청", "S4 실행 요청 형식", "S4 메시지 유실 대비", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 기준 수치는 v10이 아니라 **v11**이다(아래). 파일 위치는 v11이 아니라 v14다: `analysis_v14/H9_pair_expert/`, 노트북 `name_that_llm_v14_H9.ipynb`, 실험 기록 이름 "실험 14-H9".
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. **설계: `analysis_v14/H9_pair_expert/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. P0 판단(4.4절)과 판정(7장)은 S2가 한다.
4. **참고 (import·복사만, 고치지 않음)**:
   - `analysis_v14/H8_deb_knn/`: 같은 Stage 1b 가중치를 Colab에 올려 쓴 바로 앞 실험이다. `make_v14_H8.py`(노트북 생성기), `colab/`(Colab 도구 일체), `smoke_cpu.py`, `p0_eval.py`, `h8_eval.py`, `sim_h8.py`, `run_h8.sh`, `result.md`(실행 기록·시간), `spec_S3.md`.
   - `analysis_v14/H4_modernbert/`: 학습이 있는 Colab P0 틀(`make_v14_H4.py`, `colab/`, 탐침·시간 멈춤·끝 표시).
   - 원본 노트북: `name_that_llm_v11_H4.ipynb`(데이터 셀, DeBERTa 셀 21: `DebertaClassifier`, `build_deberta`, `deb_tokenize`, `deb_collate`, `load_deb`, `deb_predict`; 셀 18: `make_batches`; Stage 2 학습 루프).
   - 평가 공통: `analysis_v12/H1_blend_w/h1lib.py`(`Blend` import). **재분배·온도 함수는 `analysis_v14/H9_pair_expert/s2_p0_ref.py`의 `redistribute`·`pair_T`·`top2`와 같은 계산**이어야 한다(복사해 쓰고 R4로 확인).
   - S2 기준 계산 로그: `analysis_v14/H9_pair_expert/logs/s2_p0_ref.log`.
   - torch·transformers가 든 CPU 파이썬: `out/v11/H4/smoke/venv/bin/python`. 저장소 `.venv`에는 transformers가 없다. 작은 무작위 DeBERTa: `out/v11/H4/smoke/tiny_base/`.
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz` `lora_logits`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.

## 핵심 (설계 요약)
- 쌍 4개(gem = gemini-3.7·3.8, glm = glm-5.3·flash, fg53 = fable-5·glm-5.3, fgfl = fable-5·glm-5.3-flash). 쌍마다 DeBERTa 2칸 전문가.
- 시작: `out/v11/H4/ntl_deb_v11h4_stage1.pt`(읽기만, md5 `7e8c71a25a23d3d0ec04957bab563d6c`), 2칸 머리 = 18칸 머리 a·b행 복사.
- E1 = `data/aug_pairs/matched_v14/` 짝 파일(설계 3.3절 정제), 1 epoch, 배치 = 같은 프롬프트 짝 8개 × 2. E2 = train 쌍 지문 fold ≠ k, 2 epoch (fold 5개 + 전체). E2s = E2 seed +100.
- 재분배: V11 게이트 뒤 G의 1·2순위가 쌍이면 쌍 질량 유지, log-odds만 0.5·d + 0.5·z/T_e. 그 뒤 Sinkhorn(또는 G2).

## 할 일

### 1단계: CPU 준비 (지금 바로)
1. **`make_v14_H9.py`** → `name_that_llm_v14_H9.ipynb`(저장소 루트). `name_that_llm_v11_H4.ipynb`(읽기만, 시작 md5 확인)의 데이터 셀·DeBERTa 셀을 가져오고 LoRA·n-gram·DeBERTa Stage 1/2 학습은 끈다. 설계 3.1·3.3·4.1절대로:
   - 환경 변수 또는 설정으로 쌍 목록을 받는다(P0 = `gem`, 본 학습 = `glm,fg53,fgfl`).
   - 짝 파일 읽기·정제(glm-5.3 low와 짝 제외, train 정규화 텍스트 중복과 짝 제외), 짝 배치 만들기(프롬프트 순서 seed 42, 짝 8개 × 2, 마이크로 배치 짝 4개 × 누적 2).
   - 전문가 모델: `DebertaClassifier`를 2칸 머리로 만들고 Stage 1b 가중치를 읽은 뒤 머리에 18칸 머리 a·b행을 복사한다(점검 T2·T3 출력).
   - E1 → E1 가중치 저장 → E2 fold 0~4 + 전체 → E2s fold 0~4. fold k 모델로 fold k 지문 z를 계산한다. S1H·E1 z는 2,699행 전체.
   - 산출(설계 4.1절): `out/v14/H9/p0/ntl_pairexp_v14h9_gem_oof.npz`(본 학습은 `out/v14/H9/ntl_pairexp_v14h9_<쌍>_oof.npz`), `out/v14/H9/weights/pairexp_<쌍>_{e1,full}.pt`(fp16), `curve_<쌍>.csv`, `times.json`.
   - 점검 T1 ~ T6(설계 4.3절) 출력. 시간 멈춤(4.2절: E1 처음 50스텝 s/스텝 > 7.0이면 멈춤, `NTL_STOP_AT` = VM 시작 + 2.8시간). 쌍마다 끝나면 산출을 저장해 두고 다음 쌍으로 간다.
   - 끝 표시 `== H9 TRAIN DONE ==`, 실패 표시 `== H9 FAIL ==`. 끝에 원본과의 코드 셀 줄 단위 diff를 출력한다. 머리말·설명은 존댓말로 짧게.
2. 실행 사본 `out/v14/H9/run/`과 Colab 도구 `analysis_v14/H9_pair_expert/colab/`(H8 것을 복사해 이름·저장 위치 `out/v14/H9/`·세션 이름(예 `ntl-v14h9`)만 바꾼다). VM에 올릴 것: Stage 1b 가중치, `ntl_deb_base/`, 짝 파일 4개(P0는 gem만), train·OOF 입력. 받아 올 것: `out/v14/H9/` 산출 전부와 로그.
3. **`smoke_cpu.py`**(expq `cpu`, `out/v11/H4/smoke/venv/bin/python`): 작은 무작위 DeBERTa(`tiny_base`)로 짝 200개 + train 쌍 지문으로 E1 몇 스텝, E2 fold 2개, E2s 1개 → 짝 배치 구조, 머리 복사(T3), fold 분리(T5), 산출 파일 형식, 끝 표시가 맞는지.
4. **평가 코드** (`analysis_v14/H9_pair_expert/`): `p0_eval.py`(설계 4.4절 P0-1~3과 함께 보고할 값), `h9_eval.py`, `sim_h9.py`, `run_h9.sh`(H8 것을 복사해 군 만드는 부분만 설계 6.1절 재분배로 바꿈). **selftest**(전문가 자리 = v9 4B 로짓 a − b)로 R1 ~ R5(설계 6.3절)를 먼저 통과시킨다(expq `cpu`). 판정 숫자는 `out/v14/H9/h9_eval[_selftest].json`에도 쓴다.

### 2단계: P0 (Colab, S1 승인 — T4 최대 3시간)
- 1단계 smoke와 selftest가 통과하면 **S4(`ctx_ea59e09f0ee3`)에 Colab 요청**을 보낸다(PROTOCOL 'S4 실행 요청 형식', 본문에 네 dispatch id). 같은 줄을 `out/orchestration/requests.md`에 적는다. 쌍은 `gem`만.
- 큐 반영을 직접 확인한다(PROTOCOL 'S3의 큐 반영 확인' S4 절: 15분 안에 `out/orchestration/queue.md`, running이면 로그, done이면 산출 파일 시각·끝 표시·Traceback 없음).
- 받아 온 뒤 `p0_eval.py`를 expq `cpu`로 돌린다. **결과를 S2에 `send --type status`로 보고하고 기다린다**(P0 판단과 본 학습 GPU 승인은 S2·S1이 한다). 보고에는 P0-1~3 숫자, 함께 보고할 값, 실측 s/스텝, 본 학습 예상 시간(설계 5.2절을 실측으로 다시 계산)을 넣는다.

### 3단계: 본 학습 (S2가 "진행"이라고 알린 뒤에만)
- 같은 노트북으로 `glm,fg53,fgfl`. S4 요청과 확인은 2단계와 같다. gem은 P0 산출을 `out/v14/H9/ntl_pairexp_v14h9_gem_oof.npz`로 복사한다.

### 4단계: 평가 (CPU, expq)
- `run_h9.sh`(h9_eval.py → sim_h9.py)를 expq `cpu`로. 로그 `analysis_v14/H9_pair_expert/logs/`.
- `result.md`에 설계 7장 C1 ~ C6 숫자와 8장 보고 항목을 로그에서 그대로 옮긴다. **판정은 쓰지 않는다**(S2가 한다).
- 커밋: 자기 파일만(`analysis_v14/H9_pair_expert/` 아래 네가 만든 파일, `name_that_llm_v14_H9.ipynb`). `git add <경로>` 뒤 `git commit -m ... -- <경로>`. `git add -A`·`.`·stash·reset 금지. 푸시 전 `git pull --ff-only --rebase=false`.

### 5단계: 보고
- `worker_done`(--outcome succeeded, 실패면 failed)으로 S2에 보고: 무엇을 했는지, 판정 입력 숫자(C1 ~ C6, P0), 남은 일. 숫자는 로그에서 그대로, 추측에는 "(추정)".
- 9장(LB 후보 커널 준비)은 S2가 따로 요청할 때만 한다.

## 규칙
- 실행 큐: CPU 작업·1GB 넘는 작업은 expq(`tools/exp_queue/README.md` 형식, `requester_dispatch` = 네 dispatch id). Colab은 S4 + requests.md. 서버에서 무거운 작업을 직접 돌리지 않는다(짧은 확인용 계산만).
- 기존 파일을 지우거나 통째로 덮어쓰지 않는다(`out/v11/H4/` 가중치, 짝 파일, 다른 가설 파일은 읽기만). 필요하면 S2에 `ask`.
- 다른 가설 세션의 파일은 고치지 않는다. 하위 에이전트(Agent 도구)는 쓰지 않는다.
- 막히면 `send --type escalation`, 질문은 `ask`. 메일은 폴링하지 않는다(Orca가 깨운다).
- 보고는 한국어, 숫자에는 이름과 정의를 붙인다.
